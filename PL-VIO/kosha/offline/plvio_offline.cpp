// PL-VIO estimator run offline on feature files, without ROS.
//
// Replaces estimator_node.cpp: instead of subscribing to the IMU topic and to
// the point / line feature topics of the two tracker nodes, it reads
//   * the IMU samples of an ASL folder (imu0/data.csv:
//     timestamp [ns], gyro xyz [rad/s], accel xyz [m/s^2]) and
//   * a feature file written by the Kosha front end (kosha_plvio/extract.py):
//     points from a learned front end (XFeat, ALIKED or Efficient LoFTR with
//     SupeRANSAC), lines from LSD + LBD,
// and feeds them to Estimator::processIMU / Estimator::processImage exactly as
// the node does. The pose after every image is written to a CSV file.
//
//   plvio_offline --config <plvio yaml> --features <features.txt>
//                 --imu <imu0/data.csv> --output-dir <dir>
//                 [--max-frames N] [--no-lines] [--verbose]
//
// Feature file (text):
//   # comment
//   frame <index> <timestamp_ns> <num_points> <num_lines>
//   p <track_id> <x> <y>                 normalized image coordinates
//   l <line_id> <xs> <ys> <xe> <ye>      normalized end points
//
// Output <dir>/plvio_frames.csv, one row per image:
//   timestamp_ns,status,segment,px,py,pz,qx,qy,qz,qw,vx,vy,vz,bax,bay,baz,
//   bgx,bgy,bgz,points,lines,tracked_points,solve_ms
// status 0: initializing (no pose yet), 1: tracking. The pose is world from
// IMU. `segment` counts the estimator's restarts (failure detection): every
// restart starts a new, unrelated world frame.

#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "estimator.h"
#include "parameters.h"

namespace
{

struct ImuSample
{
    int64_t t_ns;
    Eigen::Vector3d gyr;
    Eigen::Vector3d acc;
};

struct Options
{
    std::string config;
    std::string features;
    std::string imu;
    std::string output_dir;
    long max_frames = 0; // 0 = all
    bool use_lines = true;
    bool verbose = false;
};

[[noreturn]] void usage(const char *message)
{
    if (message)
        std::fprintf(stderr, "plvio_offline: %s\n", message);
    std::fprintf(stderr,
                 "usage: plvio_offline --config <yaml> --features <file> --imu <imu0/data.csv>\n"
                 "                     --output-dir <dir> [--max-frames N] [--no-lines] [--verbose]\n");
    std::exit(2);
}

Options parseOptions(int argc, char **argv)
{
    Options o;
    for (int i = 1; i < argc; ++i)
    {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc)
                usage(("missing value after " + a).c_str());
            return argv[++i];
        };
        if (a == "--config")
            o.config = value();
        else if (a == "--features")
            o.features = value();
        else if (a == "--imu")
            o.imu = value();
        else if (a == "--output-dir")
            o.output_dir = value();
        else if (a == "--max-frames")
            o.max_frames = std::atol(value().c_str());
        else if (a == "--no-lines")
            o.use_lines = false;
        else if (a == "--verbose")
            o.verbose = true;
        else
            usage(("unknown option " + a).c_str());
    }
    if (o.config.empty() || o.features.empty() || o.imu.empty() || o.output_dir.empty())
        usage("--config, --features, --imu and --output-dir are required");
    return o;
}

// ASL IMU file: "timestamp,wx,wy,wz,ax,ay,az"; header lines are skipped.
std::vector<ImuSample> readImu(const std::string &path)
{
    std::ifstream in(path);
    if (!in)
    {
        std::fprintf(stderr, "plvio_offline: cannot open IMU file %s\n", path.c_str());
        std::exit(1);
    }
    std::vector<ImuSample> samples;
    std::string line;
    while (std::getline(in, line))
    {
        if (line.empty() || line[0] < '0' || line[0] > '9')
            continue;
        for (char &c : line)
            if (c == ',')
                c = ' ';
        std::istringstream row(line);
        long long t = 0;
        double v[6];
        if (!(row >> t >> v[0] >> v[1] >> v[2] >> v[3] >> v[4] >> v[5]))
            continue;
        if (!samples.empty() && t <= samples.back().t_ns)
            continue; // duplicated or unordered stamp
        ImuSample s;
        s.t_ns = t;
        s.gyr = Eigen::Vector3d(v[0], v[1], v[2]);
        s.acc = Eigen::Vector3d(v[3], v[4], v[5]);
        samples.push_back(s);
    }
    return samples;
}

struct Frame
{
    long index = -1;
    int64_t t_ns = 0;
    std::map<int, std::vector<std::pair<int, Eigen::Vector3d>>> points;
    std::map<int, std::vector<std::pair<int, Eigen::Vector4d>>> lines;
};

[[noreturn]] void badFeatureLine(long frame_index, const std::string &line)
{
    std::fprintf(stderr, "plvio_offline: bad feature line in frame %ld: %s\n", frame_index,
                 line.c_str());
    std::exit(1);
}

// Reads the next frame of the feature file; false at the end of the file.
bool readFrame(std::ifstream &in, Frame &frame)
{
    std::string line;
    while (std::getline(in, line))
    {
        if (line.empty() || line[0] == '#')
            continue;
        std::istringstream head(line);
        std::string key;
        long long t = 0;
        long index = 0, num_points = 0, num_lines = 0;
        if (!(head >> key >> index >> t >> num_points >> num_lines) || key != "frame")
        {
            std::fprintf(stderr, "plvio_offline: bad frame header: %s\n", line.c_str());
            std::exit(1);
        }
        frame = Frame();
        frame.index = index;
        frame.t_ns = t;
        for (long k = 0; k < num_points + num_lines; ++k)
        {
            if (!std::getline(in, line))
            {
                std::fprintf(stderr, "plvio_offline: feature file ends inside frame %ld\n", index);
                std::exit(1);
            }
            std::istringstream row(line);
            int id = 0;
            row >> key >> id;
            if (key == "p")
            {
                double x = 0, y = 0;
                row >> x >> y;
                if (row.fail())
                    badFeatureLine(index, line);
                // one camera: camera_id 0, z = 1 as the tracker node publishes
                frame.points[id].emplace_back(0, Eigen::Vector3d(x, y, 1.0));
            }
            else if (key == "l")
            {
                double xs = 0, ys = 0, xe = 0, ye = 0;
                row >> xs >> ys >> xe >> ye;
                if (row.fail())
                    badFeatureLine(index, line);
                frame.lines[id].emplace_back(0, Eigen::Vector4d(xs, ys, xe, ye));
            }
            else
            {
                badFeatureLine(index, line);
            }
        }
        return true;
    }
    return false;
}

// Keeps only as many features that the estimator has not seen yet as fit into
// its fixed-size parameter arrays (para_Feature / para_LineFeature[NUM_OF_F]).
// Ids grow monotonically in the front end, so "new" means id > largest id seen.
template <typename Map>
long limitNewFeatures(Map &features, int &max_id_seen, long in_estimator)
{
    long room = static_cast<long>(NUM_OF_F) - 1 - in_estimator;
    long dropped = 0;
    int new_max = max_id_seen;
    for (auto it = features.begin(); it != features.end();)
    {
        if (it->first > max_id_seen)
        {
            if (room <= 0)
            {
                it = features.erase(it);
                ++dropped;
                continue;
            }
            --room;
            if (it->first > new_max)
                new_max = it->first;
        }
        ++it;
    }
    max_id_seen = new_max;
    return dropped;
}

} // namespace

// Not in an anonymous namespace: the estimator is large (fixed parameter
// arrays) and must not live on the stack.
Estimator estimator;

int main(int argc, char **argv)
{
    const Options opt = parseOptions(argc, argv);

    // The estimator prints solver reports with std::cout on every frame.
    std::ofstream null_stream;
    std::streambuf *cout_buffer = std::cout.rdbuf();
    if (!opt.verbose)
        std::cout.rdbuf(null_stream.rdbuf());

    ros::NodeHandle::setParam("config_file", opt.config);
    ros::NodeHandle::setParam("vins_folder", opt.output_dir + "/");
    ros::NodeHandle n("~");
    readParameters(n);
    if (RIC.empty() || TIC.empty())
    {
        std::fprintf(stderr, "plvio_offline: no camera extrinsics in %s\n", opt.config.c_str());
        return 1;
    }
    estimator.setParameter();

    const std::vector<ImuSample> imu = readImu(opt.imu);
    if (imu.size() < 2)
    {
        std::fprintf(stderr, "plvio_offline: no IMU samples in %s\n", opt.imu.c_str());
        return 1;
    }
    std::ifstream features(opt.features);
    if (!features)
    {
        std::fprintf(stderr, "plvio_offline: cannot open feature file %s\n", opt.features.c_str());
        return 1;
    }
    const std::string out_path = opt.output_dir + "/plvio_frames.csv";
    FILE *out = std::fopen(out_path.c_str(), "w");
    if (!out)
    {
        std::fprintf(stderr, "plvio_offline: cannot write %s\n", out_path.c_str());
        return 1;
    }
    std::fprintf(out, "timestamp_ns,status,segment,px,py,pz,qx,qy,qz,qw,vx,vy,vz,"
                      "bax,bay,baz,bgx,bgy,bgz,points,lines,tracked_points,solve_ms\n");

    std::fprintf(stderr,
                 "[plvio] config %s\n[plvio] %zu IMU samples, acc_n %g gyr_n %g acc_w %g gyr_w %g, "
                 "g %g, lines %s, solver iterations %d, estimate_extrinsic %d\n",
                 opt.config.c_str(), imu.size(), ACC_N, GYR_N, ACC_W, GYR_W, G.z(),
                 opt.use_lines ? "on" : "off", NUM_ITERATIONS, ESTIMATE_EXTRINSIC);

    // Times are passed to the estimator in seconds relative to `base_ns`
    // (one second before the first image), which keeps full precision.
    int64_t base_ns = 0;
    bool have_base = false;

    size_t imu_next = 0;      // first IMU sample not yet given to the estimator
    int64_t current_ns = -1;  // time up to which the IMU has been integrated
    Eigen::Vector3d last_acc = Eigen::Vector3d::Zero(), last_gyr = Eigen::Vector3d::Zero();

    long processed = 0, skipped = 0, tracking_frames = 0, restarts = 0;
    long dropped_points = 0, dropped_lines = 0;
    int segment = 0;
    int max_point_id = -1, max_line_id = -1;
    double total_ms = 0.0;
    bool initialized_once = false;
    // camera pose in the IMU frame as last estimated (estimate_extrinsic: 1)
    Eigen::Matrix3d last_ric = RIC[0];
    Eigen::Vector3d last_tic = TIC[0];

    Frame frame;
    while (readFrame(features, frame))
    {
        if (opt.max_frames > 0 && processed + skipped >= opt.max_frames)
            break;

        // --- IMU up to the image time ------------------------------------
        if (current_ns < 0)
        {
            // First image: as in the node, it needs an IMU sample before it.
            while (imu_next < imu.size() && imu[imu_next].t_ns <= frame.t_ns)
                ++imu_next;
            if (imu_next == 0 || imu_next >= imu.size())
            {
                ++skipped; // image before the first (or after the last) IMU sample
                continue;
            }
            const ImuSample &s = imu[imu_next - 1];
            last_acc = s.acc;
            last_gyr = s.gyr;
            estimator.processIMU(0.0, s.acc, s.gyr);
            current_ns = frame.t_ns;
        }
        else
        {
            while (imu_next < imu.size() && imu[imu_next].t_ns <= frame.t_ns)
            {
                const ImuSample &s = imu[imu_next];
                const double dt = 1e-9 * static_cast<double>(s.t_ns - current_ns);
                if (dt > 0.0)
                    estimator.processIMU(dt, s.acc, s.gyr);
                current_ns = s.t_ns;
                last_acc = s.acc;
                last_gyr = s.gyr;
                ++imu_next;
            }
            if (imu_next >= imu.size())
            {
                std::fprintf(stderr, "[plvio] IMU data ends before image %ld; stopping\n", frame.index);
                break;
            }
            if (current_ns < frame.t_ns)
            {
                // Integrate exactly up to the image time with a sample
                // interpolated between the two IMU samples around it.
                const ImuSample &s = imu[imu_next];
                const double dt_1 = 1e-9 * static_cast<double>(frame.t_ns - current_ns);
                const double dt_2 = 1e-9 * static_cast<double>(s.t_ns - frame.t_ns);
                const double w_next = dt_1 / (dt_1 + dt_2);
                const Eigen::Vector3d acc = (1.0 - w_next) * last_acc + w_next * s.acc;
                const Eigen::Vector3d gyr = (1.0 - w_next) * last_gyr + w_next * s.gyr;
                estimator.processIMU(dt_1, acc, gyr);
                current_ns = frame.t_ns;
                last_acc = acc;
                last_gyr = gyr;
            }
        }

        // --- features -------------------------------------------------------
        if (!opt.use_lines)
            frame.lines.clear();
        dropped_points += limitNewFeatures(frame.points, max_point_id,
                                           static_cast<long>(estimator.f_manager.feature.size()));
        dropped_lines += limitNewFeatures(frame.lines, max_line_id,
                                          static_cast<long>(estimator.f_manager.linefeature.size()));

        if (!have_base)
        {
            base_ns = frame.t_ns - 1000000000LL;
            have_base = true;
        }
        std_msgs::Header header;
        header.seq = static_cast<uint32_t>(frame.index);
        header.frame_id = "world";
        header.stamp = ros::Time(1e-9 * static_cast<double>(frame.t_ns - base_ns));

        const auto t_start = std::chrono::steady_clock::now();
        estimator.processImage(frame.points, frame.lines, header);
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        total_ms += ms;
        ++processed;

        if (estimator.failure_occur)
        {
            // failureDetection() cleared the state: the next initialization
            // starts a new world frame.
            estimator.failure_occur = 0;
            ++restarts;
            ++segment;
            std::fprintf(stderr, "[plvio] frame %ld: failure detected, estimator restarted (restart %ld)\n",
                         frame.index, restarts);
        }

        const bool tracking = estimator.solver_flag == Estimator::SolverFlag::NON_LINEAR;
        if (tracking && !initialized_once)
        {
            initialized_once = true;
            std::fprintf(stderr, "[plvio] initialized at frame %ld\n", frame.index);
        }
        if (tracking)
        {
            ++tracking_frames;
            last_ric = estimator.ric[0];
            last_tic = estimator.tic[0];
        }

        const Eigen::Vector3d P = estimator.Ps[WINDOW_SIZE];
        const Eigen::Quaterniond Q(estimator.Rs[WINDOW_SIZE]);
        const Eigen::Vector3d V = estimator.Vs[WINDOW_SIZE];
        const Eigen::Vector3d Ba = estimator.Bas[WINDOW_SIZE];
        const Eigen::Vector3d Bg = estimator.Bgs[WINDOW_SIZE];
        std::fprintf(out,
                     "%" PRId64 ",%d,%d,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.6f,%.6f,%.6f,"
                     "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%zu,%zu,%d,%.3f\n",
                     frame.t_ns, tracking ? 1 : 0, segment, P.x(), P.y(), P.z(), Q.x(), Q.y(), Q.z(),
                     Q.w(), V.x(), V.y(), V.z(), Ba.x(), Ba.y(), Ba.z(), Bg.x(), Bg.y(), Bg.z(),
                     frame.points.size(), frame.lines.size(), estimator.f_manager.last_track_num, ms);
        std::fflush(out);

        if (processed % 100 == 0)
            std::fprintf(stderr,
                         "[plvio] frame %ld: %s, position %.2f %.2f %.2f, %zu points, %zu lines, "
                         "%.0f ms/frame\n",
                         frame.index, tracking ? "tracking" : "initializing", P.x(), P.y(), P.z(),
                         frame.points.size(), frame.lines.size(), total_ms / processed);
    }
    std::fclose(out);
    std::cout.rdbuf(cout_buffer);

    // Calibrated and last estimated camera pose in the IMU frame. They are
    // equal when the extrinsics are fixed (estimate_extrinsic: 0).
    {
        const std::string ex_path = opt.output_dir + "/plvio_extrinsics.txt";
        FILE *ex = std::fopen(ex_path.c_str(), "w");
        if (ex)
        {
            const Eigen::Quaterniond q_cal(RIC[0]);
            const Eigen::Quaterniond q_est(last_ric);
            std::fprintf(ex, "# T_imu_cam0: name qx qy qz qw tx ty tz\n");
            std::fprintf(ex, "calibrated %.12f %.12f %.12f %.12f %.9f %.9f %.9f\n", q_cal.x(), q_cal.y(),
                         q_cal.z(), q_cal.w(), TIC[0].x(), TIC[0].y(), TIC[0].z());
            std::fprintf(ex, "estimated %.12f %.12f %.12f %.12f %.9f %.9f %.9f\n", q_est.x(), q_est.y(),
                         q_est.z(), q_est.w(), last_tic.x(), last_tic.y(), last_tic.z());
            std::fclose(ex);
        }
    }

    if (dropped_points > 0 || dropped_lines > 0)
        std::fprintf(stderr,
                     "[plvio] WARNING: %ld new points and %ld new lines were not passed on: the "
                     "estimator's arrays hold %d features (NUM_OF_F)\n",
                     dropped_points, dropped_lines, NUM_OF_F);
    std::fprintf(stderr,
                 "[plvio] done: %ld frames (%ld skipped before the first IMU sample), %ld with a pose, "
                 "%ld restarts, %.1f ms per frame\n",
                 processed, skipped, tracking_frames, restarts, processed ? total_ms / processed : 0.0);
    return processed > 0 ? 0 : 1;
}
