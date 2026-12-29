// kosha_orbslam2: offline runner of monocular ORB-SLAM2 on a prepared input
// folder (kosha/docs/adapter_contract.md).
//
//   kosha_orbslam2 --input DIR --tracks DIR --output DIR --settings FILE
//                  [--native-frontend --settings-native FILE --vocabulary FILE]
//                  [--key value]...
//
// Default mode: every image is given to ORB-SLAM2 as the camera-0 records of
// its track file (keypoint position and track id); see KoshaTracks.cc for what
// replaces the ORB front end. With --native-frontend the images are read and
// ORB-SLAM2 runs unchanged (ORB features, descriptor matching, bag of words).
//
// ORB-SLAM2 receives the index of the image in images.csv as its "timestamp",
// so that the trajectory written at the end carries the exact integer
// timestamps of images.csv.
//
// This program links to ORB-SLAM2 and is distributed under the GPLv3.

#include "kosha_io.hpp"

#include "Kosha.h"

#include "Converter.h"
#include "KeyFrame.h"
#include "LocalMapping.h"
#include "Map.h"
#include "System.h"
#include "Tracking.h"

#include <opencv2/core/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <list>
#include <sstream>
#include <string>
#include <vector>

namespace
{

struct Pose
{
    int64_t t_ns;
    double p[3];
    double q[4];  // x y z w
};

typedef std::vector<Pose> Segment;

// "--max-frames" and "--max_frames" are the same option.
std::string option(const kosha::Args &args, const std::string &key, const std::string &fallback)
{
    if(args.has(key))
        return args.get(key);
    std::string dashed = key;
    std::replace(dashed.begin(), dashed.end(), '_', '-');
    if(args.has(dashed))
        return args.get(dashed);
    return fallback;
}

long option_int(const kosha::Args &args, const std::string &key, long fallback)
{
    const std::string v = option(args, key, "");
    return v.empty() ? fallback : std::strtol(v.c_str(), nullptr, 10);
}

double option_double(const kosha::Args &args, const std::string &key, double fallback)
{
    const std::string v = option(args, key, "");
    return v.empty() ? fallback : std::strtod(v.c_str(), nullptr);
}

std::string executable_dir()
{
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if(n <= 0)
        return ".";
    std::string path(buf, static_cast<size_t>(n));
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? "." : path.substr(0, slash);
}

bool file_exists(const std::string &path)
{
    std::ifstream f(path);
    return static_cast<bool>(f);
}

// world_from_cam0 of a camera_from_world matrix (4x4, CV_32F).
bool to_pose(const cv::Mat &Tcw, int64_t t_ns, Pose &pose)
{
    if(Tcw.empty() || Tcw.rows != 4 || Tcw.cols != 4)
        return false;
    cv::Mat Rwc = Tcw.rowRange(0, 3).colRange(0, 3).t();
    cv::Mat twc = -Rwc * Tcw.rowRange(0, 3).col(3);
    std::vector<float> q = ORB_SLAM2::Converter::toQuaternion(Rwc);
    pose.t_ns = t_ns;
    for(int i = 0; i < 3; ++i)
        pose.p[i] = twc.at<float>(i);
    for(int i = 0; i < 4; ++i)
        pose.q[i] = q[i];
    return true;
}

// The trajectory of the current map: for every tracked frame the pose relative
// to its reference keyframe, composed with the final pose of that keyframe (as
// System::SaveTrajectoryTUM does), expressed in the frame of the first
// keyframe. Call it while local mapping is idle.
Segment collect_segment(ORB_SLAM2::System &slam, const std::vector<kosha::ImageRow> &images)
{
    Segment segment;
    ORB_SLAM2::Tracking *tracker = slam.GetTracker();
    std::vector<ORB_SLAM2::KeyFrame *> keyframes = slam.GetMap()->GetAllKeyFrames();
    if(keyframes.empty() || tracker->mlRelativeFramePoses.empty())
        return segment;
    std::sort(keyframes.begin(), keyframes.end(), ORB_SLAM2::KeyFrame::lId);

    // Transform all keyframes so that the first keyframe is at the origin.
    cv::Mat Two = keyframes[0]->GetPoseInverse();

    const long num_images = static_cast<long>(images.size());
    int64_t last_t_ns = -1;

    // The first keyframe is the reference frame of the initialization. It is
    // not in the frame lists, which start with the second keyframe.
    if(keyframes[0]->mnId == 0)
    {
        const long idx = std::lround(keyframes[0]->mTimeStamp);
        Pose pose;
        if(idx >= 0 && idx < num_images && to_pose(keyframes[0]->GetPose() * Two, images[idx].t_ns, pose))
        {
            segment.push_back(pose);
            last_t_ns = pose.t_ns;
        }
    }

    std::list<ORB_SLAM2::KeyFrame *>::iterator lRit = tracker->mlpReferences.begin();
    std::list<double>::iterator lT = tracker->mlFrameTimes.begin();
    std::list<bool>::iterator lbL = tracker->mlbLost.begin();
    for(std::list<cv::Mat>::iterator lit = tracker->mlRelativeFramePoses.begin(),
                                     lend = tracker->mlRelativeFramePoses.end();
        lit != lend; lit++, lRit++, lT++, lbL++)
    {
        if(*lbL)
            continue;

        ORB_SLAM2::KeyFrame *pKF = *lRit;
        cv::Mat Trw = cv::Mat::eye(4, 4, CV_32F);

        // If the reference keyframe was culled, traverse the spanning tree to
        // get a suitable keyframe.
        while(pKF && pKF->isBad())
        {
            Trw = Trw * pKF->mTcp;
            pKF = pKF->GetParent();
        }
        if(!pKF)
            continue;

        Trw = Trw * pKF->GetPose() * Two;
        cv::Mat Tcw = (*lit) * Trw;

        const long idx = std::lround(*lT);
        if(idx < 0 || idx >= num_images)
            continue;
        Pose pose;
        if(!to_pose(Tcw, images[idx].t_ns, pose) || pose.t_ns <= last_t_ns)
            continue;
        segment.push_back(pose);
        last_t_ns = pose.t_ns;
    }
    return segment;
}

// Local mapping has taken every keyframe from its queue and finished working
// on it. The queue is read first: a keyframe leaves the queue only after the
// accept flag was cleared, and the flag is set again only when the work on it
// is done.
bool mapping_idle(ORB_SLAM2::LocalMapping *mapper)
{
    if(mapper->KeyframesInQueue() != 0)
        return false;
    return mapper->AcceptKeyFrames();
}

bool wait_for_mapping(ORB_SLAM2::LocalMapping *mapper, double timeout_s)
{
    const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    while(!mapping_idle(mapper))
    {
        usleep(500);
        const double waited =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if(waited > timeout_s)
            return false;
    }
    return true;
}

void write_segment(const std::string &path, const Segment &segment, long &written)
{
    kosha::TrajectoryWriter writer(path);
    for(size_t i = 0; i < segment.size(); ++i)
        writer.write(segment[i].t_ns, segment[i].p, segment[i].q);
    writer.flush();
    written = writer.count();
}

int run(int argc, char **argv)
{
    const kosha::Args args = kosha::parse_args(argc, argv);
    const bool native = args.native_frontend;

    const std::vector<kosha::ImageRow> images = kosha::read_images(args.input);
    const kosha::Calib calib = kosha::read_calib(args.input);
    if(calib.cams.empty())
        throw std::runtime_error("calib.txt holds no camera");
    const cv::Size image_size(calib.cams[0].width, calib.cams[0].height);
    if(image_size.width <= 0 || image_size.height <= 0)
        throw std::runtime_error("calib.txt: cam0_resolution is not positive");

    // ---- settings ---------------------------------------------------------
    std::string settings = option(args, "settings", "");
    if(native)
        settings = option(args, "settings_native", settings);
    if(settings.empty())
        throw std::runtime_error("--settings FILE (ORB-SLAM2 yaml) is required");
    if(!file_exists(settings))
        throw std::runtime_error("cannot open settings file " + settings);

    std::string vocabulary;
    if(native)
    {
        vocabulary = option(args, "vocabulary", "");
        if(vocabulary.empty())
            vocabulary = executable_dir() + "/../orbslam2/ORBvoc.txt";
        if(!file_exists(vocabulary))
            throw std::runtime_error("ORB vocabulary not found at " + vocabulary +
                                     " (build.sh unpacks it; or pass --vocabulary FILE)");
    }

    using ORB_SLAM2::Kosha;
    Kosha::tracks = !native;
    Kosha::loopClosing = native && option_int(args, "loop_closing", 1) != 0;
    // Upstream values with ORB features; lower initialization thresholds with
    // tracks, of which an image has 150 to 300 (README.md).
    Kosha::iniMinKeypoints = static_cast<int>(option_int(args, "ini_min_keypoints", native ? 100 : 60));
    Kosha::iniMinMatches = static_cast<int>(option_int(args, "ini_min_matches", native ? 100 : 60));
    Kosha::iniMinMapPoints = static_cast<int>(option_int(args, "ini_min_map_points", native ? 100 : 50));
    Kosha::minInliers = static_cast<int>(option_int(args, "min_inliers", 30));
    Kosha::minInliersAfterReloc = static_cast<int>(option_int(args, "min_inliers_after_reloc", 50));
    Kosha::relocMinInliers = static_cast<int>(option_int(args, "reloc_min_inliers", native ? 50 : 30));
    Kosha::sigma = static_cast<float>(option_double(args, "track_sigma_px", 1.0));
    if(!(Kosha::sigma > 0.0f))
        throw std::runtime_error("track_sigma_px must be positive");

    // Frames in the state LOST after which the map is given up and a new one
    // is started. Negative: never (ORB-SLAM2's behaviour, the default with the
    // ORB front end, which can relocalize with bag of words at any time).
    const long max_lost_frames = option_int(args, "max_lost_frames", native ? -1 : 10);
    const long max_frames = option_int(args, "max_frames", 0);
    const double mapping_timeout_s = option_double(args, "mapping_timeout_s", 60.0);
    const std::string segment_choice = option(args, "segment", "longest");
    if(segment_choice != "longest" && segment_choice != "first" && segment_choice != "last")
        throw std::runtime_error("segment must be longest, first or last");

    std::map<int64_t, kosha::FrameInfo> frame_info;  // only used to fail early on a wrong folder
    if(!native)
        frame_info = kosha::read_frames(args.tracks);

    // ---- run --------------------------------------------------------------
    ORB_SLAM2::System slam(vocabulary, settings, ORB_SLAM2::System::MONOCULAR, false);
    ORB_SLAM2::LocalMapping *mapper = slam.GetLocalMapper();

    std::vector<Segment> segments;
    long frames = 0, track_observations = 0, frames_without_tracks = 0;
    long lost_frames = 0, consecutive_lost = 0, mapping_timeouts = 0, maps_given_up = 0;
    long frames_not_initialized = 0;
    bool reset_pending = false;  // the current map was collected and a reset requested

    const std::chrono::steady_clock::time_point t_start = std::chrono::steady_clock::now();
    std::vector<kosha::TrackRecord> records;
    std::vector<cv::KeyPoint> keys;
    std::vector<int> ids;

    for(size_t i = 0; i < images.size(); ++i)
    {
        if(max_frames > 0 && frames >= max_frames)
            break;
        const int64_t t_ns = images[i].t_ns;
        const double stamp = static_cast<double>(i);  // see the header comment

        if(native)
        {
            if(images[i].paths.empty())
                throw std::runtime_error("images.csv: no cam0 path for " + std::to_string(t_ns));
            cv::Mat im = cv::imread(images[i].paths[0], cv::IMREAD_GRAYSCALE);
            if(im.empty())
                throw std::runtime_error("cannot read image " + images[i].paths[0]);
            slam.TrackMonocular(im, stamp);
        }
        else
        {
            if(!kosha::read_tracks(args.tracks, t_ns, records))
            {
                ++frames_without_tracks;  // the front end did not process this image
                continue;
            }
            keys.clear();
            ids.clear();
            for(size_t r = 0; r < records.size(); ++r)
            {
                const kosha::TrackRecord &rec = records[r];
                if(rec.cam != 0 || rec.id < 0)
                    continue;  // camera 1 is not used: ORB-SLAM2 runs monocular
                if(!std::isfinite(rec.x) || !std::isfinite(rec.y))
                    continue;
                keys.push_back(cv::KeyPoint(cv::Point2f(rec.x, rec.y), 1.0f, -1.0f, 0.0f, 0, rec.id));
                ids.push_back(rec.id);
            }
            track_observations += static_cast<long>(keys.size());
            slam.TrackMonocularTracks(keys, ids, image_size, stamp);
        }
        ++frames;
        reset_pending = false;

        // Offline run: let local mapping finish the keyframe before the next
        // image, so that no keyframe is skipped and no bundle adjustment is
        // interrupted because the mapper was busy.
        if(!wait_for_mapping(mapper, mapping_timeout_s))
            ++mapping_timeouts;

        const int state = slam.GetTrackingState();
        if(state == ORB_SLAM2::Tracking::LOST)
        {
            ++lost_frames;
            ++consecutive_lost;
            // ORB-SLAM2 resets itself when it is lost with at most 5 keyframes
            // (Tracking::Track); the reset is executed with the next image.
            const bool early = slam.GetMap()->KeyFramesInMap() <= 5;
            const bool give_up = max_lost_frames >= 0 && consecutive_lost > max_lost_frames;
            if(early || give_up)
            {
                Segment segment = collect_segment(slam, images);
                if(!segment.empty())
                    segments.push_back(segment);
                slam.Reset();
                reset_pending = true;
                consecutive_lost = 0;
                ++maps_given_up;
                std::cout << "kosha: tracking lost at image " << i << " (" << t_ns << "), map with "
                          << segment.size() << " poses closed, starting a new map" << std::endl;
            }
        }
        else
        {
            consecutive_lost = 0;
            if(state != ORB_SLAM2::Tracking::OK)
                ++frames_not_initialized;
        }
    }

    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    if(!wait_for_mapping(mapper, mapping_timeout_s))
        ++mapping_timeouts;
    const long keyframes = static_cast<long>(slam.GetMap()->KeyFramesInMap());
    const long map_points = static_cast<long>(slam.GetMap()->MapPointsInMap());
    slam.Shutdown();  // also waits for a running global bundle adjustment

    if(!reset_pending)
    {
        Segment segment = collect_segment(slam, images);
        if(!segment.empty())
            segments.push_back(segment);
    }

    // ---- output -----------------------------------------------------------
    // estimate.txt holds one connected trajectory. Each map has its own origin
    // and its own (arbitrary) scale, so the maps cannot be joined.
    int selected = -1;
    for(size_t s = 0; s < segments.size(); ++s)
    {
        if(selected < 0)
            selected = static_cast<int>(s);
        else if(segment_choice == "last")
            selected = static_cast<int>(s);
        else if(segment_choice == "longest" && segments[s].size() > segments[selected].size())
            selected = static_cast<int>(s);
    }

    long poses = 0;
    {
        Segment empty;
        write_segment(kosha::join_path(args.output, "estimate.txt"),
                      selected >= 0 ? segments[selected] : empty, poses);
    }
    long poses_all = 0;
    std::ostringstream sizes;
    {
        std::ofstream f(kosha::join_path(args.output, "segments.txt"));
        if(!f)
            throw std::runtime_error("cannot write segments.txt in " + args.output);
        f << "#segment first_timestamp_ns last_timestamp_ns poses in_estimate\n";
        for(size_t s = 0; s < segments.size(); ++s)
        {
            f << s << ' ' << segments[s].front().t_ns << ' ' << segments[s].back().t_ns << ' '
              << segments[s].size() << ' ' << (static_cast<int>(s) == selected ? 1 : 0) << '\n';
            poses_all += static_cast<long>(segments[s].size());
            sizes << (s ? "," : "") << segments[s].size();
            if(segments.size() > 1)
            {
                long n = 0;
                write_segment(kosha::join_path(args.output, "estimate_segment_" + std::to_string(s) + ".txt"),
                              segments[s], n);
            }
        }
    }

    kosha::Stats stats;
    stats.set("frontend", native ? "native" : "disk_lightglue");
    stats.set("frames", frames);
    stats.set("poses", poses);
    stats.set("track_observations", track_observations);
    stats.set("images", images.size());
    stats.set("frames_without_tracks", frames_without_tracks);
    stats.set("segments", segments.size());
    stats.set("segment_selected", selected);
    stats.set("segment_poses", segments.empty() ? std::string("-") : sizes.str());
    stats.set("poses_all_segments", poses_all);
    stats.set("lost_frames", lost_frames);
    stats.set("frames_not_initialized", frames_not_initialized);
    stats.set("maps_given_up", maps_given_up);
    stats.set("resets", Kosha::nResets);
    stats.set("relocalizations_by_track_id", Kosha::nRelocalizations);
    stats.set("keyframes_final_map", keyframes);
    stats.set("map_points_final_map", map_points);
    stats.set("loop_closing", Kosha::loopClosing ? 1 : 0);
    stats.set("mapping_wait_timeouts", mapping_timeouts);
    stats.set("seconds", seconds);
    stats.write(kosha::join_path(args.output, "stats.txt"));

    std::cout << "kosha_orbslam2: " << frames << " frames, " << poses << " poses in estimate.txt, "
              << segments.size() << " map(s), " << seconds << " s" << std::endl;
    return 0;
}

}  // namespace

int main(int argc, char **argv)
{
    try
    {
        return run(argc, argv);
    }
    catch(const std::exception &e)
    {
        std::cerr << "kosha_orbslam2: " << e.what() << std::endl;
        return 1;
    }
}
