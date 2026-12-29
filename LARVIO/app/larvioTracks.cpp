/*
 * LARVIO with an external visual front end, without a window.
 *
 * The feature tracks come from a track file (DISK + LightGlue + MAGSAC++,
 * written by run_larvio.py / learned_frontend) instead of ImageProcessor.
 * The estimator (larvio::LarVio) is used as it is.
 *
 *   larvio_tracks <imu data.csv> <tracks.bin> <config.yaml> <output dir> [max frames]
 *
 * Output files in <output dir>:
 *   estimate.txt   timestamp[ns] tx ty tz qx qy qz qw      world_from_imu, one
 *                  line per feature message the estimator processed
 *   states.csv     the same poses with velocity, biases, time offset and the
 *                  number of features of the message
 */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "opencv2/core.hpp"
#include "opencv2/opencv.hpp"

#include "Eigen/Dense"
#include "Eigen/Geometry"

#include "sensors/ImuData.hpp"
#include "larvio/feature_msg.h"
#include "larvio/larvio.h"
#include "larvio/track_feed.h"

namespace {

// Rows of "timestamp [ns], gyro xyz [rad/s], accel xyz [m/s^2]" (EuRoC and
// LaMAria ASL folders). Header and incomplete lines are skipped.
bool loadImu(const std::string& path, std::vector<larvio::ImuData>& imu) {
    std::ifstream in(path.c_str());
    if (!in.is_open()) return false;
    std::string line;
    double last_t = -1.0;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] < '0' || line[0] > '9') continue;
        const char* s = line.c_str();
        char* end = 0;
        const long long t_ns = std::strtoll(s, &end, 10);
        double v[6];
        int n = 0;
        while (n < 6 && *end == ',') {
            s = end + 1;
            v[n] = std::strtod(s, &end);
            if (end == s) break;
            ++n;
        }
        if (n < 6) continue;
        const double t = 1e-9 * static_cast<double>(t_ns);
        if (t <= last_t) continue;  // repeated or unordered stamp
        last_t = t;
        imu.push_back(larvio::ImuData(t, v[0], v[1], v[2], v[3], v[4], v[5]));
    }
    return !imu.empty();
}

// Camera model of the config file, as ImageProcessor reads it.
struct Camera {
    std::string distortion_model;
    cv::Vec4d intrinsics;   // fx, fy, cx, cy
    cv::Vec4d distortion;   // k1, k2, p1, p2
    double pub_frequency;
    bool distorted;

    bool load(const std::string& config_file) {
        cv::FileStorage fs(config_file, cv::FileStorage::READ);
        if (!fs.isOpened()) return false;
        fs["distortion_model"] >> distortion_model;
        cv::FileNode n_intrin = fs["intrinsics"];
        intrinsics[0] = static_cast<double>(n_intrin["fx"]);
        intrinsics[1] = static_cast<double>(n_intrin["fy"]);
        intrinsics[2] = static_cast<double>(n_intrin["cx"]);
        intrinsics[3] = static_cast<double>(n_intrin["cy"]);
        cv::FileNode n_distort = fs["distortion_coeffs"];
        distortion[0] = static_cast<double>(n_distort["k1"]);
        distortion[1] = static_cast<double>(n_distort["k2"]);
        distortion[2] = static_cast<double>(n_distort["p1"]);
        distortion[3] = static_cast<double>(n_distort["p2"]);
        pub_frequency = static_cast<double>(fs["pub_frequency"]);
        distorted = false;
        for (int i = 0; i < 4; ++i)
            if (distortion[i] != 0.0) distorted = true;
        return intrinsics[0] > 0.0 && intrinsics[1] > 0.0 && pub_frequency > 0.0;
    }

    // Pixels -> undistorted coordinates on the z = 1 plane (the "normalized
    // feature coordinates" of the feature message).
    void normalize(std::vector<larvio::TrackPoint>& points) const {
        if (points.empty()) return;
        if (!distorted) {
            for (size_t i = 0; i < points.size(); ++i) {
                points[i].x = (points[i].x - intrinsics[2]) / intrinsics[0];
                points[i].y = (points[i].y - intrinsics[3]) / intrinsics[1];
            }
            return;
        }
        std::vector<cv::Point2f> pts_in(points.size()), pts_out;
        for (size_t i = 0; i < points.size(); ++i)
            pts_in[i] = cv::Point2f(static_cast<float>(points[i].x), static_cast<float>(points[i].y));
        const cv::Matx33d K(
            intrinsics[0], 0.0, intrinsics[2],
            0.0, intrinsics[1], intrinsics[3],
            0.0, 0.0, 1.0);
        const cv::Matx33d R = cv::Matx33d::eye();
        const cv::Matx33d K_new = cv::Matx33d::eye();
        if (distortion_model == "equidistant")
            cv::fisheye::undistortPoints(pts_in, pts_out, K, distortion, R, K_new);
        else
            cv::undistortPoints(pts_in, pts_out, K, distortion, R, K_new);
        for (size_t i = 0; i < points.size(); ++i) {
            points[i].x = pts_out[i].x;
            points[i].y = pts_out[i].y;
        }
    }
};

}  // namespace


int main(int argc, char** argv) {
    if (argc != 5 && argc != 6) {
        std::cerr << std::endl
            << "Usage: ./larvio_tracks path_to_imu/data.csv tracks.bin config_file_path output_dir [max_frames]"
            << std::endl;
        return 1;
    }
    const std::string imu_path(argv[1]);
    const std::string tracks_path(argv[2]);
    std::string config_file(argv[3]);
    std::string output_dir(argv[4]);
    const long long max_frames = (argc == 6 ? std::atoll(argv[5]) : 0);
    if (!output_dir.empty() && output_dir[output_dir.size() - 1] != '/') output_dir += "/";

    std::vector<larvio::ImuData> allImuData;
    if (!loadImu(imu_path, allImuData)) {
        std::cerr << "No IMU samples in " << imu_path << std::endl;
        return 1;
    }

    larvio::TrackFileReader reader;
    std::string error;
    if (!reader.open(tracks_path, error)) {
        std::cerr << "Track file: " << error << std::endl;
        return 1;
    }

    Camera camera;
    if (!camera.load(config_file)) {
        std::cerr << "Cannot read the camera model and pub_frequency from " << config_file << std::endl;
        return 1;
    }
    if (camera.distorted && camera.distortion_model != "radtan" && camera.distortion_model != "equidistant") {
        std::cerr << "Unknown distortion model " << camera.distortion_model << std::endl;
        return 1;
    }

    // Initialize estimator.
    larvio::LarVioPtr Estimator;
    Estimator.reset(new larvio::LarVio(config_file));
    if (!Estimator->initialize()) {
        std::cerr << "Estimator initialization failed!" << std::endl;
        return 1;
    }

    std::ofstream fEstimate((output_dir + "estimate.txt").c_str(), std::ofstream::trunc);
    std::ofstream fStates((output_dir + "states.csv").c_str(), std::ofstream::trunc);
    if (!fEstimate.is_open() || !fStates.is_open()) {
        std::cerr << "Cannot write to " << output_dir << std::endl;
        return 1;
    }
    fEstimate << "# timestamp[ns] tx ty tz qx qy qz qw (world_from_imu)" << std::endl;
    fStates << "t_ns,image_t_ns,px,py,pz,qx,qy,qz,qw,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz,td,features"
            << std::endl;
    fEstimate << std::setprecision(9) << std::fixed;
    fStates << std::setprecision(9) << std::fixed;

    std::cout << "IMU samples: " << allImuData.size() << ", track file: " << reader.numFrames()
              << " frames of " << reader.width() << " x " << reader.height() << " px, messages at "
              << camera.pub_frequency << " Hz" << std::endl;

    larvio::TrackFeed feed(camera.pub_frequency);
    larvio::TrackFrame frame;
    std::vector<larvio::ImuData> imu_msg_buffer;
    size_t k = 0;
    bool bFirstImg = false;
    long long frames = 0, messages = 0, poses = 0, features_sum = 0;
    long long first_pose_frame = -1;
    bool diverged = false;
    double backend_time = 0.0;
    int status = 0;

    // Main loop
    while ((status = reader.next(frame, error)) == 1) {
        if (max_frames > 0 && frames >= max_frames) break;
        const double t = 1e-9 * static_cast<double>(frame.t_ns);

        // get imus
        while (k < allImuData.size() && allImuData[k].timeStampToSec - t < 0.05) {
            imu_msg_buffer.push_back(allImuData[k]);
            ++k;
        }
        if (k >= allImuData.size() && allImuData.back().timeStampToSec < t) {
            std::cout << "IMU data ends before frame " << frames << "; stopping." << std::endl;
            break;
        }
        ++frames;

        // images are not utilized until receiving imu msgs ahead
        if (!bFirstImg) {
            if (!imu_msg_buffer.empty() && imu_msg_buffer.front().timeStampToSec - t <= 0.0) {
                bFirstImg = true;
                std::printf("Images from now on will be utilized...\n\n");
            } else {
                continue;
            }
        }

        camera.normalize(frame.points);
        larvio::MonoCameraMeasurement features;
        if (!feed.addFrame(t, frame.points, &features)) continue;
        ++messages;
        features_sum += static_cast<long long>(features.features.size());

        const int64 start_time_be = cv::getTickCount();
        const bool bPubOdo = Estimator->processFeatures(&features, imu_msg_buffer);   // state estimation
        backend_time += (cv::getTickCount() - start_time_be) / cv::getTickFrequency();
        if (!bPubOdo) continue;

        const Eigen::Isometry3d T = Estimator->getTbw();    // world_from_imu
        const Eigen::Vector3d p = T.translation();
        Eigen::Quaterniond q(T.linear());
        q.normalize();
        const Eigen::Vector3d v = Estimator->getVel();
        const Eigen::Vector3d bg = Estimator->getGyroBias();
        const Eigen::Vector3d ba = Estimator->getAccBias();
        if (!(std::isfinite(p.x()) && std::isfinite(p.y()) && std::isfinite(p.z())
                && std::isfinite(q.w()) && std::isfinite(q.x()) && std::isfinite(q.y()) && std::isfinite(q.z()))) {
            std::cout << "The state is not finite at frame " << frames - 1 << " (t = " << frame.t_ns
                      << " ns); stopping." << std::endl;
            diverged = true;
            break;
        }
        const long long state_t_ns = std::llround(1e9 * Estimator->getStateTime());
        fEstimate << state_t_ns << " " << p.x() << " " << p.y() << " " << p.z() << " "
                  << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << "\n";
        fStates << state_t_ns << "," << frame.t_ns << ","
                << p.x() << "," << p.y() << "," << p.z() << ","
                << q.x() << "," << q.y() << "," << q.z() << "," << q.w() << ","
                << v.x() << "," << v.y() << "," << v.z() << ","
                << bg.x() << "," << bg.y() << "," << bg.z() << ","
                << ba.x() << "," << ba.y() << "," << ba.z() << ","
                << Estimator->getTd() << "," << features.features.size() << "\n";
        if (first_pose_frame < 0) first_pose_frame = frames - 1;
        ++poses;
    }

    fEstimate.close();
    fStates.close();

    if (status < 0) {
        std::cerr << "Track file: " << error << std::endl;
        return 1;
    }

    std::cout << "frames read: " << frames << ", feature messages: " << messages
              << ", poses: " << poses << std::endl;
    if (messages > 0)
        std::cout << "features per message: " << static_cast<double>(features_sum) / messages
                  << ", estimator time per message: " << 1000.0 * backend_time / messages << " ms" << std::endl;
    if (first_pose_frame >= 0)
        std::cout << "initialized at frame " << first_pose_frame << std::endl;
    if (poses == 0) {
        std::cerr << "The estimator did not initialize (no pose was produced)." << std::endl;
        return 2;
    }
    return diverged ? 3 : 0;
}
