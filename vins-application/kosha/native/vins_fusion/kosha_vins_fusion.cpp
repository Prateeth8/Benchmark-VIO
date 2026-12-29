// kosha_vins_fusion: VINS-Fusion (stereo + IMU) without ROS, fed either with
// the track files of the DISK + LightGlue + MAGSAC++ front end (default) or
// with the images, which then go through its own FeatureTracker
// (--native-frontend).
//
//   kosha_vins_fusion --input DIR --tracks DIR --output DIR --config FILE
//                     [--native-frontend] [--max-tracks N] [--reject-feedback 0|1]
//                     [--imu-lead-s S] [--max-frames N]
//
// In the default mode each image becomes the structure that
// FeatureTracker::trackImage() returns and is handed to
// Estimator::inputFeature():
//   feature id -> [(camera id, [x, y, 1, u, v, vx, vy])]
// with x, y the normalized image coordinates, u, v the pixel and vx, vy the
// velocity of x, y against the previous image. See README.md.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <eigen3/Eigen/Dense>
#include <opencv2/opencv.hpp>

#include "estimator/estimator.h"
#include "estimator/parameters.h"
#include "utility/tic_toc.h"
#include "utility/visualization.h"

#include "kosha_io.hpp"

namespace {

typedef std::map<int, std::vector<std::pair<int, Eigen::Matrix<double, 7, 1>>>> FeatureFrame;
// A normalized image point kept in a hash map: no alignment requirement.
typedef Eigen::Matrix<double, 2, 1, Eigen::DontAlign> Point2;

// Static storage on purpose: the constructor of Estimator calls clearState(),
// which deletes every non-null pointer member before any of them was set. In
// the ROS node the object is a global too, so its memory starts zeroed.
Estimator estimator;

// Turns the track records of consecutive images into feature frames.
class TrackFeeder {
 public:
  TrackFeeder(int num_cams, long max_tracks) : num_cams_(num_cams), max_tracks_(max_tracks) {}

  // records: the track file of one image; t: its time [s]. Returns false if
  // the time does not increase (the image is then skipped).
  bool build(const std::vector<kosha::TrackRecord> &records, double t, FeatureFrame &frame) {
    frame.clear();
    const bool has_prev = has_prev_;
    const double dt = t - prev_t_;
    if (has_prev && !(dt > 0)) return false;

    std::unordered_map<int32_t, int> cur_alias;         // original id -> id given to the estimator
    std::unordered_map<int, Point2> cur_pt[2];  // estimator id -> normalized point

    // Camera 0. Tracks that continue from the previous image come first, so
    // that a limit on the number of tracks never ends a running track.
    for (int pass = 0; pass < 2; ++pass) {
      for (const kosha::TrackRecord &r : records) {
        if (r.cam != 0) continue;
        if (r.id < 0 || !std::isfinite(r.x) || !std::isfinite(r.y)) {
          if (pass == 0) ++invalid_records;
          continue;
        }
        if (rejected_.count(r.id) || cur_alias.count(r.id)) continue;
        const auto found = prev_alias_.find(r.id);
        const bool continues = found != prev_alias_.end();
        if (continues != (pass == 0)) continue;
        int alias;
        if (continues) {
          alias = found->second;
        } else {
          if (max_tracks_ > 0 && static_cast<long>(cur_alias.size()) >= max_tracks_) {
            ++tracks_over_limit;
            continue;
          }
          alias = static_cast<int>(original_id_.size());
          original_id_.push_back(r.id);
          ++tracks_started;
        }
        cur_alias[r.id] = alias;
        add(frame, cur_pt[0], alias, 0, r, has_prev, dt);
        ++observations;
      }
    }

    // Camera 1: the stereo match of a camera-0 record of the same image.
    if (num_cams_ == 2) {
      std::unordered_set<int32_t> seen;
      for (const kosha::TrackRecord &r : records) {
        if (r.cam != 1) continue;
        if (r.id < 0 || !std::isfinite(r.x) || !std::isfinite(r.y)) {
          ++invalid_records;
          continue;
        }
        const auto it = cur_alias.find(r.id);
        if (it == cur_alias.end() || !seen.insert(r.id).second) continue;
        add(frame, cur_pt[1], it->second, 1, r, has_prev, dt);
        ++observations;
        ++stereo_observations;
      }
    }

    prev_alias_.swap(cur_alias);
    prev_pt_[0].swap(cur_pt[0]);
    prev_pt_[1].swap(cur_pt[1]);
    prev_t_ = t;
    has_prev_ = true;
    return true;
  }

  // Features the back end removed as outliers (Estimator::koshaRejected):
  // the track is not given to the estimator again, as the original tracker
  // drops such a point (FeatureTracker::removeOutliers).
  void reject(const std::set<int> &aliases) {
    for (int alias : aliases) {
      if (alias < 0 || alias >= static_cast<int>(original_id_.size())) continue;
      const int32_t id = original_id_[alias];
      if (rejected_.insert(id).second) ++tracks_rejected;
      prev_alias_.erase(id);
      prev_pt_[0].erase(alias);
      prev_pt_[1].erase(alias);
    }
  }

  long observations = 0;         // records handed to the estimator, both cameras
  long stereo_observations = 0;  // camera-1 records among them
  long tracks_started = 0;
  long tracks_rejected = 0;
  long tracks_over_limit = 0;    // starts of tracks postponed by --max-tracks
  long invalid_records = 0;

 private:
  void add(FeatureFrame &frame, std::unordered_map<int, Point2> &cur_pt, int alias, int cam,
           const kosha::TrackRecord &r, bool has_prev, double dt) {
    // As FeatureTracker::undistortedPts(): lift the pixel with the camera
    // model of the configuration (pinhole without distortion here).
    Eigen::Vector3d b;
    const double u = static_cast<double>(r.x), v = static_cast<double>(r.y);
    estimator.featureTracker.m_camera[cam]->liftProjective(Eigen::Vector2d(u, v), b);
    const Eigen::Vector2d n(b.x() / b.z(), b.y() / b.z());
    // As FeatureTracker::ptsVelocity(): difference to the position of the
    // same id in the previous image of the same camera; zero without one.
    Eigen::Vector2d velocity(0.0, 0.0);
    if (has_prev) {
      const auto it = prev_pt_[cam].find(alias);
      if (it != prev_pt_[cam].end()) {
        const Eigen::Vector2d previous = it->second;
        velocity = (n - previous) / dt;
      }
    }
    cur_pt[alias] = Point2(n);
    Eigen::Matrix<double, 7, 1> xyz_uv_velocity;
    xyz_uv_velocity << n.x(), n.y(), 1.0, u, v, velocity.x(), velocity.y();
    frame[alias].emplace_back(cam, xyz_uv_velocity);
  }

  const int num_cams_;
  const long max_tracks_;
  bool has_prev_ = false;
  double prev_t_ = 0.0;
  std::unordered_map<int32_t, int> prev_alias_;          // tracks of the previous image
  std::unordered_map<int, Point2> prev_pt_[2];  // their normalized points
  std::vector<int32_t> original_id_;                      // estimator id -> original id
  std::unordered_set<int32_t> rejected_;                  // original ids
};

int run(int argc, char **argv) {
  const kosha::Args args = kosha::parse_args(argc, argv);
  std::string config = args.get("config", kosha::join_path(args.output, "vins_fusion.yaml"));
  if (config.find('/') == std::string::npos) config = "./" + config;  // readParameters() needs a folder part
  const long max_tracks = args.get_int("max-tracks", 0);
  const bool reject_feedback = args.get_int("reject-feedback", 1) != 0;
  const double imu_lead_s = args.get_double("imu-lead-s", 0.5);
  const long max_frames = args.get_int("max-frames", 0);

  const std::vector<kosha::ImageRow> images = kosha::read_images(args.input);
  const std::vector<kosha::ImuRow> imu = kosha::read_imu(args.input);
  if (imu.empty()) throw std::runtime_error("imu.csv of " + args.input + " has no samples");

  readParameters(config);
  // One thread: every image is processed inside inputFeature()/inputImage()
  // before the next one is read, so nothing is dropped and the run is
  // deterministic. (With multiple_thread the original inputImage() also uses
  // every second image only.)
  MULTIPLE_THREAD = 0;
  SHOW_TRACK = 0;
  if (!USE_IMU) throw std::runtime_error(config + ": kosha_vins_fusion runs VINS-Fusion with the IMU (imu: 1)");
  if (NUM_OF_CAM != 1 && NUM_OF_CAM != 2) throw std::runtime_error(config + ": num_of_cam must be 1 or 2");
  estimator.setParameter();
  if (static_cast<int>(estimator.featureTracker.m_camera.size()) != NUM_OF_CAM)
    throw std::runtime_error("the camera files of " + config + " were not read");
  for (int i = 0; i < NUM_OF_CAM; ++i)
    if (!estimator.featureTracker.m_camera[i])
      throw std::runtime_error("cannot read the calibration file of camera " + std::to_string(i) + " named in " + config);

  // Times in seconds from an origin shortly before the recording, which
  // keeps the full resolution of a double (and stays above the estimator's
  // initial prevTime of -1).
  const int64_t origin_ns = std::min(images.front().t_ns, imu.front().t_ns) - 1000000000LL;
  auto seconds = [origin_ns](int64_t t_ns) { return static_cast<double>(t_ns - origin_ns) * 1e-9; };
  const double td = TD;  // t_imu = t_image + td

  kosha::TrajectoryWriter writer(kosha::join_path(args.output, "estimate.txt"));
  kosha::Stats stats;
  TrackFeeder feeder(NUM_OF_CAM, max_tracks);
  FeatureFrame frame;
  std::vector<kosha::TrackRecord> records;

  size_t k = 0;  // next IMU sample to hand over
  long fed = 0, without_tracks = 0, before_imu = 0, after_imu = 0, unreadable_time = 0;
  long first_pose_frame = -1;
  bool started = false;
  TicToc timer;

  for (size_t i = 0; i < images.size(); ++i) {
    if (max_frames > 0 && fed >= max_frames) break;
    const kosha::ImageRow &row = images[i];
    const double t = seconds(row.t_ns);
    if (t + td < seconds(imu.front().t_ns)) {
      ++before_imu;  // no IMU sample at or before this image
      continue;
    }

    cv::Mat img0, img1;
    if (args.native_frontend) {
      if (static_cast<int>(row.paths.size()) < NUM_OF_CAM)
        throw std::runtime_error("images.csv lists fewer images per row than num_of_cam");
      img0 = cv::imread(row.paths[0], cv::IMREAD_GRAYSCALE);
      if (img0.empty()) throw std::runtime_error("cannot read " + row.paths[0]);
      if (NUM_OF_CAM == 2) {
        img1 = cv::imread(row.paths[1], cv::IMREAD_GRAYSCALE);
        if (img1.empty()) throw std::runtime_error("cannot read " + row.paths[1]);
      }
    } else {
      if (!kosha::read_tracks(args.tracks, row.t_ns, records)) {
        ++without_tracks;  // the front end did not process this image
        continue;
      }
    }

    // IMU: everything before the image time and one sample at or after it,
    // which Estimator::getIMUInterval() needs to close the interval.
    if (!started) {
      // The samples before the first image are averaged to find the direction
      // of gravity (Estimator::initFirstIMUPose); take a short stretch only.
      while (k < imu.size() && seconds(imu[k].t_ns) < t + td - imu_lead_s) ++k;
    }
    size_t last = k;
    while (last < imu.size() && seconds(imu[last].t_ns) < t + td) ++last;
    if (last >= imu.size()) {
      after_imu = static_cast<long>(images.size() - i);  // the IMU data ends before this image
      break;
    }
    for (; k <= last; ++k)
      estimator.inputIMU(seconds(imu[k].t_ns),
                         Eigen::Vector3d(imu[k].accel[0], imu[k].accel[1], imu[k].accel[2]),
                         Eigen::Vector3d(imu[k].gyro[0], imu[k].gyro[1], imu[k].gyro[2]));

    const long poses_before = kosha_vins::latestOdometry().count;
    if (args.native_frontend) {
      estimator.inputImage(t, img0, img1);
    } else {
      if (!feeder.build(records, t, frame)) {
        ++unreadable_time;
        continue;
      }
      estimator.inputFeature(t, frame);
    }
    started = true;
    ++fed;
    if (!estimator.featureBuf.empty())
      throw std::runtime_error("the estimator did not process the image at " + std::to_string(row.t_ns));

    if (!args.native_frontend) {
      if (reject_feedback) feeder.reject(estimator.koshaRejected);
    }
    estimator.koshaRejected.clear();

    const kosha_vins::LatestOdometry &odometry = kosha_vins::latestOdometry();
    if (odometry.count > poses_before) {
      const double p[3] = {odometry.P.x(), odometry.P.y(), odometry.P.z()};
      const double q[4] = {odometry.Q.x(), odometry.Q.y(), odometry.Q.z(), odometry.Q.w()};
      if (writer.write(row.t_ns, p, q) && first_pose_frame < 0) first_pose_frame = fed;
    }
    if (fed % 200 == 0) {
      writer.flush();
      std::printf("kosha_vins_fusion: %ld images, %ld poses, %.1f s\n", fed, writer.count(), timer.toc() * 1e-3);
      std::fflush(stdout);
    }
  }
  writer.flush();

  stats.set("frontend", args.native_frontend ? "native" : "disk_lightglue");
  stats.set("frames", fed);
  stats.set("poses", writer.count());
  stats.set("track_observations", feeder.observations);
  stats.set("stereo_observations", feeder.stereo_observations);
  stats.set("tracks_started", feeder.tracks_started);
  stats.set("tracks_rejected_by_back_end", feeder.tracks_rejected);
  stats.set("track_starts_over_limit", feeder.tracks_over_limit);
  stats.set("invalid_track_records", feeder.invalid_records);
  stats.set("images_listed", images.size());
  stats.set("images_without_tracks", without_tracks);
  stats.set("images_before_imu", before_imu);
  stats.set("images_after_imu", after_imu);
  stats.set("images_with_bad_time", unreadable_time);
  stats.set("first_pose_at_frame", first_pose_frame);
  stats.set("poses_dropped", writer.dropped());
  stats.set("cameras", NUM_OF_CAM);
  stats.set("seconds", timer.toc() * 1e-3);
  stats.write(kosha::join_path(args.output, "stats.txt"));
  std::printf("kosha_vins_fusion: done, %ld images fed, %ld poses\n", fed, writer.count());
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception &e) {
    std::cerr << "kosha_vins_fusion: " << e.what() << std::endl;
    return 1;
  }
}
