/*
 * ROS-free serial runner of the OpenVINS MSCKF on image files (ASL / EuRoC layout).
 *
 * ros1_serial_msckf.cpp does this from a ROS bag through ROS1Visualizer. This program feeds the same estimator
 * (VioManager, unchanged, with its own KLT tracker) the same way, without ROS:
 *
 *   kosha_serial_msckf <estimator_config.yaml> <frames.csv> <imu.csv> <output-folder> [standstill|openvins] [tracks-folder]
 *
 *   frames.csv  one line per image time: timestamp [ns],<cam0 image>[,<cam1 image>]
 *   imu.csv     timestamp [ns], gyro xyz [rad/s], accel xyz [m/s^2]   (ASL layout; header lines are skipped)
 *
 * As ROS1Visualizer: an image is dropped when it comes sooner than 1 / track_frequency after the last one; the
 * images wait in a queue and are processed once an IMU sample is newer than the image time (with the current
 * camera-IMU time offset); the masks of the config are used, else empty masks.
 * Start of the filter (5th argument):
 *   standstill            the recording starts at rest: the filter is started 0.5 s after the first image with zero
 *                         velocity, zero biases and the attitude from the mean accelerometer reading of that time
 *                         (what OpenVINS's static initializer computes), through VioManager::initialize_with_gt.
 *                         The images of that half second are not used.
 *   openvins (default)    OpenVINS's own initializer (init_* of the config), tried on every image until it succeeds.
 *
 * External tracks (6th argument): a folder with one file <cam0 image name>.bin per image, records of
 * int32 track id, int32 camera, float32 x, float32 y (little-endian; kosha_openvins/tracks_io.py). Then these points
 * are the feature observations of the image, in place of the ones OpenVINS's KLT tracker would find (TrackExternal
 * below takes the place of VioManager's tracker and writes into the same feature database). Everything after the
 * tracker is unchanged.
 *
 * The images are read from disk by background threads, a few frames ahead of the estimator (KOSHA_READ_AHEAD frames,
 * default 24; 0 reads them in the main thread): a network volume is slow per file, not in parallel. What the estimator
 * gets, and in which order, does not change.
 *
 * Output (the files the Python runner reads):
 *   estimate.txt        timestamp[ns] tx ty tz qx qy qz qw   world from IMU, one row per processed image
 *   frames.csv          per image: state (position, velocity, biases, time offset), tracked features
 *   reconstruction.ply  the features OpenVINS triangulated for its active tracks and its SLAM features, each at
 *                       its last estimate, with the cam0 image intensity as color
 * and on stdout the lines "Initialized ...", "Calibration: ...", "Stage times ...", "Map: ...".
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of the GNU General
 * Public License as published by the Free Software Foundation, either version 3 of the License, or (at your
 * option) any later version. It is distributed WITHOUT ANY WARRANTY; see <https://www.gnu.org/licenses/>.
 */

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <Eigen/Eigen>
#include <Eigen/Geometry>
#include <opencv2/opencv.hpp>

#include "cam/CamBase.h"
#include "core/VioManager.h"
#include "core/VioManagerOptions.h"
#include "feat/FeatureDatabase.h"
#include "state/State.h"
#include "track/TrackBase.h"
#include "utils/opencv_yaml_parse.h"
#include "utils/print.h"
#include "utils/quat_ops.h"
#include "utils/sensor_data.h"

using namespace ov_msckf;

namespace {

struct ImuSample {
  int64_t t_ns;
  Eigen::Vector3d gyro;
  Eigen::Vector3d accel;
};

struct Frame {
  int64_t t_ns;
  std::vector<std::string> images; // one path per camera
};

std::vector<std::string> split(const std::string &line, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(line);
  std::string item;
  while (std::getline(ss, item, sep)) {
    while (!item.empty() && (item.back() == '\r' || item.back() == ' '))
      item.pop_back();
    out.push_back(item);
  }
  return out;
}

// timestamp [ns], w_x, w_y, w_z [rad/s], a_x, a_y, a_z [m/s^2]; header lines are skipped
std::vector<ImuSample> read_imu_csv(const std::string &path) {
  std::ifstream in(path);
  if (!in.is_open())
    throw std::runtime_error("cannot open the IMU file " + path);
  std::vector<ImuSample> out;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] < '0' || line[0] > '9')
      continue;
    for (char &c : line)
      if (c == ',')
        c = ' ';
    std::istringstream ss(line);
    ImuSample s;
    double v[6];
    if (!(ss >> s.t_ns >> v[0] >> v[1] >> v[2] >> v[3] >> v[4] >> v[5]))
      continue;
    s.gyro << v[0], v[1], v[2];
    s.accel << v[3], v[4], v[5];
    if (!out.empty() && s.t_ns <= out.back().t_ns)
      continue; // duplicated or out-of-order sample
    out.push_back(s);
  }
  if (out.empty())
    throw std::runtime_error("no IMU samples in " + path);
  return out;
}

std::vector<Frame> read_frames_csv(const std::string &path, size_t num_cams) {
  std::ifstream in(path);
  if (!in.is_open())
    throw std::runtime_error("cannot open the frame list " + path);
  std::vector<Frame> out;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] < '0' || line[0] > '9')
      continue;
    std::vector<std::string> cells = split(line, ',');
    if (cells.size() < 1 + num_cams)
      throw std::runtime_error("frame list " + path + ": a line has fewer than " + std::to_string(num_cams) + " images");
    Frame f;
    f.t_ns = std::stoll(cells[0]);
    for (size_t c = 0; c < num_cams; c++)
      f.images.push_back(cells[1 + c]);
    if (!out.empty() && f.t_ns <= out.back().t_ns)
      continue;
    out.push_back(f);
  }
  if (out.empty())
    throw std::runtime_error("no frames in " + path);
  return out;
}

// Feature observations from track files, in place of a tracker. It writes into the feature database it is given
// (the one VioManager's initializer and updaters already hold).
class TrackExternal : public ov_core::TrackBase {
public:
  TrackExternal(std::unordered_map<size_t, std::shared_ptr<ov_core::CamBase>> cameras, int numaruco,
                std::shared_ptr<ov_core::FeatureDatabase> db)
      : TrackBase(cameras, 0, numaruco, false, ov_core::TrackBase::HistogramMethod::NONE) {
    database = db;
    id_offset = currid.load(); // ids up to 4 * numaruco are aruco tags for OpenVINS
  }

  /// The track file of the image that is fed next
  void set_next(const std::string &path) { next_path = path; }

  size_t num_records = 0, num_files = 0;

  void feed_new_camera(const ov_core::CameraData &message) override {
    std::ifstream in(next_path, std::ios::binary);
    if (!in.is_open())
      throw std::runtime_error("cannot open the track file " + next_path);
    std::unordered_map<size_t, std::vector<cv::KeyPoint>> pts;
    std::unordered_map<size_t, std::vector<size_t>> ids;
    std::unordered_map<size_t, cv::Mat> masks; // as the KLT tracker: no point where the mask is set
    for (size_t k = 0; k < message.sensor_ids.size(); k++) {
      const size_t cam = (size_t)message.sensor_ids.at(k);
      pts[cam] = {};
      ids[cam] = {};
      masks[cam] = message.masks.at(k);
    }
    struct Record {
      int32_t id, cam;
      float x, y;
    } r;
    while (in.read(reinterpret_cast<char *>(&r), sizeof(Record))) {
      const size_t cam = (size_t)r.cam;
      if (r.id < 0 || pts.find(cam) == pts.end() || !std::isfinite(r.x) || !std::isfinite(r.y))
        continue; // a camera that is not used in this run
      const cv::Mat &mask = masks.at(cam);
      const int mx = (int)r.x, my = (int)r.y;
      if (!mask.empty() && (mx < 0 || my < 0 || mx >= mask.cols || my >= mask.rows || mask.at<uint8_t>(my, mx) > 127))
        continue; // masked part of the image (TUM-VI: outside the fisheye circle)
      const size_t id = id_offset + (size_t)r.id;
      const cv::Point2f npt = camera_calib.at(cam)->undistort_cv(cv::Point2f(r.x, r.y));
      database->update_feature(id, message.timestamp, cam, r.x, r.y, npt.x, npt.y);
      pts[cam].emplace_back(cv::Point2f(r.x, r.y), 1.0f);
      ids[cam].push_back(id);
      num_records++;
    }
    num_files++;
    std::lock_guard<std::mutex> lckv(mtx_last_vars);
    for (size_t k = 0; k < message.sensor_ids.size(); k++) {
      const size_t cam = (size_t)message.sensor_ids.at(k);
      img_last[cam] = message.images.at(k);
      img_mask_last[cam] = message.masks.at(k);
      pts_last[cam] = pts[cam];
      ids_last[cam] = ids[cam];
    }
  }

private:
  std::string next_path;
  size_t id_offset = 0;
};

// VioManager with its tracker replaced by TrackExternal (trackFEATS is a protected member)
class ExternalTracksVioManager : public VioManager {
public:
  explicit ExternalTracksVioManager(VioManagerOptions &params) : VioManager(params) {}
  std::shared_ptr<TrackExternal> use_external_tracks() {
    auto tracker = std::make_shared<TrackExternal>(state->_cam_intrinsics_cameras, state->_options.max_aruco_features,
                                                   trackFEATS->get_feature_database());
    trackFEATS = tracker;
    return tracker;
  }
};

std::string file_stem(const std::string &path) {
  const size_t slash = path.find_last_of('/');
  const std::string name = (slash == std::string::npos) ? path : path.substr(slash + 1);
  const size_t dot = name.find_last_of('.');
  return (dot == std::string::npos) ? name : name.substr(0, dot);
}

double seconds_since(const std::chrono::steady_clock::time_point &t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace

int main(int argc, char **argv) {

  if (argc < 5) {
    std::printf("usage: %s <estimator_config.yaml> <frames.csv> <imu.csv> <output-folder> [standstill|openvins] [tracks-folder]\n",
                argv[0]);
    return EXIT_FAILURE;
  }
  const std::string config_path = argv[1];
  const std::string frames_path = argv[2];
  const std::string imu_path = argv[3];
  const std::string out_dir = argv[4];
  const std::string init_mode = (argc > 5) ? argv[5] : "openvins";
  if (init_mode != "standstill" && init_mode != "openvins") {
    std::printf("ERROR: the start is standstill or openvins, not %s\n", init_mode.c_str());
    return EXIT_FAILURE;
  }
  const bool standstill = (init_mode == "standstill");
  const std::string tracks_dir = (argc > 6) ? argv[6] : "";
  // Line-buffered: the Python runner reads this through a pipe and must see every line as it is printed
  std::setvbuf(stdout, nullptr, _IOLBF, 0);

  // Load the config, as ros1_serial_msckf.cpp
  auto parser = std::make_shared<ov_core::YamlParser>(config_path);
  std::string verbosity = "INFO";
  parser->parse_config("verbosity", verbosity);
  ov_core::Printer::setPrintLevel(verbosity);

  VioManagerOptions params;
  params.print_and_load(parser);
  params.use_multi_threading_subs = false; // serial: one image at a time, repeatable
  if (!parser->successful()) {
    std::printf("ERROR: unable to parse all parameters of %s\n", config_path.c_str());
    return EXIT_FAILURE;
  }
  const size_t num_cams = (size_t)params.state_options.num_cameras;
  if (num_cams < 1 || num_cams > 2) {
    std::printf("ERROR: 1 or 2 cameras are supported (as in ros1_serial_msckf), the config has %zu\n", num_cams);
    return EXIT_FAILURE;
  }

  std::vector<Frame> frames;
  std::vector<ImuSample> imu;
  try {
    frames = read_frames_csv(frames_path, num_cams);
    imu = read_imu_csv(imu_path);
  } catch (const std::exception &e) {
    std::printf("ERROR: %s\n", e.what());
    return EXIT_FAILURE;
  }
  // Times are passed to the estimator relative to the first image minus 10 s: doubles then keep full precision.
  const int64_t t_base_ns = frames.front().t_ns - 10000000000LL;
  auto to_sec = [&](int64_t t_ns) { return (double)(t_ns - t_base_ns) * 1e-9; };
  auto to_ns = [&](double t) { return t_base_ns + (int64_t)std::llround(t * 1e9); };
  std::printf("[kosha]: %zu frames, %zu cameras, %zu IMU samples\n", frames.size(), num_cams, imu.size());

  auto sys = std::make_shared<ExternalTracksVioManager>(params);
  std::shared_ptr<TrackExternal> external;
  if (!tracks_dir.empty()) {
    external = sys->use_external_tracks();
    std::printf("[kosha]: feature observations from the track files in %s (OpenVINS's KLT tracker is not used)\n",
                tracks_dir.c_str());
  }

  // Calibration the run starts from (camera 0), to report what the estimator changes
  const Eigen::VectorXd extrinsics0 = params.camera_extrinsics.at(0); // q_ItoC (JPL, xyzw), p_IinC
  const Eigen::Matrix<double, 4, 1> q_ItoC_0 = extrinsics0.block(0, 0, 4, 1);
  const Eigen::Matrix3d R_ItoC_0 = ov_core::quat_2_Rot(q_ItoC_0);
  const Eigen::Vector3d p_IinC_0 = extrinsics0.block(4, 0, 3, 1);

  std::FILE *f_est = std::fopen((out_dir + "/estimate.txt").c_str(), "w");
  std::FILE *f_frames = std::fopen((out_dir + "/frames.csv").c_str(), "w");
  if (f_est == nullptr || f_frames == nullptr) {
    std::printf("ERROR: cannot write into %s\n", out_dir.c_str());
    return EXIT_FAILURE;
  }
  std::fprintf(f_est, "# timestamp[ns] tx ty tz qx qy qz qw (world from IMU)\n");
  std::fprintf(f_frames, "image,time,features,slam_features,clones,px,py,pz,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz,time_offset\n");

  // Map: last estimate of every triangulated active track and SLAM feature, and the image intensity at it
  std::unordered_map<size_t, Eigen::Vector3d> map_points;
  std::unordered_map<size_t, int> map_intensity;

  std::deque<std::pair<size_t, ov_core::CameraData>> camera_queue; // (image index, message)
  const double time_delta = 1.0 / params.track_frequency;

  // As ROS1Visualizer: an image that comes sooner than 1 / track_frequency after the last used one is dropped.
  // This depends on the image times only, so it is decided here and the dropped images are never read.
  // Standstill start: the filter starts at the first IMU sample 0.5 s after the first image (and after the first
  // IMU sample); the images up to then are not used (keep = 2).
  const int64_t standstill_window_ns = 500000000LL;
  int64_t t_start_ns = 0;
  if (standstill) {
    t_start_ns = std::max(frames.front().t_ns, imu.front().t_ns) + standstill_window_ns;
    if (t_start_ns >= imu.back().t_ns || t_start_ns >= frames.back().t_ns) {
      std::printf("ERROR: the data is shorter than the standstill start (0.5 s)\n");
      return EXIT_FAILURE;
    }
  }
  bool started = false;
  size_t num_before_start = 0;
  std::vector<char> keep(frames.size(), 1);
  {
    double last_camera_time = -1.0;
    for (size_t j = 0; j < frames.size(); j++) {
      if (standstill && frames[j].t_ns <= t_start_ns) {
        keep[j] = 2;
        num_before_start++;
        continue;
      }
      const double timestamp = to_sec(frames[j].t_ns);
      if (last_camera_time >= 0.0 && timestamp < last_camera_time + time_delta)
        keep[j] = 0;
      else
        last_camera_time = timestamp;
    }
  }

  // Background reading of the images, read_ahead used frames ahead of the estimator
  size_t read_ahead = 24;
  if (const char *env = std::getenv("KOSHA_READ_AHEAD"))
    read_ahead = (size_t)std::max(0, std::atoi(env));
  auto load_images = [&frames, num_cams](size_t j) {
    std::vector<cv::Mat> images;
    for (size_t c = 0; c < num_cams; c++)
      images.push_back(cv::imread(frames[j].images[c], cv::IMREAD_GRAYSCALE));
    return images;
  };
  std::deque<std::pair<size_t, std::future<std::vector<cv::Mat>>>> reading; // (image index, its images)
  size_t next_to_read = 0;
  auto fill_reading = [&]() {
    while (read_ahead > 0 && reading.size() < read_ahead && next_to_read < frames.size()) {
      const size_t j = next_to_read++;
      if (keep[j] == 1)
        reading.emplace_back(j, std::async(std::launch::async, load_images, j));
    }
  };
  fill_reading();
  std::printf("[kosha]: images are read %zu frames ahead by background threads\n", read_ahead);
  size_t next_frame = 0, num_dropped = 0, num_processed = 0, num_poses = 0;
  long init_image = -1;
  double load_s = 0.0, process_s = 0.0, distance = 0.0;
  Eigen::Vector3d last_pos = Eigen::Vector3d::Zero();
  bool have_last_pos = false, diverged = false;
  const auto wall0 = std::chrono::steady_clock::now();

  for (size_t i = 0; i < imu.size() && !diverged; i++) {

    // Images taken before this IMU sample join the queue (read from disk here)
    while (next_frame < frames.size() && frames[next_frame].t_ns <= imu[i].t_ns) {
      const Frame &frame = frames[next_frame];
      const size_t index = next_frame++;
      const double timestamp = to_sec(frame.t_ns);
      if (keep[index] != 1) {
        if (keep[index] == 0)
          num_dropped++; // as ROS1Visualizer: faster than track_frequency
        continue;
      }
      const auto t_load = std::chrono::steady_clock::now();
      std::vector<cv::Mat> loaded;
      if (!reading.empty() && reading.front().first == index) {
        loaded = reading.front().second.get();
        reading.pop_front();
        fill_reading();
      } else {
        loaded = load_images(index);
      }
      ov_core::CameraData message;
      message.timestamp = timestamp;
      for (size_t c = 0; c < num_cams; c++) {
        cv::Mat image = loaded[c];
        if (image.empty()) {
          std::printf("ERROR: cannot read the image %s\n", frame.images[c].c_str());
          return EXIT_FAILURE;
        }
        message.sensor_ids.push_back((int)c);
        message.images.push_back(image);
        if (params.use_mask)
          message.masks.push_back(params.masks.at(c));
        else
          message.masks.push_back(cv::Mat::zeros(image.rows, image.cols, CV_8UC1));
      }
      load_s += seconds_since(t_load);
      camera_queue.emplace_back(index, message);
    }

    // IMU sample
    ov_core::ImuData sample;
    sample.timestamp = to_sec(imu[i].t_ns);
    sample.wm = imu[i].gyro;
    sample.am = imu[i].accel;
    sys->feed_measurement_imu(sample);

    // Standstill start at this IMU sample: attitude from the mean accelerometer reading of the last 0.5 s
    if (standstill && !started && imu[i].t_ns >= t_start_ns) {
      Eigen::Vector3d a_avg = Eigen::Vector3d::Zero(), w_avg = Eigen::Vector3d::Zero();
      size_t count = 0;
      for (size_t k = i + 1; k-- > 0 && imu[k].t_ns >= imu[i].t_ns - standstill_window_ns;) {
        a_avg += imu[k].accel;
        w_avg += imu[k].gyro;
        count++;
      }
      a_avg /= (double)count;
      w_avg /= (double)count;
      // R_GtoI with the measured specific force (up, at rest) as its third column; the yaw is free
      const Eigen::Vector3d z_axis = a_avg.normalized();
      Eigen::Vector3d x_axis = Eigen::Vector3d::UnitX() - z_axis * z_axis.x();
      if (x_axis.norm() < 0.1)
        x_axis = Eigen::Vector3d::UnitY() - z_axis * z_axis.y();
      x_axis.normalize();
      Eigen::Matrix3d R_GtoI;
      R_GtoI.col(0) = x_axis;
      R_GtoI.col(1) = z_axis.cross(x_axis);
      R_GtoI.col(2) = z_axis;
      Eigen::Matrix<double, 17, 1> imustate = Eigen::Matrix<double, 17, 1>::Zero(); // time, q_GtoI, p, v, bg, ba
      imustate(0) = sample.timestamp;
      imustate.block(1, 0, 4, 1) = ov_core::rot_2_quat(R_GtoI);
      sys->initialize_with_gt(imustate);
      started = true;
      std::printf("[kosha]: standstill start %.2f s after the first image: |accel| %.3f m/s^2 (gravity %.3f), "
                  "|gyro| %.4f rad/s over %zu IMU samples; %zu images before it are not used\n",
                  1e-9 * (double)(imu[i].t_ns - frames.front().t_ns), a_avg.norm(), params.gravity_mag, w_avg.norm(), count,
                  num_before_start);
      if (std::abs(a_avg.norm() - params.gravity_mag) > 0.5 || w_avg.norm() > 0.3)
        std::printf("[kosha]: WARNING: the IMU does not look at rest in that time; try the start 'openvins'\n");
    }

    // Images older than this IMU sample (in the camera clock) are processed
    const double timestamp_imu_inC = sample.timestamp - sys->get_state()->_calib_dt_CAMtoIMU->value()(0);
    while (!camera_queue.empty() && camera_queue.front().second.timestamp < timestamp_imu_inC) {
      const size_t index = camera_queue.front().first;
      const ov_core::CameraData message = camera_queue.front().second;
      camera_queue.pop_front();
      const auto t_process = std::chrono::steady_clock::now();
      if (external)
        external->set_next(tracks_dir + "/" + file_stem(frames[index].images[0]) + ".bin");
      try {
        sys->feed_measurement_camera(message);
      } catch (const std::runtime_error &e) {
        std::printf("ERROR: %s\n", e.what());
        return EXIT_FAILURE;
      }
      process_s += seconds_since(t_process);
      num_processed++;
      if (!sys->initialized() && num_processed % 50 == 0) {
        std::printf("[kosha]: image %zu / %zu, no pose yet, %.1f images/s (per image: reading %.0f ms, openvins %.0f ms)\n",
                    index + 1, frames.size(), (double)num_processed / std::max(seconds_since(wall0), 1e-9),
                    1e3 * load_s / (double)num_processed, 1e3 * process_s / (double)num_processed);
      }

      auto state = sys->get_state();
      if (!sys->initialized() || state->_timestamp != message.timestamp)
        continue;
      if (init_image < 0) {
        init_image = (long)index;
        std::printf("[kosha]: Initialized (%s) at image %zu (%.2f s after the first image)\n", init_mode.c_str(), index,
                    message.timestamp - to_sec(frames.front().t_ns));
      }

      const Eigen::Matrix3d R_ItoG = state->_imu->Rot().transpose();
      const Eigen::Vector3d p = state->_imu->pos();
      const Eigen::Vector3d v = state->_imu->vel();
      const Eigen::Vector3d bg = state->_imu->bias_g();
      const Eigen::Vector3d ba = state->_imu->bias_a();
      const double dt = state->_calib_dt_CAMtoIMU->value()(0);
      Eigen::Quaterniond q(R_ItoG);
      q.normalize();
      if (!p.allFinite() || !q.coeffs().allFinite() || p.norm() > 1e6) {
        std::printf("[kosha]: Odometry stopped at image %zu: the estimate diverged\n", index);
        diverged = true;
        break;
      }

      // Active tracks OpenVINS triangulated for this image, and its SLAM features
      double active_time = 0.0;
      std::unordered_map<size_t, Eigen::Vector3d> posinG, uvd;
      sys->get_active_tracks(active_time, posinG, uvd);
      size_t tracked = 0;
      if (active_time == message.timestamp) {
        tracked = uvd.size();
        const cv::Mat &image0 = message.images.at(0);
        for (const auto &feat : posinG) {
          if (!feat.second.allFinite())
            continue;
          map_points[feat.first] = feat.second;
          const auto pixel = uvd.find(feat.first);
          if (pixel != uvd.end()) {
            const int px = (int)std::lround(pixel->second(0)), py = (int)std::lround(pixel->second(1));
            if (px >= 0 && py >= 0 && px < image0.cols && py < image0.rows)
              map_intensity[feat.first] = image0.at<uchar>(py, px);
          }
        }
      }

      // The state is at the image time in the camera clock; in the IMU clock it is dt later
      const double time_inI = message.timestamp + dt;
      const int64_t t_ns = to_ns(time_inI);
      std::fprintf(f_est, "%" PRId64 " %.9f %.9f %.9f %.9f %.9f %.9f %.9f\n", t_ns, p.x(), p.y(), p.z(), q.x(), q.y(), q.z(), q.w());
      std::fprintf(f_frames, "%zu,%.9f,%zu,%zu,%zu,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f\n", index,
                   (double)t_ns * 1e-9, tracked, state->_features_SLAM.size(), state->_clones_IMU.size(), p.x(), p.y(), p.z(), v.x(),
                   v.y(), v.z(), bg.x(), bg.y(), bg.z(), ba.x(), ba.y(), ba.z(), dt);
      if (have_last_pos)
        distance += (p - last_pos).norm();
      last_pos = p;
      have_last_pos = true;
      num_poses++;
      if (num_poses % 100 == 0) {
        std::printf("[kosha]: image %zu / %zu, %zu poses, path %.1f m, %.1f images/s (per image: reading %.0f ms, openvins %.0f ms)\n",
                    index + 1, frames.size(), num_poses, distance, (double)num_processed / std::max(seconds_since(wall0), 1e-9),
                    1e3 * load_s / (double)num_processed, 1e3 * process_s / (double)num_processed);
        std::fflush(stdout);
      }
    }
  }
  std::fclose(f_est);
  std::fclose(f_frames);
  const double wall = seconds_since(wall0);

  // What the estimator changed in the calibration (camera 0), relative to the config
  auto state = sys->get_state();
  if (init_image >= 0) {
    const Eigen::Matrix3d R_ItoC = state->_calib_IMUtoCAM.at(0)->Rot();
    const Eigen::Vector3d p_IinC = state->_calib_IMUtoCAM.at(0)->pos();
    const Eigen::AngleAxisd rotation(R_ItoC * R_ItoC_0.transpose());
    const Eigen::Vector3d dphi = rotation.angle() * rotation.axis() * 180.0 / M_PI;
    const Eigen::Vector3d dp = 100.0 * (p_IinC - p_IinC_0);
    std::ostringstream intrinsics;
    intrinsics << state->_cam_intrinsics.at(0)->value().transpose().format(Eigen::IOFormat(8, Eigen::DontAlignCols, ",", ","));
    std::printf("[kosha]: Calibration: time_offset=%.9f extrinsic_rotation_deg=%.6f,%.6f,%.6f "
                "extrinsic_translation_cm=%.6f,%.6f,%.6f camera_params=%s\n",
                state->_calib_dt_CAMtoIMU->value()(0), dphi.x(), dphi.y(), dphi.z(), dp.x(), dp.y(), dp.z(), intrinsics.str().c_str());
  } else {
    std::printf("[kosha]: the estimator never initialized (see the [init] messages above)\n");
  }

  // Map
  {
    std::ofstream ply(out_dir + "/reconstruction.ply");
    ply << "ply\nformat ascii 1.0\ncomment OpenVINS map: triangulated active tracks and SLAM features, world frame of the estimate [m]\n"
        << "element vertex " << map_points.size() << "\nproperty float x\nproperty float y\nproperty float z\n"
        << "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";
    ply.precision(7);
    for (const auto &point : map_points) {
      const auto intensity = map_intensity.find(point.first);
      const int gray = (intensity != map_intensity.end()) ? intensity->second : 128;
      ply << point.second.x() << ' ' << point.second.y() << ' ' << point.second.z() << ' ' << gray << ' ' << gray << ' ' << gray << '\n';
    }
    std::printf("[kosha]: Map: %zu points written to %s/reconstruction.ply\n", map_points.size(), out_dir.c_str());
  }

  const double per_image = 1e3 / (double)std::max<size_t>(1, num_processed);
  std::printf("[kosha]: Stage times [ms per image]: images=%zu image_load=%.3f openvins=%.3f\n", num_processed, per_image * load_s,
              per_image * process_s);
  std::printf("[kosha]: Run summary: frames=%zu processed=%zu before_start=%zu dropped_by_track_frequency=%zu poses=%zu initialized_image=%ld "
              "path_length_m=%.3f wall_s=%.1f\n",
              frames.size(), num_processed, num_before_start, num_dropped, num_poses, init_image, distance, wall);

  if (external)
    std::printf("[kosha]: External tracks: %zu observations from %zu files (%.1f per image)\n", external->num_records,
                external->num_files, (double)external->num_records / (double)std::max<size_t>(1, external->num_files));

  // 0: poses were written; 2: no pose at all; 3: diverged
  if (num_poses == 0)
    return 2;
  return diverged ? 3 : EXIT_SUCCESS;
}
