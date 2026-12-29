// kosha_envio: EnVIO (https://github.com/lastflowers/envio) without ROS.
//
//   kosha_envio --input DIR --tracks DIR --output DIR [--native-frontend]
//               [--config FILE]
//
// Default mode: the filter is driven by the track files of the DISK +
// LightGlue + MAGSAC++ front end (track_backend.cpp). With --native-frontend
// EnVIO's own image processing (vision_meas::processStereoImage) and its
// photometric update run on the same images.
//
// The main loop reproduces envio_node.cpp (getMeasurements() and process()):
// which IMU samples belong to an image, the initialization from the first
// NUM_INIT_SAMPLES_ IMU samples, the time steps of the propagation. The
// differences are that nothing runs in threads and no image is dropped.
//
// This file is derived from EnVIO's src/envio_node.cpp (Copyright (c) 2021
// Jae Hyung Jung, GPLv3) and is distributed under the GNU General Public
// License version 3.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Geometry>
#include <opencv2/imgcodecs.hpp>

#include "track_backend.h"  // includes core/sl_iekf.h and kosha_io.hpp

namespace {

// envio_config.txt: one "name value..." line per parameter, '#' starts a
// comment line. A name that begins with "native:" is used only with
// --native-frontend and then replaces the parameter of the same name.
void loadConfig(const std::string &path, bool native_frontend) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open the configuration file " + path);
  std::map<std::string, std::string> &table = ros::kosha_param_table();
  std::map<std::string, std::string> native_only;
  std::string line;
  while (std::getline(f, line)) {
    const size_t a = line.find_first_not_of(" \t\r\n");
    if (a == std::string::npos || line[a] == '#') continue;
    const size_t b = line.find_last_not_of(" \t\r\n");
    line = line.substr(a, b - a + 1);
    const size_t sep = line.find_first_of(" \t");
    if (sep == std::string::npos) throw std::runtime_error(path + ": no value in line '" + line + "'");
    std::string key = line.substr(0, sep);
    const size_t v = line.find_first_not_of(" \t", sep);
    const std::string value = v == std::string::npos ? std::string() : line.substr(v);
    const std::string prefix = "native:";
    if (key.compare(0, prefix.size(), prefix) == 0) native_only[key.substr(prefix.size())] = value;
    else table[key] = value;
  }
  if (native_frontend)
    for (const auto &kv : native_only) table[kv.first] = kv.second;
}

cv::Mat readGray(const std::string &path) {
  cv::Mat img = cv::imread(path, cv::IMREAD_GRAYSCALE);
  if (img.empty()) throw std::runtime_error("cannot read the image " + path);
  return img;
}

}  // namespace

int run(int argc, char **argv) {
  const kosha::Args args = kosha::parse_args(argc, argv);
  const std::string config_path = args.get("config", kosha::join_path(args.output, "envio_config.txt"));
  loadConfig(config_path, args.native_frontend);

  const std::vector<kosha::ImageRow> images = kosha::read_images(args.input);
  const std::vector<kosha::ImuRow> imu = kosha::read_imu(args.input);
  if (imu.empty()) throw std::runtime_error("imu.csv holds no samples");
  if (args.native_frontend && images.front().paths.size() < 2)
    throw std::runtime_error("the native front end of EnVIO needs two cameras");

  ros::NodeHandle n;
  int verbose = 0, seed = 1;
  double init_max_gyro = 0.05;
  n.param<int>("/envio_node/kosha/verbose", verbose, 0);
  n.param<int>("/envio_node/kosha/seed", seed, 1);
  n.param<double>("/envio_node/kosha/init_max_gyro", init_max_gyro, 0.05);

  // The filter object holds Eigen members and a random generator; it lives
  // on the heap for the whole run.
  std::unique_ptr<nesl::sl_iekf> estimator_ptr(new nesl::sl_iekf());
  nesl::sl_iekf &estimator = *estimator_ptr;
  estimator.LoadParameters(n);
  // sl_iekf seeds the generator of its ensembles from the clock; a fixed
  // seed makes a run repeatable.
  kosha_envio::TrackBackend::seed(estimator, static_cast<unsigned int>(seed));
  const M3d R_vi = estimator.Rvi_;

  kosha_envio::TrackBackend backend(estimator);
  if (args.native_frontend) {
    nesl::vision_meas::LoadParameters(n);
    int stereo_warp = 0;
    n.param<int>("/envio_node/kosha/stereo_warp", stereo_warp, 0);
    nesl::vision_meas::kosha_stereo_warp_ = stereo_warp;
    std::cerr << "kosha_envio: native front end, stereo_warp " << stereo_warp << std::endl;
  } else {
    backend.configure(n);
    std::cerr << "kosha_envio: track files, " << backend.describe() << std::endl;
  }
  std::cerr << "kosha_envio: " << images.size() << " images, " << imu.size() << " IMU samples, "
            << "initialization from more than " << estimator.NUM_INIT_SAMPLES_ << " IMU samples" << std::endl;
  if (!verbose) std::cout.setstate(std::ios_base::failbit);  // EnVIO prints several lines per image

  // Times in seconds from the first sample: a double holds them exactly
  // enough, which it does not for Unix times in nanoseconds.
  const int64_t t_base = std::min(imu.front().t_ns, images.front().t_ns);
  auto seconds = [t_base](int64_t t_ns) { return static_cast<double>(t_ns - t_base) * 1e-9; };
  const double td = estimator.getTimeOffset();  // t_imu = t_cam + td

  kosha::TrajectoryWriter trajectory(kosha::join_path(args.output, "estimate.txt"));
  kosha::Stats stats;

  // State of envio_node.cpp
  std::vector<sensor_msgs::ImuConstPtr> imu_init_buf;
  double last_imu_t = 0, last_img_t = 0;
  bool init_filter = false, flag_update = false;

  size_t imu_next = 0;  // first IMU sample that has not been used
  long frames_fed = 0, frames_thrown = 0, frames_init = 0, frames_no_tracks = 0;
  long native_features = 0, features_sum = 0;
  bool diverged = false, gyro_bias_reset = false;
  int64_t diverged_at = 0;
  std::vector<kosha::TrackRecord> records;
  const auto wall_start = std::chrono::steady_clock::now();

  for (size_t k = 0; k < images.size(); k++) {
    const kosha::ImageRow &row = images[k];
    const double img_t = seconds(row.t_ns) + td;

    // getMeasurements(): an image is processed once an IMU sample after it
    // exists; an image with no IMU sample before it is thrown away.
    if (!(seconds(imu.back().t_ns) > img_t)) break;
    if (imu_next >= imu.size() || !(seconds(imu[imu_next].t_ns) < img_t)) {
      frames_thrown++;
      continue;
    }
    std::vector<sensor_msgs::ImuConstPtr> IMUs;
    while (imu_next < imu.size() && seconds(imu[imu_next].t_ns) <= img_t) {
      const kosha::ImuRow &s = imu[imu_next++];
      // imu_callback(): rotate the sample into the vehicle frame (R_vi is
      // the identity with the configuration written for this benchmark).
      const V3d f_rot = R_vi * V3d(s.accel[0], s.accel[1], s.accel[2]);
      const V3d w_rot = R_vi * V3d(s.gyro[0], s.gyro[1], s.gyro[2]);
      std::shared_ptr<sensor_msgs::Imu> m = std::make_shared<sensor_msgs::Imu>();
      m->header.stamp = ros::Time(seconds(s.t_ns));
      m->angular_velocity.x = w_rot(0);
      m->angular_velocity.y = w_rot(1);
      m->angular_velocity.z = w_rot(2);
      m->linear_acceleration.x = f_rot(0);
      m->linear_acceleration.y = f_rot(1);
      m->linear_acceleration.z = f_rot(2);
      IMUs.push_back(m);
    }
    frames_fed++;

    if (!init_filter) {
      // process(): the filter starts from the mean of the first IMU samples
      // (roll and pitch from the accelerometer, gyroscope bias = mean rate,
      // zero velocity). EnVIO needs the device at rest during this time.
      frames_init++;
      imu_init_buf.insert(imu_init_buf.end(), IMUs.begin(), IMUs.end());
      if (static_cast<long>(imu_init_buf.size()) > static_cast<long>(estimator.NUM_INIT_SAMPLES_)) {
        estimator.InitializeState(imu_init_buf);
        const V3d bg0 = estimator.bg();
        if (init_max_gyro > 0 && bg0.norm() > init_max_gyro) {
          // The mean rotation rate is larger than a gyroscope bias can be:
          // the device was turning, so the mean is not the bias.
          kosha_envio::TrackBackend::setGyroBias(estimator, V3d::Zero());
          gyro_bias_reset = true;
          std::cerr << "kosha_envio: mean rotation rate " << bg0.norm() << " rad/s during the "
                    << "initialization: the device was not at rest; gyroscope bias set to zero" << std::endl;
        }
        imu_init_buf.clear();
        last_imu_t = IMUs.back()->header.stamp.toSec();
        last_img_t = img_t;
        init_filter = true;
        std::cerr << "kosha_envio: initialized at image " << k << " (" << row.t_ns << " ns)" << std::endl;
      }
      continue;
    }

    // INS prediction, as process()
    for (const sensor_msgs::ImuConstPtr &imu_msg : IMUs) {
      const double now_imu_t = imu_msg->header.stamp.toSec();
      double imu_dt;
      if (flag_update) {
        flag_update = false;
        imu_dt = now_imu_t - last_img_t;
      } else {
        imu_dt = now_imu_t - last_imu_t;
      }
      last_imu_t = now_imu_t;
      estimator.propagate(imu_msg, imu_dt);
    }
    const double gap = img_t - IMUs.back()->header.stamp.toSec();
    estimator.propagate(IMUs.back(), gap);

    // Vision measurement
    if (args.native_frontend) {
      std_msgs::Header header;
      header.seq = static_cast<uint32_t>(k);
      header.stamp = ros::Time(seconds(row.t_ns));
      std::shared_ptr<sensor_msgs::Image> img_l = std::make_shared<sensor_msgs::Image>();
      std::shared_ptr<sensor_msgs::Image> img_r = std::make_shared<sensor_msgs::Image>();
      img_l->header = header;
      img_r->header = header;
      img_l->image = readGray(row.paths[0]);
      img_r->image = readGray(row.paths.at(1));
      nesl::vision_meas vis_meas(header);
      const sensor_msgs::ImageConstPtr img_l_const = img_l, img_r_const = img_r;
      vis_meas.processStereoImage(img_l_const, img_r_const, estimator.mask());
      native_features += static_cast<long>(vis_meas.u_l().size());
      estimator.processMeasurement(vis_meas);
    } else {
      if (!kosha::read_tracks(args.tracks, row.t_ns, records)) {
        // No track file: the image carries no measurement. All features
        // leave the state and the pose is the IMU prediction.
        frames_no_tracks++;
        records.clear();
      }
      cv::Mat img_l;
      if (backend.needsImage()) img_l = readGray(row.paths[0]);
      backend.process(img_l, records);
    }
    flag_update = true;
    last_img_t = img_t;
    features_sum += kosha_envio::TrackBackend::numFeatures(estimator);

    // Pose of the IMU in EnVIO's world frame (gravity along +z, see
    // sl_iekf::InitializeState). Xi_ holds R_world_imu and p_world_imu;
    // Eigen's quaternion of that rotation matrix is the Hamilton quaternion
    // q_world_imu, written x y z w.
    const M3d R_wi = kosha_envio::TrackBackend::rotation(estimator);
    const V3d p_wi = kosha_envio::TrackBackend::position(estimator);
    if (!R_wi.allFinite() || !p_wi.allFinite() || p_wi.norm() > 1e7) {
      diverged = true;
      diverged_at = row.t_ns;
      std::cerr << "kosha_envio: the state is not finite at image " << k << "; stopping" << std::endl;
      break;
    }
    const Eigen::Quaterniond q_wi(R_wi);
    const double p[3] = {p_wi(0), p_wi(1), p_wi(2)};
    const double q[4] = {q_wi.x(), q_wi.y(), q_wi.z(), q_wi.w()};
    trajectory.write(row.t_ns, p, q);
  }
  trajectory.flush();

  const double wall_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
  const long processed = frames_fed - frames_init;
  const kosha_envio::Counters &c = backend.counters();
  stats.set("frontend", args.native_frontend ? "native" : "disk_lightglue");
  stats.set("frames", frames_fed);
  stats.set("poses", trajectory.count());
  stats.set("track_observations", c.track_records);
  stats.set("initialized", init_filter ? 1 : 0);
  stats.set("init_frames", frames_init);
  stats.set("gyro_bias_reset", gyro_bias_reset ? 1 : 0);
  stats.set("frames_thrown", frames_thrown);
  stats.set("frames_without_tracks", frames_no_tracks);
  stats.set("diverged", diverged ? 1 : 0);
  if (diverged) stats.set("diverged_at_ns", diverged_at);
  stats.set("features_mean", processed > 0 ? static_cast<double>(features_sum) / processed : 0.0);
  if (args.native_frontend) {
    stats.set("native_stereo_features_mean",
              processed > 0 ? static_cast<double>(native_features) / processed : 0.0);
  } else {
    const double nf = c.frames > 0 ? static_cast<double>(c.frames) : 1.0;
    stats.set("cam0_records_mean", c.cam0_records / nf);
    stats.set("cam1_records_mean", c.cam1_records / nf);
    stats.set("stereo_features_mean", c.stereo_features_sum / nf);
    stats.set("stereo_inits", c.stereo_inits);
    stats.set("mono_inits", c.mono_inits);
    stats.set("stereo_bad_depth", c.stereo_bad_depth);
    stats.set("updates", c.updates);
    stats.set("update_failures", c.update_failures);
    stats.set("measurements", c.measurements);
    stats.set("gate_rejected", c.gate_rejected);
    stats.set("gate_overridden_frames", c.gate_overridden);
    stats.set("dropped_track_end", c.dropped_track_end);
    stats.set("dropped_depth", c.dropped_depth);
    stats.set("dropped_patch", c.dropped_patch);
    stats.set("dropped_margin", c.dropped_margin);
  }
  stats.set("seconds", wall_s);
  stats.write(kosha::join_path(args.output, "stats.txt"));

  std::cerr << "kosha_envio: " << frames_fed << " images fed, " << trajectory.count() << " poses, "
            << wall_s << " s" << (diverged ? ", DIVERGED" : "") << std::endl;
  return 0;
}

int main(int argc, char **argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception &e) {
    std::cerr << "kosha_envio: error: " << e.what() << std::endl;
    return 1;
  }
}
