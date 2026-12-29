/*
 * ROS-free serial runner of the OpenVINS MSCKF with the Kosha front end.
 *
 * ros1_serial_msckf.cpp of this package does the same from a ROS bag and
 * also builds the maplab map; this program needs neither ROS nor maplab, so
 * that the estimator can be benchmarked on machines without them:
 *
 *   kosha_serial_msckf <estimator_config.yaml> <tracks.bin> <imu.csv> <output-folder>
 *
 *   tracks.bin  feature tracks of the sequence (see src/kosha/ExternalTracks.h)
 *   imu.csv     timestamp [ns], gyro xyz [rad/s], accel xyz [m/s^2]  (ASL layout)
 *
 * Output:
 *   estimate.txt  timestamp[ns] tx ty tz qx qy qz qw   world from IMU, one row per frame
 *   states.csv    the same with velocity, biases, camera-IMU time offset and the update type
 *   backend_summary.txt  key = value lines (frames, poses, initialization, calibration)
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <Eigen/Eigen>
#include <Eigen/Geometry>

#include "core/VioManager.h"
#include "core/VioManagerOptions.h"
#include "state/State.h"
#include "utils/opencv_yaml_parse.h"
#include "utils/print.h"
#include "utils/sensor_data.h"

#include "kosha/ExternalTracks.h"

using namespace ov_msckf;
using namespace ov_maplab_kosha;

namespace {

struct ImuSample {
  int64_t t_ns;
  Eigen::Vector3d gyro;
  Eigen::Vector3d accel;
};

// timestamp [ns], w_x, w_y, w_z [rad/s], a_x, a_y, a_z [m/s^2]; header lines are skipped
std::vector<ImuSample> read_imu_csv(const std::string &path) {
  std::ifstream in(path);
  if (!in.is_open())
    throw std::runtime_error("cannot open IMU file " + path);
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

} // namespace

int main(int argc, char **argv) {

  if (argc < 5) {
    std::printf("usage: %s <estimator_config.yaml> <tracks.bin> <imu.csv> <output-folder>\n", argv[0]);
    return EXIT_FAILURE;
  }
  const std::string config_path = argv[1];
  const std::string tracks_path = argv[2];
  const std::string imu_path = argv[3];
  const std::string out_dir = argv[4];

  // Load the config
  auto parser = std::make_shared<ov_core::YamlParser>(config_path);
  std::string verbosity = "INFO";
  parser->parse_config("verbosity", verbosity);
  ov_core::Printer::setPrintLevel(verbosity);

  // Data
  std::shared_ptr<TrackFile> tracks;
  std::vector<ImuSample> imu;
  try {
    tracks = std::make_shared<TrackFile>(tracks_path);
    imu = read_imu_csv(imu_path);
  } catch (const std::exception &e) {
    std::printf("ERROR: %s\n", e.what());
    return EXIT_FAILURE;
  }
  const std::vector<TrackFile::Frame> &frames = tracks->frames();
  // Times are passed to the estimator relative to the first frame minus 10 s:
  // doubles then keep full precision, and all times stay positive.
  const int64_t t_base_ns = frames.front().t_ns - 10000000000LL;
  auto to_sec = [&](int64_t t_ns) { return (double)(t_ns - t_base_ns) * 1e-9; };
  std::printf("[kosha]: %zu frames, %zu cameras, %zu observations, %zu IMU samples\n", frames.size(), tracks->num_cams(),
              tracks->num_observations(), imu.size());

  // Create our VIO system (single threaded, repeatable)
  VioManagerOptions params;
  params.print_and_load(parser);
  params.use_multi_threading_pubs = false;
  params.use_multi_threading_subs = false;
  if (!parser->successful()) {
    std::printf("ERROR: unable to parse all parameters of %s\n", config_path.c_str());
    return EXIT_FAILURE;
  }
  const int num_cams = params.state_options.num_cameras;
  auto sys = std::make_shared<VioManagerExternal>(params, tracks, t_base_ns);

  // Empty images of the right size: the tracker does not read them, the
  // estimator only asks for their size.
  ov_core::CameraData blank;
  for (int c = 0; c < num_cams; c++) {
    int w = params.camera_intrinsics.at(c)->w();
    int h = params.camera_intrinsics.at(c)->h();
    blank.sensor_ids.push_back(c);
    blank.images.push_back(cv::Mat::zeros(cv::Size(w, h), CV_8UC1));
    blank.masks.push_back(cv::Mat::zeros(cv::Size(w, h), CV_8UC1));
  }

  std::FILE *f_est = std::fopen((out_dir + "/estimate.txt").c_str(), "w");
  std::FILE *f_states = std::fopen((out_dir + "/states.csv").c_str(), "w");
  if (f_est == nullptr || f_states == nullptr) {
    std::printf("ERROR: cannot write into %s\n", out_dir.c_str());
    return EXIT_FAILURE;
  }
  std::fprintf(f_est, "# timestamp[ns] tx ty tz qx qy qz qw (world from IMU)\n");
  std::fprintf(f_states, "timestamp_ns,px,py,pz,qx,qy,qz,qw,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz,cam_imu_dt_s,zupt\n");

  // The estimator needs IMU up to the image time plus the camera-IMU time
  // offset (which it may be estimating); feed a little beyond each image.
  const int64_t imu_lead_ns = 30000000; // 30 ms
  size_t next_imu = 0;
  size_t num_poses = 0, num_zupt = 0, num_no_imu = 0;
  long init_frame = -1;
  double distance = 0.0;
  Eigen::Vector3d last_pos = Eigen::Vector3d::Zero();
  bool have_last_pos = false, diverged = false;
  const auto wall0 = std::chrono::steady_clock::now();

  for (size_t k = 0; k < frames.size(); k++) {
    const int64_t t_ns = frames[k].t_ns;

    while (next_imu < imu.size() && imu[next_imu].t_ns <= t_ns + imu_lead_ns) {
      ov_core::ImuData m;
      m.timestamp = to_sec(imu[next_imu].t_ns);
      m.wm = imu[next_imu].gyro;
      m.am = imu[next_imu].accel;
      sys->feed_measurement_imu(m);
      next_imu++;
    }
    // Images after the last IMU sample cannot be propagated to
    if (imu.back().t_ns < t_ns || imu.front().t_ns > t_ns) {
      num_no_imu++;
      continue;
    }

    ov_core::CameraData message = blank;
    message.timestamp = to_sec(t_ns);
    sys->feed_measurement_camera(message);

    auto state = sys->get_state();
    if (!sys->initialized() || state->_timestamp != message.timestamp)
      continue;
    if (init_frame < 0) {
      init_frame = (long)k;
      std::printf("[kosha]: initialized at frame %zu (%.2f s after the first frame)\n", k, 1e-9 * (double)(t_ns - frames.front().t_ns));
    }

    const Eigen::Matrix3d R_ItoG = state->_imu->Rot().transpose();
    const Eigen::Vector3d p = state->_imu->pos();
    const Eigen::Vector3d v = state->_imu->vel();
    const Eigen::Vector3d bg = state->_imu->bias_g();
    const Eigen::Vector3d ba = state->_imu->bias_a();
    Eigen::Quaterniond q(R_ItoG);
    q.normalize();
    if (!p.allFinite() || !q.coeffs().allFinite() || p.norm() > 1e6) {
      std::printf("[kosha]: the estimate diverged at frame %zu; stopping\n", k);
      diverged = true;
      break;
    }
    const bool zupt = sys->last_update_was_zupt();
    num_zupt += zupt ? 1 : 0;
    std::fprintf(f_est, "%" PRId64 " %.9f %.9f %.9f %.9f %.9f %.9f %.9f\n", t_ns, p.x(), p.y(), p.z(), q.x(), q.y(), q.z(), q.w());
    std::fprintf(f_states, "%" PRId64 ",%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.6f,%.6f,%.6f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.6f,%d\n", t_ns,
                 p.x(), p.y(), p.z(), q.x(), q.y(), q.z(), q.w(), v.x(), v.y(), v.z(), bg.x(), bg.y(), bg.z(), ba.x(), ba.y(), ba.z(),
                 state->_calib_dt_CAMtoIMU->value()(0), zupt ? 1 : 0);
    if (have_last_pos)
      distance += (p - last_pos).norm();
    last_pos = p;
    have_last_pos = true;
    num_poses++;

    if ((k + 1) % 500 == 0) {
      double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
      std::printf("[kosha]: frame %zu / %zu, %zu poses, path %.1f m, %.1f frames/s\n", k + 1, frames.size(), num_poses, distance,
                  (double)(k + 1) / std::max(wall, 1e-9));
      std::fflush(stdout);
    }
  }
  std::fclose(f_est);
  std::fclose(f_states);
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();

  // Summary, also as a file the Python runner reads
  auto state = sys->get_state();
  std::ostringstream ss;
  ss << "frames = " << frames.size() << "\n";
  ss << "poses = " << num_poses << "\n";
  ss << "init_frame = " << init_frame << "\n";
  ss << "frames_without_imu = " << num_no_imu << "\n";
  ss << "frames_without_tracks = " << sys->tracker()->frames_without_tracks() << "\n";
  ss << "zero_velocity_updates = " << num_zupt << "\n";
  ss << "diverged = " << (diverged ? 1 : 0) << "\n";
  ss << "path_length_m = " << distance << "\n";
  ss << "backend_seconds = " << wall << "\n";
  ss << "cam_imu_dt_s = " << state->_calib_dt_CAMtoIMU->value()(0) << "\n";
  for (int c = 0; c < num_cams; c++) {
    ss << "cam" << c << "_intrinsics = " << state->_cam_intrinsics.at(c)->value().transpose() << "\n";
    ss << "cam" << c << "_q_ItoC_p_IinC = " << state->_calib_IMUtoCAM.at(c)->value().transpose() << "\n";
  }
  std::ofstream f_sum(out_dir + "/backend_summary.txt");
  f_sum << ss.str();
  f_sum.close();
  std::printf("[kosha]: done: %zu poses for %zu frames in %.1f s (%.1f frames/s), path %.1f m\n", num_poses, frames.size(), wall,
              (double)frames.size() / std::max(wall, 1e-9), distance);
  if (init_frame < 0)
    std::printf("[kosha]: the estimator never initialized (see the [init] messages above)\n");

  // 0: poses were written; 2: no pose at all; 3: diverged
  if (num_poses == 0)
    return 2;
  return diverged ? 3 : EXIT_SUCCESS;
}
