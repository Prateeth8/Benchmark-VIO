// kosha_openvins: OpenVINS (ov_msckf) without ROS, fed from a prepared input
// folder and, by default, from the track files of the DISK + LightGlue +
// MAGSAC++ front end instead of OpenVINS's own KLT tracker.
//
//   kosha_openvins --input DIR --tracks DIR --output DIR --config FILE
//                  [--native-frontend] [--max-frames N]
//
// See README.md in this folder and kosha/docs/adapter_contract.md.
//
// How the tracks enter OpenVINS
// -----------------------------
// The MSCKF update, the SLAM-feature update, the zero-velocity update and the
// initializer (ov_init) read image measurements only from the FeatureDatabase
// of the tracker VioManager::trackFEATS. OpenVINS already has a tracker that
// fills this database from given (id, u, v) lists: ov_core::TrackSIM, used by
// its simulator through VioManager::feed_measurement_simulation(). That
// function refuses to run before the filter is initialized, because the
// simulator initializes from ground truth. KoshaVioManager below derives from
// VioManager (its members are protected, so no patch of the sources is
// needed) and adds feed_measurement_tracks(): the same sequence of steps as
// VioManager::track_image_and_update(), with TrackSIM in the place of the
// image tracker. Initialization (static or dynamic), propagation, updates and
// marginalization are the unmodified upstream code.

#include "kosha_io.hpp"
#include "kosha_pose.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <boost/date_time/posix_time/posix_time.hpp>
#include <opencv2/core/core.hpp>
#include <opencv2/imgcodecs.hpp>

// OpenVINS. UpdaterZeroVelocity.h and InertialInitializer.h only
// forward-declare State, Propagator and FeatureDatabase, so those headers
// come first (the order of ov_msckf/src/core/VioManager.cpp).
#include "core/VioManager.h"
#include "core/VioManagerOptions.h"

#include "cam/CamBase.h"
#include "feat/FeatureDatabase.h"
#include "track/TrackBase.h"
#include "track/TrackSIM.h"
#include "utils/opencv_yaml_parse.h"
#include "utils/print.h"
#include "utils/sensor_data.h"

#include "init/InertialInitializer.h"

#include "state/Propagator.h"
#include "state/State.h"
#include "update/UpdaterZeroVelocity.h"

#ifndef KOSHA_OPENVINS_COMMIT
#define KOSHA_OPENVINS_COMMIT "unknown"
#endif

namespace {

// Per camera: (track id, pixel position) of one image. The type of
// ov_core::TrackSIM::feed_measurement_simulation().
typedef std::vector<std::vector<std::pair<size_t, Eigen::VectorXf>>> TrackLists;

class KoshaVioManager : public ov_msckf::VioManager {
 public:
  explicit KoshaVioManager(ov_msckf::VioManagerOptions &params_) : ov_msckf::VioManager(params_) {}

  // Replaces the image tracker by ov_core::TrackSIM. The initializer and the
  // zero-velocity updater hold a pointer to the tracker's feature database,
  // so they are created again, as VioManager::feed_measurement_simulation()
  // does. Must be called before the first IMU sample is fed (a new
  // initializer starts without IMU data).
  void use_external_tracks() {
    track_external = std::make_shared<ov_core::TrackSIM>(state->_cam_intrinsics_cameras, state->_options.max_aruco_features);
    trackFEATS = track_external;
    trackARUCO = nullptr;
    initializer = std::make_shared<ov_init::InertialInitializer>(params.init_options, trackFEATS->get_feature_database());
    if (params.try_zupt) {
      updaterZUPT = std::make_shared<ov_msckf::UpdaterZeroVelocity>(params.zupt_options, params.imu_noises,
                                                                    trackFEATS->get_feature_database(), propagator, params.gravity_mag,
                                                                    params.zupt_max_velocity, params.zupt_noise_multiplier,
                                                                    params.zupt_max_disparity);
    }
    // Images of the right size without content: do_feature_propagate_update()
    // only reads the size of message.images (retriangulate_active_tracks).
    for (int i = 0; i < state->_options.num_cameras; i++) {
      const int width = state->_cam_intrinsics_cameras.at(i)->w();
      const int height = state->_cam_intrinsics_cameras.at(i)->h();
      blank_images[i] = cv::Mat::zeros(cv::Size(width, height), CV_8UC1);
    }
  }

  // The tracks of one image time. camids lists the cameras, feats holds for
  // each of them (id, [u, v]) in raw pixels; one id is one landmark in all
  // cameras and at all times. TrackSIM adds its id offset (4 * num_aruco + 1)
  // so the ids stay clear of the range OpenVINS reserves for ArUco corners,
  // and stores each record with its raw and its normalized coordinates
  // (camera model of the state) in the feature database.
  //
  // The rest is VioManager::track_image_and_update() after the tracking step.
  void feed_measurement_tracks(double timestamp, const std::vector<int> &camids, const TrackLists &feats) {
    if (track_external == nullptr)
      throw std::runtime_error("feed_measurement_tracks() called without use_external_tracks()");

    rT1 = boost::posix_time::microsec_clock::local_time();
    track_external->feed_measurement_simulation(timestamp, camids, feats);
    rT2 = boost::posix_time::microsec_clock::local_time();

    // Zero-velocity update, if enabled and applicable
    if (is_initialized_vio && updaterZUPT != nullptr && (!params.zupt_only_at_beginning || !has_moved_since_zupt)) {
      if (state->_timestamp != timestamp) {
        did_zupt_update = updaterZUPT->try_update(state, timestamp);
      }
      if (did_zupt_update) {
        propagator->clean_old_imu_measurements(timestamp + state->_calib_dt_CAMtoIMU->value()(0) - 0.10);
        updaterZUPT->clean_old_imu_measurements(timestamp + state->_calib_dt_CAMtoIMU->value()(0) - 0.10);
        propagator->invalidate_cache();
        return;
      }
    }

    ov_core::CameraData message;
    message.timestamp = timestamp;
    for (const int camid : camids) {
      message.sensor_ids.push_back(camid);
      message.images.push_back(blank_images.at(camid));
      message.masks.push_back(blank_images.at(camid));
    }

    // Initialization from the feature database and the IMU (ov_init)
    if (!is_initialized_vio) {
      is_initialized_vio = try_to_initialize(message);
      if (!is_initialized_vio) return;
    }

    // Propagation, clone, MSCKF and SLAM updates, marginalization
    do_feature_propagate_update(message);
  }

  // True from the image after the one at which the initializer succeeded
  // (VioManager::initialized() additionally waits for the first update).
  bool filter_initialized() const { return is_initialized_vio; }

 private:
  std::shared_ptr<ov_core::TrackSIM> track_external;
  std::map<int, cv::Mat> blank_images;
};

// Chooses which camera-0 tracks are fed while the filter is not initialized.
// OpenVINS's own tracker follows only init_max_features features until then,
// because the dynamic initializer builds a dense linear system over all
// features of the initialization window. The same limit is applied here:
// at most `cap` camera-0 tracks per image; a track that was chosen stays
// chosen while it lives, free places are filled with tracks spread evenly
// over the order of the track file.
class InitSelection {
 public:
  explicit InitSelection(long cap) : cap_(cap) {}

  void update(const std::vector<kosha::TrackRecord> &records) {
    if (cap_ <= 0) return;
    std::unordered_set<int32_t> kept;
    std::vector<int32_t> candidates;
    for (const kosha::TrackRecord &r : records) {
      if (r.cam != 0 || r.id < 0) continue;
      if (selected_.count(r.id))
        kept.insert(r.id);
      else
        candidates.push_back(r.id);
    }
    const size_t cap = static_cast<size_t>(cap_);
    const size_t want = cap > kept.size() ? cap - kept.size() : 0;
    if (want >= candidates.size()) {
      kept.insert(candidates.begin(), candidates.end());
    } else {
      for (size_t j = 0; j < want; ++j) kept.insert(candidates[(j * candidates.size()) / want]);
    }
    selected_.swap(kept);
  }

  bool accepts(int32_t id) const { return cap_ <= 0 || selected_.count(id) > 0; }

 private:
  long cap_;
  std::unordered_set<int32_t> selected_;
};

int run(int argc, char **argv) {
  const kosha::Args args = kosha::parse_args(argc, argv);
  const std::string config_path = args.get("config", kosha::join_path(args.output, "estimator_config.yaml"));
  const long max_frames = args.get_int("max-frames", -1);

  const std::vector<kosha::ImageRow> images = kosha::read_images(args.input);
  const std::vector<kosha::ImuRow> imu = kosha::read_imu(args.input);
  if (imu.empty()) throw std::runtime_error("imu.csv of " + args.input + " holds no samples");

  // ---- configuration (written by kosha_frontend/systems/openvins.py) ------
  auto parser = std::make_shared<ov_core::YamlParser>(config_path);
  std::string verbosity = "INFO";
  parser->parse_config("verbosity", verbosity);
  ov_core::Printer::setPrintLevel(verbosity);

  ov_msckf::VioManagerOptions params;
  params.print_and_load(parser);
  if (!parser->successful()) throw std::runtime_error("OpenVINS could not read all parameters from " + config_path);
  // Offline run: the initializer runs in the calling thread, so that the
  // result does not depend on thread timing. No ArUco tags (the build has no
  // ArUco tracker).
  params.use_multi_threading_subs = false;
  params.use_aruco = false;

  const int num_cams = params.state_options.num_cameras;
  if (num_cams < 1) throw std::runtime_error("max_cameras must be at least 1");
  if (params.downsample_cameras && !args.native_frontend)
    throw std::runtime_error("downsample_cameras halves the intrinsics; the track files are in full-resolution pixels");

  KoshaVioManager sys(params);
  if (!args.native_frontend) sys.use_external_tracks();
  std::shared_ptr<ov_msckf::State> state = sys.get_state();

  // Number of camera-0 tracks fed per image until the filter is initialized.
  InitSelection init_selection(args.get_int("init-max-tracks", params.init_options.init_max_features));

  // ---- time base ----------------------------------------------------------
  // OpenVINS uses seconds in double precision. The times are counted from
  // 100 s before the first sample: differences keep nanosecond resolution
  // and no time of the initialization window is negative (ov_init rejects
  // negative window times).
  const int64_t t0_ns = std::min(images.front().t_ns, imu.front().t_ns);
  auto seconds = [t0_ns](int64_t t_ns) { return static_cast<double>(t_ns - t0_ns) * 1e-9 + 100.0; };

  kosha::TrajectoryWriter trajectory(kosha::join_path(args.output, "estimate.txt"));
  kosha::Stats stats;
  stats.set("frontend", args.native_frontend ? "native" : "disk_lightglue");
  stats.set("openvins_commit", KOSHA_OPENVINS_COMMIT);

  long frames = 0, track_observations = 0, frames_without_tracks = 0, frames_without_imu = 0;
  long records_ignored = 0, first_pose_frame = -1;
  int64_t first_pose_t_ns = 0;
  size_t imu_next = 0;
  double imu_last_time = -1.0;
  const auto wall_start = std::chrono::steady_clock::now();

  std::vector<kosha::TrackRecord> records;
  std::vector<int> camids;
  for (int i = 0; i < num_cams; ++i) camids.push_back(i);

  for (size_t k = 0; k < images.size(); ++k) {
    if (max_frames >= 0 && frames >= max_frames) break;
    const kosha::ImageRow &row = images[k];
    const double t_cam = seconds(row.t_ns);

    if (!args.native_frontend) {
      if (!kosha::read_tracks(args.tracks, row.t_ns, records)) {
        ++frames_without_tracks;  // the front end did not process this image
        continue;
      }
    } else if (static_cast<int>(row.paths.size()) < num_cams) {
      throw std::runtime_error("images.csv lists fewer images than max_cameras at timestamp " + std::to_string(row.t_ns));
    }

    // IMU samples up to the image time in the IMU clock, t_imu = t_cam + dt
    // (the convention of OpenVINS and of calib.txt), and one sample beyond
    // it: the propagator interpolates between the two samples around the
    // image time. The ROS node of OpenVINS waits for the same condition.
    const double t_needed = t_cam + state->_calib_dt_CAMtoIMU->value()(0);
    while (imu_next < imu.size() && imu_last_time <= t_needed) {
      const kosha::ImuRow &s = imu[imu_next++];
      ov_core::ImuData sample;
      sample.timestamp = seconds(s.t_ns);
      sample.wm << s.gyro[0], s.gyro[1], s.gyro[2];
      sample.am << s.accel[0], s.accel[1], s.accel[2];
      sys.feed_measurement_imu(sample);
      imu_last_time = sample.timestamp;
    }
    if (imu_last_time <= t_needed) {
      // The IMU file ends before this image: the state cannot be propagated
      // to it, and to none of the later images either.
      frames_without_imu = static_cast<long>(images.size() - k);
      break;
    }

    if (!args.native_frontend) {
      const bool limit = !sys.filter_initialized();
      if (limit) init_selection.update(records);
      TrackLists feats(static_cast<size_t>(num_cams));
      for (const kosha::TrackRecord &r : records) {
        if (r.id < 0 || r.cam < 0 || r.cam >= num_cams) {
          ++records_ignored;
          continue;
        }
        if (limit && !init_selection.accepts(r.id)) continue;
        Eigen::VectorXf uv(2);
        uv << r.x, r.y;
        feats[static_cast<size_t>(r.cam)].emplace_back(static_cast<size_t>(r.id), uv);
        ++track_observations;
      }
      sys.feed_measurement_tracks(t_cam, camids, feats);
    } else {
      ov_core::CameraData message;
      message.timestamp = t_cam;
      for (int i = 0; i < num_cams; ++i) {
        cv::Mat image = cv::imread(row.paths[static_cast<size_t>(i)], cv::IMREAD_GRAYSCALE);
        if (image.empty()) throw std::runtime_error("cannot read image " + row.paths[static_cast<size_t>(i)]);
        message.sensor_ids.push_back(i);
        message.images.push_back(image);
        // OpenVINS masks out pixels whose mask value is 255: nothing is masked.
        message.masks.push_back(cv::Mat::zeros(image.rows, image.cols, CV_8UC1));
      }
      sys.feed_measurement_camera(message);
    }
    ++frames;

    // One pose per image once the filter is initialized and its state is at
    // this image time (propagation and update, or a zero-velocity update).
    // The state time is in the camera clock, so it equals t_cam exactly.
    if (sys.filter_initialized() && state->_timestamp == t_cam) {
      const Eigen::Matrix3d R_GtoI = state->_imu->Rot();
      const Eigen::Vector3d p_IinG = state->_imu->pos();
      double R_rowmajor[9];
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) R_rowmajor[3 * r + c] = R_GtoI(r, c);
      double q_xyzw[4];
      kosha_openvins::world_from_imu_xyzw(R_rowmajor, q_xyzw);
      const double p[3] = {p_IinG(0), p_IinG(1), p_IinG(2)};
      if (trajectory.write(row.t_ns, p, q_xyzw) && first_pose_frame < 0) {
        first_pose_frame = frames - 1;
        first_pose_t_ns = row.t_ns;
      }
    }

    if (frames % 500 == 0) {
      trajectory.flush();
      std::cerr << "kosha_openvins: " << frames << " frames, " << trajectory.count() << " poses" << std::endl;
    }
  }
  trajectory.flush();

  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
  stats.set("frames", frames);
  stats.set("poses", trajectory.count());
  stats.set("track_observations", track_observations);
  stats.set("frames_without_tracks", frames_without_tracks);
  stats.set("frames_without_imu", frames_without_imu);
  stats.set("track_records_ignored", records_ignored);
  stats.set("poses_dropped_nonfinite", trajectory.dropped());
  stats.set("first_pose_frame", first_pose_frame);
  stats.set("first_pose_delay_s", first_pose_frame < 0 ? -1.0 : static_cast<double>(first_pose_t_ns - images.front().t_ns) * 1e-9);
  stats.set("cam_time_offset_s", state->_calib_dt_CAMtoIMU->value()(0));
  stats.set("wall_time_s", wall);
  stats.write(kosha::join_path(args.output, "stats.txt"));

  std::cerr << "kosha_openvins: done, " << frames << " frames, " << trajectory.count() << " poses, " << wall << " s" << std::endl;
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception &e) {
    std::cerr << "kosha_openvins: error: " << e.what() << std::endl;
    return 1;
  }
}
