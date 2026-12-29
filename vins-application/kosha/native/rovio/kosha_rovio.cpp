// kosha_rovio: ROVIO (https://github.com/ethz-asl/rovio) without ROS, fed from
// a prepared input folder and, by default, from the track files of the
// DISK + LightGlue + MAGSAC++ front end.
//
//   kosha_rovio --input DIR --tracks DIR --output DIR [--native-frontend]
//               [--config FILE] [--cameras N] [--min-track-age N]
//               [--init-window SECONDS] [--max-frames N] [--log-every N]
//
// --config defaults to OUTPUT/rovio.info, with --native-frontend to
// OUTPUT/rovio_native.info (both written by kosha_frontend/systems/rovio.py).
//
// This file takes the place of rovio/RovioNode.hpp and src/rovio_node.cpp: it
// queues the IMU samples as prediction measurements and the images as update
// measurements exactly as RovioNode::imuCallback / imgCallback do, calls
// FilterBase::updateSafe, and writes the IMU pose that RovioNode publishes as
// odometry. See README.md in this folder for what the patch in patches/
// changes inside the filter.
//
// The filter dimensions are compile-time constants (ROVIO_NMAXFEATURE,
// ROVIO_NCAM, ROVIO_NLEVELS, ROVIO_PATCHSIZE), set by CMakeLists.txt.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <Eigen/Dense>
#include <boost/property_tree/info_parser.hpp>
#include <boost/property_tree/ptree.hpp>
#include <opencv2/core/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "rovio/RovioFilter.hpp"

#include "kosha_io.hpp"

#ifdef ROVIO_NMAXFEATURE
static constexpr int nMax_ = ROVIO_NMAXFEATURE;
#else
static constexpr int nMax_ = 25;  // feature slots of the filter state
#endif

#ifdef ROVIO_NLEVELS
static constexpr int nLevels_ = ROVIO_NLEVELS;
#else
static constexpr int nLevels_ = 4;  // image pyramid levels
#endif

#ifdef ROVIO_PATCHSIZE
static constexpr int patchSize_ = ROVIO_PATCHSIZE;
#else
static constexpr int patchSize_ = 6;  // patch edge length in pixels
#endif

#ifdef ROVIO_NCAM
static constexpr int nCam_ = ROVIO_NCAM;
#else
static constexpr int nCam_ = 1;  // cameras used by the filter
#endif

#ifdef ROVIO_NPOSE
static constexpr int nPose_ = ROVIO_NPOSE;
#else
static constexpr int nPose_ = 0;  // additional pose states (external pose sensor); not used
#endif

typedef rovio::RovioFilter<rovio::FilterState<nMax_, nLevels_, patchSize_, nCam_, nPose_>> mtFilter;
typedef mtFilter::mtFilterState mtFilterState;
typedef mtFilterState::mtState mtState;
typedef mtFilter::mtPrediction::mtMeas mtPredictionMeas;
typedef std::tuple_element<0, mtFilter::mtUpdates>::type mtImgUpdate;
typedef mtImgUpdate::mtMeas mtImgMeas;

namespace {

typedef boost::property_tree::ptree ptree;

// Paths of all leaves of a property tree ("ImgUpdate.UpdateNoise.pix").
void collect_leaves(const ptree &pt, const std::string &prefix, std::vector<std::string> &out) {
  for (ptree::const_iterator it = pt.begin(); it != pt.end(); ++it) {
    const std::string path = prefix.empty() ? it->first : prefix + "." + it->first;
    if (it->second.empty())
      out.push_back(path);
    else
      collect_leaves(it->second, path, out);
  }
}

// Reads the filter configuration.
//
// PropertyHandler::readFromInfo of lightweight_filtering catches every parser
// error, prints one line and leaves the filter half configured. Here the same
// steps are done without that catch: an entry of the filter that the file
// lacks is taken from the filter's default and reported, and a value that
// cannot be converted ends the program with the parser's message. Returns the
// number of entries taken from the defaults; the configuration that was
// applied is written to effective_path.
int load_info(mtFilter &filter, const std::string &path, const std::string &effective_path) {
  ptree defaults;
  filter.buildPropertyTree(defaults);
  ptree pt;
  boost::property_tree::read_info(path, pt);
  std::vector<std::string> leaves;
  collect_leaves(defaults, "", leaves);
  int missing = 0;
  for (size_t i = 0; i < leaves.size(); ++i) {
    if (!pt.get_child_optional(leaves[i])) {
      pt.put_child(leaves[i], defaults.get_child(leaves[i]));
      std::cout << "kosha_rovio: WARNING: " << path << " has no entry '" << leaves[i] << "', using the default '"
                << defaults.get_child(leaves[i]).data() << "'" << std::endl;
      ++missing;
    }
  }
  boost::property_tree::write_info(effective_path, pt);
  // The three steps of PropertyHandler::readFromInfo.
  filter.readPropertyTree(pt);
  filter.refreshProperties();
  for (std::unordered_map<std::string, LWF::PropertyHandler *>::iterator it = filter.subHandlers_.begin();
       it != filter.subHandlers_.end(); ++it) {
    it->second->refreshProperties();
  }
  return missing;
}

bool state_is_finite(const mtState &state) {
  if (!state.WrWM().allFinite() || !state.MvM().allFinite() || !state.acb().allFinite() || !state.gyb().allFinite())
    return false;
  const V3D x = state.qWM().rotate(V3D(1.0, 0.0, 0.0));
  return x.allFinite();
}

int run(int argc, char **argv) {
  const kosha::Args args = kosha::parse_args(argc, argv);
  const bool use_tracks = !args.native_frontend;
  // systems/rovio.py writes one configuration per mode into the run folder.
  const std::string info_path =
      args.get("config", kosha::join_path(args.output, use_tracks ? "rovio.info" : "rovio_native.info"));
  const long min_track_age = args.get_int("min-track-age", 1);
  const double init_window = args.get_double("init-window", 0.2);
  const long max_frames = args.get_int("max-frames", 0);
  const long log_every = std::max(1L, args.get_int("log-every", 200));
  const long want_cameras = args.get_int("cameras", nCam_);

  std::cout << "kosha_rovio: built with " << nMax_ << " feature slots, " << nCam_ << " camera(s), " << nLevels_
            << " pyramid levels, patch size " << patchSize_ << std::endl;
  if (want_cameras != nCam_) {
    throw std::runtime_error("the configuration asks for " + std::to_string(want_cameras) +
                             " camera(s) but this binary was built with ROVIO_NCAM=" + std::to_string(nCam_) +
                             " (rebuild with ROVIO_NCAM=" + std::to_string(want_cameras) + " FORCE=1 build.sh)");
  }

  const std::vector<kosha::ImageRow> images = kosha::read_images(args.input);
  const std::vector<kosha::ImuRow> imu = kosha::read_imu(args.input);
  const kosha::Calib calib = kosha::read_calib(args.input);
  if (imu.empty()) throw std::runtime_error("imu.csv of " + args.input + " holds no samples");
  if (static_cast<int>(calib.cams.size()) < nCam_)
    throw std::runtime_error("calib.txt describes fewer cameras than this binary uses");

  // ---- the filter ---------------------------------------------------------
  std::shared_ptr<mtFilter> mpFilter(new mtFilter);
  const int info_missing = load_info(*mpFilter, info_path, kosha::join_path(args.output, "rovio_effective.info"));
  mtImgUpdate &imgUpdate = std::get<0>(mpFilter->mUpdates_);
  for (int i = 0; i < nCam_; ++i) {
    if (mpFilter->cameraCalibrationFile_[i].empty())
      throw std::runtime_error(info_path + ": Camera" + std::to_string(i) + ".CalibrationFile is empty");
  }
  if (use_tracks) {
    // The pixel of a track record enters the filter through ROVIO's
    // reprojection innovation, which ImgUpdate selects with useDirectMethod
    // false (the filter then runs as EKF, see RovioFilter::refreshProperties).
    if (imgUpdate.useDirectMethod_)
      throw std::runtime_error(info_path + ": ImgUpdate.useDirectMethod must be false when track files are used");
    imgUpdate.useExtTracks_ = true;
    imgUpdate.extMinTrackAge_ = static_cast<int>(min_track_age);
  }
  // RovioNode waits up to 0.1 s (MeasurementTimeline::maxWaitTime_) for
  // delayed measurements of every update type before it advances the safe
  // state. Here everything arrives in time order, so the wait is removed and
  // each image is processed as soon as the IMU samples up to it are queued.
  std::get<0>(mpFilter->updateTimelineTuple_).maxWaitTime_ = 0.0;
  std::get<1>(mpFilter->updateTimelineTuple_).maxWaitTime_ = 0.0;
  std::get<2>(mpFilter->updateTimelineTuple_).maxWaitTime_ = 0.0;

  // ---- time ---------------------------------------------------------------
  // The filter keys its measurement queues by seconds in a double. Times are
  // taken relative to the first sample so that nanosecond stamps stay exact.
  const int64_t t0_ns = std::min(imu.front().t_ns, images.front().t_ns);
  const double cam_offset = calib.cam_time_offset_s;  // t_imu = t_cam + offset
  auto imu_time = [&](size_t i) { return static_cast<double>(imu[i].t_ns - t0_ns) * 1e-9; };
  auto image_time = [&](size_t k) { return static_cast<double>(images[k].t_ns - t0_ns) * 1e-9 + cam_offset; };

  // ---- initialization -----------------------------------------------------
  // RovioNode initializes the attitude from the first accelerometer sample
  // (RovioFilter::resetWithAccelerometer) and ignores images until then. Here
  // the filter starts at the last IMU sample before the first image, and the
  // accelerometer is averaged over the init window that ends there
  // (--init-window 0 uses the single sample, as upstream does).
  size_t first_image = 0;
  while (first_image < images.size() && image_time(first_image) <= imu_time(0)) ++first_image;
  if (first_image == images.size()) throw std::runtime_error("no image lies after the first IMU sample");
  size_t init_index = 0;
  while (init_index + 1 < imu.size() && imu_time(init_index + 1) < image_time(first_image)) ++init_index;
  const double t_init = imu_time(init_index);
  V3D acc_mean = V3D::Zero();
  int acc_count = 0;
  for (size_t i = init_index + 1; i-- > 0;) {
    if (acc_count > 0 && imu_time(i) <= t_init - init_window) break;
    acc_mean += V3D(imu[i].accel[0], imu[i].accel[1], imu[i].accel[2]);
    ++acc_count;
  }
  acc_mean /= static_cast<double>(acc_count);
  mpFilter->resetWithAccelerometer(acc_mean, t_init);
  std::cout << std::setprecision(12) << "kosha_rovio: filter initialized at t = " << t_init << " s after the first sample, "
            << "mean specific force of " << acc_count << " sample(s): " << acc_mean.transpose() << std::endl;

  // ---- main loop ----------------------------------------------------------
  kosha::TrajectoryWriter trajectory(kosha::join_path(args.output, "estimate.txt"));
  kosha::Stats stats;
  mtPredictionMeas predictionMeas;
  mtImgMeas imgMeas;
  std::vector<kosha::TrackRecord> records;
  std::unordered_map<int, int> track_age, track_age_next;  // of the tracks of the previous image
  size_t next_imu = init_index + 1;
  long frames = 0, frames_no_tracks = 0, frames_not_processed = 0, track_observations = 0;
  long valid_feature_sum = 0;
  bool diverged = false;
  const std::chrono::steady_clock::time_point wall_start = std::chrono::steady_clock::now();

  for (size_t k = first_image; k < images.size(); ++k) {
    if (max_frames > 0 && frames >= max_frames) break;
    const kosha::ImageRow &row = images[k];
    if (static_cast<int>(row.paths.size()) < nCam_)
      throw std::runtime_error("images.csv: the row of " + std::to_string(row.t_ns) + " has fewer than " +
                               std::to_string(nCam_) + " image path(s)");
    const double t_img = image_time(k);

    // Tracks of this image. An image without a track file was not processed
    // by the front end and is not given to the filter.
    if (use_tracks && !kosha::read_tracks(args.tracks, row.t_ns, records)) {
      ++frames_no_tracks;
      continue;
    }

    // IMU samples up to the first one at or after the image (imuCallback).
    while (next_imu < imu.size() && imu_time(next_imu - 1) < t_img) {
      const kosha::ImuRow &s = imu[next_imu];
      predictionMeas.template get<mtPredictionMeas::_acc>() = Eigen::Vector3d(s.accel[0], s.accel[1], s.accel[2]);
      predictionMeas.template get<mtPredictionMeas::_gyr>() = Eigen::Vector3d(s.gyro[0], s.gyro[1], s.gyro[2]);
      mpFilter->addPredictionMeas(predictionMeas, imu_time(next_imu));
      ++next_imu;
    }
    if (imu_time(next_imu - 1) < t_img) {
      std::cout << "kosha_rovio: the IMU samples end before the image of " << row.t_ns << ", stopping" << std::endl;
      break;
    }

    // The image measurement (imgCallback): one pyramid per camera, plus the
    // track records of the image.
    imgMeas.template get<mtImgMeas::_aux>().reset(t_img);
    for (int cam = 0; cam < nCam_; ++cam) {
      const cv::Mat img = cv::imread(row.paths[cam], cv::IMREAD_GRAYSCALE);
      if (img.empty()) throw std::runtime_error("cannot read image " + row.paths[cam]);
      imgMeas.template get<mtImgMeas::_aux>().pyr_[cam].computeFromImage(img, true);
      imgMeas.template get<mtImgMeas::_aux>().isValidPyr_[cam] = true;
    }
    if (use_tracks) {
      track_age_next.clear();
      for (size_t r = 0; r < records.size(); ++r) {
        const kosha::TrackRecord &rec = records[r];
        if (rec.cam < 0 || rec.cam >= nCam_) continue;
        int age = 0;
        if (rec.cam == 0) {
          const std::unordered_map<int, int>::const_iterator it = track_age.find(rec.id);
          if (it != track_age.end()) age = it->second + 1;
          track_age_next[rec.id] = age;
        } else {
          // a camera-1 record follows the camera-0 record of the same track
          const std::unordered_map<int, int>::const_iterator it = track_age_next.find(rec.id);
          if (it != track_age_next.end()) age = it->second;
        }
        rovio::ExtTrack track;
        track.id_ = rec.id;
        track.x_ = rec.x;
        track.y_ = rec.y;
        track.age_ = age;
        imgMeas.template get<mtImgMeas::_aux>().extTracks_[rec.cam].push_back(track);
        ++track_observations;
      }
      track_age.swap(track_age_next);
    }
    mpFilter->template addUpdateMeas<0>(imgMeas, t_img);
    ++frames;

    // updateAndPublish: advance the safe state up to the newest image.
    mpFilter->updateSafe(&t_img);

    if (mpFilter->safe_.t_ != t_img) {
      ++frames_not_processed;
      std::cout << "kosha_rovio: WARNING: the filter did not reach the image of " << row.t_ns << " (safe time "
                << mpFilter->safe_.t_ << ", image time " << t_img << ")" << std::endl;
      continue;
    }
    const mtFilterState &filterState = mpFilter->safe_;
    const mtState &state = filterState.state_;
    if (!state_is_finite(state)) {
      std::cout << "kosha_rovio: the filter state is not finite at the image of " << row.t_ns << ", stopping"
                << std::endl;
      diverged = true;
      break;
    }
    // World_from_imu. State: WrWM is the IMU position in the world frame and
    // qWM maps IMU coordinates to world coordinates (FilterStates.hpp; see
    // WrWC = WrWM + qWM.rotate(MrMC)). RovioNode publishes exactly this pose
    // (imuOutput_.WrWB() and the inverse of qBW = qWM^-1). The rotation is
    // read through rotate() so that no quaternion convention is involved.
    Eigen::Matrix3d R_world_imu;
    R_world_imu.col(0) = state.qWM().rotate(V3D(1.0, 0.0, 0.0));
    R_world_imu.col(1) = state.qWM().rotate(V3D(0.0, 1.0, 0.0));
    R_world_imu.col(2) = state.qWM().rotate(V3D(0.0, 0.0, 1.0));
    const Eigen::Quaterniond q(R_world_imu);
    const double p[3] = {state.WrWM()(0), state.WrWM()(1), state.WrWM()(2)};
    const double q_xyzw[4] = {q.x(), q.y(), q.z(), q.w()};
    trajectory.write(row.t_ns, p, q_xyzw);

    const int valid = filterState.fsm_.getValidCount();
    valid_feature_sum += valid;
    if (frames % log_every == 0) {
      trajectory.flush();
      std::cout << "kosha_rovio: frame " << frames << ", t = " << t_img << " s, " << valid << "/" << nMax_
                << " features, position " << state.WrWM().transpose() << std::endl;
    }
  }
  trajectory.flush();
  const double wall_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();

  stats.set("frontend", use_tracks ? "disk_lightglue" : "native");
  stats.set("frames", frames);
  stats.set("poses", trajectory.count());
  stats.set("track_observations", track_observations);
  stats.set("feature_slots", nMax_);
  stats.set("cameras", nCam_);
  stats.set("frames_without_track_file", frames_no_tracks);
  stats.set("frames_not_processed", frames_not_processed);
  stats.set("poses_dropped", trajectory.dropped());
  stats.set("mean_valid_features", trajectory.count() > 0 ? static_cast<double>(valid_feature_sum) / trajectory.count() : 0.0);
  stats.set("features_bound_to_tracks", imgUpdate.extNumBound_);
  stats.set("features_released_track_ended", imgUpdate.extNumReleased_);
  stats.set("track_measurements_used", imgUpdate.extNumMeas_);
  stats.set("track_measurements_gated", imgUpdate.extNumOutlier_);
  stats.set("info_entries_defaulted", info_missing);
  stats.set("diverged", diverged ? 1 : 0);
  stats.set("seconds", wall_s);
  stats.write(kosha::join_path(args.output, "stats.txt"));
  std::cout << "kosha_rovio: " << frames << " images fed, " << trajectory.count() << " poses written, " << wall_s
            << " s" << std::endl;
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception &e) {
    std::cerr << "kosha_rovio: error: " << e.what() << std::endl;
    return 1;
  }
}
