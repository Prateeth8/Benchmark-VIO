// kosha_dmvio: DM-VIO (monocular direct sparse odometry + IMU, delayed
// marginalization) on a prepared input folder, without ROS and without a
// display. It follows dm-vio/src/main_dmvio_dataset.cpp (non-real-time mode:
// tracking and mapping run one after the other, no frame is skipped), with
// these differences:
//   * images, IMU and calibration come from the kosha input folder;
//   * the candidate pixels of new keyframes and the first start poses of the
//     coarse tracker come from the track files (kosha_dmvio_hooks.h), unless
//     --native-frontend is given;
//   * the trajectory is written as estimate.txt (world_from_imu, metric).
//
//   kosha_dmvio --input DIR --tracks DIR --output DIR [--native-frontend]
//       --camera FILE --camchain FILE --settings FILE      (written by systems/dmvio.py)
//       [--crop_x N --crop_y N] [--mode 1] [--candidates tracks|tracks+gradient|gradient]
//       [--motion_prior 1|0] [--track_neighbors 4] [--track_window 8] [--track_min_grad 10]
//       [--min_track_points 0] [--max_frames N] [--quiet 1|0]
//
// See README.md in this folder.

#include <algorithm>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <boost/thread.hpp>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include "yaml-cpp/yaml.h"

#include "util/MainSettings.h"
#include "util/SettingsUtil.h"
#include "util/settings.h"
#include "util/globalCalib.h"
#include "util/NumType.h"
#include "util/MinimalImage.h"
#include "util/ImageAndExposure.h"
#include "util/Undistort.h"
#include "util/FrameShell.h"
#include "IOWrapper/ImageRW.h"
#include "IOWrapper/Output3DWrapper.h"
#include "FullSystem/FullSystem.h"
#include "IMU/IMUTypes.h"
#include "IMU/IMUSettings.h"
#include "IMU/IMUIntegration.hpp"
#include "GTSAMIntegration/PoseTransformationIMU.h"

#include "kosha_dmvio_hooks.h"
#include "kosha_io.hpp"

namespace kosha_dmvio {

struct PoseRow {
  int id = 0;  // image index (the id given to FullSystem::addActiveFrame)
  double p[3] = {0, 0, 0};
  double q[4] = {0, 0, 0, 1};  // x y z w
};

// Declared a friend of dso::FullSystem by the patch: reads the frame history.
struct Access {
  // All tracked frames as world_from_imu in metric scale, the way
  // FullSystem::printResult(file, false, true, true) computes them
  // ("resultScaled.txt" of dmvio_dataset): keyframes with their optimized
  // pose, other frames relative to the keyframe they were tracked against,
  // then through TransformDSOToIMU (scale, gravity direction, T_cam_imu).
  static void trajectory(dso::FullSystem &fs, bool lockTracking, std::vector<PoseRow> &out) {
    out.clear();
    boost::unique_lock<boost::mutex> lock(fs.trackMutex, boost::defer_lock);
    if (lockTracking) lock.lock();
    boost::unique_lock<boost::mutex> crlock(fs.shellPoseMutex, boost::try_to_lock);
    dmvio::TransformDSOToIMU &transform = fs.imuIntegration.getTransformDSOToIMU();
    for (dso::FrameShell *s : fs.allFrameHistory) {
      if (!s->poseValid) continue;
      dso::SE3 camToWorld = s->camToWorld;
      if (s->keyframeId == -1 && s->trackingRef != 0) camToWorld = s->trackingRef->camToWorld * s->camToTrackingRef;
      const dso::Mat44 worldToCam = camToWorld.inverse().matrix();
      const dso::Mat44 imuToWorld = transform.transformPose(worldToCam);
      const Eigen::Matrix3d R = imuToWorld.topLeftCorner<3, 3>();
      const Eigen::Quaterniond q(R);
      PoseRow row;
      row.id = s->incoming_id;
      for (int i = 0; i < 3; ++i) row.p[i] = imuToWorld(i, 3);
      row.q[0] = q.x();
      row.q[1] = q.y();
      row.q[2] = q.z();
      row.q[3] = q.w();
      out.push_back(row);
    }
  }
  static double scale(dso::FullSystem &fs) { return fs.imuIntegration.getTransformDSOToIMU().getScale(); }
  static bool imuUsed(dso::FullSystem &fs) { return fs.imuUsedBefore; }
  static long keyframes(dso::FullSystem &fs) { return static_cast<long>(fs.allKeyFramesHistory.size()); }
  static long frames(dso::FullSystem &fs) { return static_cast<long>(fs.allFrameHistory.size()); }
};

// Records the state DM-VIO reports (visual initializer, visual only, visual-inertial).
class StatusWrapper : public dso::IOWrap::Output3DWrapper {
 public:
  void publishSystemStatus(dmvio::SystemStatus systemStatus) override {
    status = systemStatus;
    if (systemStatus == dmvio::VISUAL_ONLY && firstVisualFrame < 0) firstVisualFrame = currentFrame;
    if (systemStatus == dmvio::VISUAL_INERTIAL && firstInertialFrame < 0) firstInertialFrame = currentFrame;
  }
  void reset() override {
    status = dmvio::VISUAL_INIT;
    firstVisualFrame = -1;
    firstInertialFrame = -1;
  }
  dmvio::SystemStatus status = dmvio::VISUAL_INIT;
  int currentFrame = -1;
  int firstVisualFrame = -1;    // image index at which the visual initializer finished
  int firstInertialFrame = -1;  // image index at which the IMU initialization was taken over
};

// IMU measurements for one image interval, as dso::ImageFolderReader::loadIMUData
// builds them: every measurement with t_prev < t <= t_cur, each with the time
// since the measurement before it, and a measurement exactly at t_cur (DM-VIO
// expects one at every image time; its Python tools interpolate it in advance,
// here it is interpolated linearly between the two neighbours). Times are in
// the IMU clock. Returns false if the IMU data does not reach t_cur.
class ImuFeeder {
 public:
  explicit ImuFeeder(const std::vector<kosha::ImuRow> &rows) : rows_(rows) {}

  bool gather(int64_t t_prev, int64_t t_cur, dmvio::IMUData &out) {
    out.clear();
    while (cursor_ < rows_.size() && rows_[cursor_].t_ns <= t_prev) ++cursor_;
    int64_t last = t_prev;
    size_t i = cursor_;
    for (; i < rows_.size() && rows_[i].t_ns <= t_cur; ++i) {
      push(out, rows_[i].accel, rows_[i].gyro, rows_[i].t_ns - last);
      last = rows_[i].t_ns;
    }
    cursor_ = i;
    if (last == t_cur) return !out.empty();
    // Interpolate a measurement at the image time.
    if (i < rows_.size() && i > 0) {
      const kosha::ImuRow &a = rows_[i - 1], &b = rows_[i];
      const double w = static_cast<double>(t_cur - a.t_ns) / static_cast<double>(b.t_ns - a.t_ns);
      double acc[3], gyr[3];
      for (int k = 0; k < 3; ++k) {
        acc[k] = (1 - w) * a.accel[k] + w * b.accel[k];
        gyr[k] = (1 - w) * a.gyro[k] + w * b.gyro[k];
      }
      push(out, acc, gyr, t_cur - last);
      return true;
    }
    if (i < rows_.size()) {
      // The image is older than the first IMU sample by less than max_hold: use that sample.
      if (rows_[i].t_ns - t_cur > max_hold_ns) return false;
      push(out, rows_[i].accel, rows_[i].gyro, t_cur - last);
      return true;
    }
    // Past the last IMU sample: hold it for a short time only.
    if (rows_.empty() || t_cur - rows_.back().t_ns > max_hold_ns) return false;
    push(out, rows_.back().accel, rows_.back().gyro, t_cur - last);
    return true;
  }

  int64_t max_hold_ns = 20000000;  // 20 ms

 private:
  static void push(dmvio::IMUData &out, const double acc[3], const double gyr[3], int64_t dt_ns) {
    if (dt_ns <= 0) return;
    out.push_back(dmvio::IMUMeasurement(Eigen::Vector3d(acc[0], acc[1], acc[2]),
                                        Eigen::Vector3d(gyr[0], gyr[1], gyr[2]),
                                        static_cast<double>(dt_ns) * 1e-9));
  }
  const std::vector<kosha::ImuRow> &rows_;
  size_t cursor_ = 0;
};

// Everything needed to write the result, also from the exit handler.
struct Session {
  std::string output;
  std::vector<kosha::ImageRow> images;
  dso::FullSystem *system = nullptr;
  Hooks hooks;
  StatusWrapper status;
  kosha::Stats stats;
  bool native = false;
  long framesFed = 0;
  long trackObservations = 0;
  long stereoRecordsIgnored = 0;
  long framesWithoutTrackFile = 0;
  long framesSkipped = 0;
  long resets = 0;
  std::string stopReason = "end_of_sequence";
  std::chrono::steady_clock::time_point start;
  bool written = false;
  bool inEstimator = false;  // inside FullSystem::addActiveFrame

  void write(bool lockTracking) {
    if (written) return;
    written = true;
    std::vector<PoseRow> rows;
    double scale = 1.0;
    bool imuUsed = false;
    long keyframes = 0;
    if (system != nullptr) {
      Access::trajectory(*system, lockTracking, rows);
      scale = Access::scale(*system);
      imuUsed = Access::imuUsed(*system);
      keyframes = Access::keyframes(*system);
    }
    kosha::TrajectoryWriter writer(kosha::join_path(output, "estimate.txt"));
    for (const PoseRow &row : rows) {
      if (row.id < 0 || row.id >= static_cast<int>(images.size())) continue;
      writer.write(images[static_cast<size_t>(row.id)].t_ns, row.p, row.q);
    }
    writer.flush();
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    stats.set("frontend", native ? "native" : "disk_lightglue");
    stats.set("frames", framesFed);
    stats.set("poses", writer.count());
    stats.set("track_observations", trackObservations);
    stats.set("poses_dropped", writer.dropped());
    stats.set("stop_reason", stopReason);
    stats.set("seconds", seconds);
    stats.set("resets", resets);
    stats.set("frames_skipped", framesSkipped);
    stats.set("keyframes", keyframes);
    // 1: the IMU initialization succeeded and the scale below is the estimated
    // metric scale. 0: the trajectory is in the arbitrary scale of the visual map.
    stats.set("imu_initialized", imuUsed ? 1 : 0);
    stats.set("scale", scale);
    stats.set("first_visual_frame", status.firstVisualFrame);
    stats.set("first_inertial_frame", status.firstInertialFrame);
    stats.set("candidates", hooks.candidates == CANDIDATES_GRADIENT
                                ? "gradient"
                                : (hooks.candidates == CANDIDATES_TRACKS ? "tracks" : "tracks+gradient"));
    stats.set("motion_prior", hooks.motionPrior ? 1 : 0);
    stats.set("stereo_records_ignored", stereoRecordsIgnored);
    stats.set("frames_without_track_file", framesWithoutTrackFile);
    stats.set("candidate_keyframes", hooks.keyframes);
    stats.set("candidate_keyframes_without_tracks", hooks.keyframesWithoutTracks);
    stats.set("candidate_keyframes_fallback", hooks.keyframesFallback);
    stats.set("candidate_pixels_track", hooks.trackPixels);
    stats.set("candidate_pixels_neighbor", hooks.neighborPixels);
    stats.set("candidate_pixels_gradient", hooks.gradientPixels);
    stats.set("tracks_outside_image", hooks.tracksOutside);
    stats.set("coarse_tracked", hooks.coarseTracked);
    stats.set("coarse_with_imu_hint", hooks.coarseWithImuHint);
    stats.set("motion_prior_offered", hooks.priorOffered);
    stats.set("motion_prior_won", hooks.priorWon);
    stats.write(kosha::join_path(output, "stats.txt"));
  }
};

Session *g_session = nullptr;

// DM-VIO calls exit(1) in a few places (e.g. NaN in the IMU graph), and the
// runner itself ends with an error if an image cannot be read. The poses
// estimated so far are written before the process ends; the exit status stays
// nonzero.
void exit_handler() {
  Session *s = g_session;
  if (s == nullptr || s->written) return;
  try {
    // Inside addActiveFrame the tracking mutex is held by this thread already.
    const bool inEstimator = s->inEstimator;
    s->stopReason = inEstimator ? "dmvio_called_exit" : "runner_error";
    s->write(!inEstimator);
    std::fprintf(stderr, "kosha_dmvio: the process ends early (%s); wrote the poses estimated so far\n",
                 s->stopReason.c_str());
  } catch (...) {
  }
}

int run(int argc, char **argv) {
  std::setlocale(LC_ALL, "C");
  const kosha::Args args = kosha::parse_args(argc, argv);

  static Session session;  // static: the exit handler may run after main returned
  session.output = args.output;
  session.native = args.native_frontend;
  session.start = std::chrono::steady_clock::now();
  session.images = kosha::read_images(args.input);
  const std::vector<kosha::ImuRow> imu = kosha::read_imu(args.input);
  const kosha::Calib calib = kosha::read_calib(args.input);
  if (imu.empty()) throw std::runtime_error("imu.csv holds no measurements");
  if (calib.cams.empty()) throw std::runtime_error("calib.txt holds no camera");

  const std::string cameraFile = args.get("camera", kosha::join_path(args.output, "camera.txt"));
  const std::string camchainFile = args.get("camchain", kosha::join_path(args.output, "camchain.yaml"));
  const std::string settingsFile = args.get("settings", kosha::join_path(args.output, "settings.yaml"));
  const int cropX = static_cast<int>(args.get_int("crop_x", 0));
  const int cropY = static_cast<int>(args.get_int("crop_y", 0));
  const long maxFrames = args.get_int("max_frames", 0);
  const int mode = static_cast<int>(args.get_int("mode", 1));

  // ---- the front end --------------------------------------------------------
  Hooks &hooks = session.hooks;
  std::string candidates = args.get("candidates", "tracks");
  if (args.native_frontend) candidates = "gradient";
  if (candidates == "tracks") hooks.candidates = CANDIDATES_TRACKS;
  else if (candidates == "tracks+gradient") hooks.candidates = CANDIDATES_TRACKS_GRADIENT;
  else if (candidates == "gradient") hooks.candidates = CANDIDATES_GRADIENT;
  else throw std::runtime_error("--candidates must be tracks, tracks+gradient or gradient, not " + candidates);
  hooks.motionPrior = !args.native_frontend && args.get_int("motion_prior", 1) != 0;
  hooks.neighbors = static_cast<int>(args.get_int("track_neighbors", 4));
  hooks.window = static_cast<int>(args.get_int("track_window", 8));
  hooks.minGrad = static_cast<float>(args.get_double("track_min_grad", 10.0));
  hooks.minTrackPoints = static_cast<int>(args.get_int("min_track_points", 0));
  const bool useTracks = !args.native_frontend && (hooks.candidates != CANDIDATES_GRADIENT || hooks.motionPrior);

  // Relative motion of each image pair (image i-1 -> image i) from frames.csv.
  if (useTracks && hooks.motionPrior) {
    const std::map<int64_t, kosha::FrameInfo> frames = kosha::read_frames(args.tracks);
    for (size_t i = 1; i < session.images.size(); ++i) {
      const std::map<int64_t, kosha::FrameInfo>::const_iterator it = frames.find(session.images[i].t_ns);
      if (it == frames.end() || it == frames.begin() || !it->second.rel_valid) continue;
      // The row before must be the image before, otherwise the motion spans another pair.
      if (std::prev(it)->first != session.images[i - 1].t_ns) continue;
      RelMotion m;
      m.valid = true;
      for (int k = 0; k < 4; ++k) m.q[k] = it->second.rel_q[k];
      for (int k = 0; k < 3; ++k) m.t[k] = it->second.rel_t[k];
      hooks.motions[static_cast<int>(i)] = m;
    }
    std::cout << "kosha_dmvio: " << hooks.motions.size() << " relative motions from frames.csv" << std::endl;
  }

  // ---- DM-VIO settings, as main_dmvio_dataset.cpp sets them up ----------------
  static dmvio::MainSettings mainSettings;
  static dmvio::IMUCalibration imuCalibration;
  static dmvio::IMUSettings imuSettings;  // FullSystem keeps a reference to it
  std::shared_ptr<dmvio::SettingsUtil> settingsUtil = std::make_shared<dmvio::SettingsUtil>();
  imuSettings.registerArgs(*settingsUtil);
  imuCalibration.registerArgs(*settingsUtil);
  mainSettings.registerArgs(*settingsUtil);

  mainSettings.settingsDefault(0);  // preset=0: default point numbers, no real-time enforcing
  {
    // mode=1: no photometric calibration, affine brightness is estimated.
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "mode=%d", mode);
    mainSettings.parseArgument(buffer, *settingsUtil);
  }
  dso::disableAllDisplay = true;                                         // nogui=1
  dso::setting_debugout_runquiet = args.get_int("quiet", 1) != 0;        // quiet=1
  dso::setting_logStuff = false;                                         // nolog=1
  dso::setting_useIMU = true;                                            // useimu=1
  {
    std::ifstream probe(settingsFile);
    if (!probe) throw std::runtime_error("cannot open " + settingsFile);
    const YAML::Node node = YAML::LoadFile(settingsFile);
    settingsUtil->tryReadFromYaml(node);
  }
  mainSettings.calib = cameraFile;
  mainSettings.gammaCalib = "";
  mainSettings.vignette = "";
  mainSettings.imuCalibFile = camchainFile;
  mainSettings.playbackSpeed = 0;  // every frame is processed, tracking and mapping in turn
  mainSettings.preload = false;
  imuSettings.resultsPrefix = kosha::join_path(args.output, "dmvio_");
  {
    std::ifstream probe(camchainFile);
    if (!probe) throw std::runtime_error("cannot open " + camchainFile);
  }
  imuCalibration.loadFromFile(mainSettings.imuCalibFile);
  imuCalibration.gravity << 0.0, 0.0, -calib.gravity;

  std::cout << "Settings:\n";
  settingsUtil->printAllSettings(std::cout);
  {
    std::ofstream settingsStream(imuSettings.resultsPrefix + "used_settings.txt");
    settingsUtil->printAllSettings(settingsStream);
  }

  const bool linearizeOperation = true;
  if (dso::setting_minFramesBetweenKeyframes < 0) {
    dso::setting_minFramesBetweenKeyframes = -dso::setting_minFramesBetweenKeyframes;
    std::cout << "Using setting_minFramesBetweenKeyframes=" << dso::setting_minFramesBetweenKeyframes
              << " because of non-realtime mode." << std::endl;
  }

  // ---- camera ---------------------------------------------------------------
  std::unique_ptr<dso::Undistort> undistorter(
      dso::Undistort::getUndistorterForFile(mainSettings.calib, mainSettings.gammaCalib, mainSettings.vignette));
  if (!undistorter) throw std::runtime_error("cannot read the camera file " + cameraFile);
  const int widthIn = undistorter->getOriginalSize()[0], heightIn = undistorter->getOriginalSize()[1];
  const int width = undistorter->getSize()[0], height = undistorter->getSize()[1];
  if (widthIn != calib.cams[0].width || heightIn != calib.cams[0].height)
    throw std::runtime_error("camera.txt and calib.txt disagree on the image size");
  {
    const Eigen::Matrix3f K = undistorter->getK().cast<float>();
    dso::setGlobalCalib(width, height, K);
  }
  float *gamma = undistorter->photometricUndist != nullptr ? undistorter->photometricUndist->getG() : nullptr;
  if (dso::setting_photometricCalibration > 0 && gamma == nullptr)
    throw std::runtime_error("no photometric calibration: only --mode 1 or 2 can be used");

  // ---- the estimator --------------------------------------------------------
  dso::FullSystem *fullSystem = new dso::FullSystem(linearizeOperation, imuCalibration, imuSettings);
  fullSystem->setGammaFunction(gamma);
  fullSystem->outputWrapper.push_back(&session.status);
  fullSystem->koshaHooks = &hooks;
  session.system = fullSystem;
  g_session = &session;
  std::atexit(exit_handler);

  ImuFeeder feeder(imu);
  const int64_t offset_ns = static_cast<int64_t>(std::llround(calib.cam_time_offset_s * 1e9));
  const int64_t t0_ns = session.images.front().t_ns;
  size_t numImages = session.images.size();
  if (maxFrames > 0 && static_cast<size_t>(maxFrames) < numImages) numImages = static_cast<size_t>(maxFrames);
  // Length of the IMU interval handed in with the first image (it only serves
  // the gravity direction): one image period.
  int64_t firstInterval_ns = 50000000;
  if (session.images.size() > 1 && session.images[1].t_ns > t0_ns) firstInterval_ns = session.images[1].t_ns - t0_ns;

  std::vector<kosha::TrackRecord> records;
  int64_t tPrevImu_ns = t0_ns + offset_ns - firstInterval_ns;
  int64_t tPrevImage_ns = t0_ns - 1;
  for (size_t ii = 0; ii < numImages; ++ii) {
    const kosha::ImageRow &row = session.images[ii];
    if (row.paths.empty()) throw std::runtime_error("images.csv: a row without an image path");
    if (row.t_ns <= tPrevImage_ns) {
      std::cout << "kosha_dmvio: image " << ii << " does not advance in time, skipped" << std::endl;
      ++session.framesSkipped;
      continue;
    }

    dmvio::IMUData imuData;
    const int64_t tCurImu_ns = row.t_ns + offset_ns;
    if (!feeder.gather(tPrevImu_ns, tCurImu_ns, imuData) || imuData.empty()) {
      if (session.framesFed == 0 && ii + 1 < numImages) {
        // No IMU data yet: start with a later image.
        std::cout << "kosha_dmvio: no IMU data for image " << ii << ", skipped" << std::endl;
        ++session.framesSkipped;
        tPrevImu_ns = tCurImu_ns;
        tPrevImage_ns = row.t_ns;
        continue;
      }
      std::cout << "kosha_dmvio: the IMU data ends before image " << ii << ", stopping" << std::endl;
      session.stopReason = "imu_data_ended";
      break;
    }
    tPrevImu_ns = tCurImu_ns;
    tPrevImage_ns = row.t_ns;

    std::unique_ptr<dso::MinimalImageB> raw(dso::IOWrap::readImageBW_8U(row.paths[0]));
    if (!raw) throw std::runtime_error("cannot read the image " + row.paths[0]);
    if (raw->w != widthIn || raw->h != heightIn)
      throw std::runtime_error("image " + row.paths[0] + " does not have the size of the calibration");
    // Seconds since the first image: DM-VIO only uses time differences.
    const double timestamp = static_cast<double>(row.t_ns - t0_ns) * 1e-9;
    std::unique_ptr<dso::ImageAndExposure> image(undistorter->undistort<unsigned char>(raw.get(), 1.0f, timestamp));
    raw.reset();

    hooks.currentId = static_cast<int>(ii);
    hooks.currentPoints.clear();
    if (useTracks && hooks.candidates != CANDIDATES_GRADIENT) {
      if (!kosha::read_tracks(args.tracks, row.t_ns, records)) ++session.framesWithoutTrackFile;
      for (const kosha::TrackRecord &r : records) {
        if (r.cam != 0) {
          ++session.stereoRecordsIgnored;
          continue;
        }
        Point p;
        p.x = r.x - static_cast<float>(cropX);
        p.y = r.y - static_cast<float>(cropY);
        hooks.currentPoints.push_back(p);
      }
      session.trackObservations += static_cast<long>(hooks.currentPoints.size());
    } else if (useTracks) {
      // Only the relative motion of frames.csv is used: count the image pairs.
      if (hooks.motions.count(static_cast<int>(ii)) > 0) ++session.trackObservations;
    }

    session.status.currentFrame = static_cast<int>(ii);
    try {
      session.inEstimator = true;
      fullSystem->addActiveFrame(image.get(), static_cast<int>(ii), &imuData, nullptr);
      session.inEstimator = false;
    } catch (const std::exception &e) {
      session.inEstimator = false;
      // The estimator gave up (tracking lost entirely, or a singular system in GTSAM).
      std::cout << "kosha_dmvio: DM-VIO stopped at image " << ii << ": " << e.what() << std::endl;
      std::cerr << "kosha_dmvio: DM-VIO stopped at image " << ii << ": " << e.what() << std::endl;
      session.stopReason = "estimator_failed";
      ++session.framesFed;
      break;
    }
    ++session.framesFed;
    image.reset();

    if (fullSystem->initFailed || dso::setting_fullResetRequested) {
      if (ii < 250 || dso::setting_fullResetRequested) {
        std::cout << "kosha_dmvio: RESETTING at image " << ii << std::endl;
        std::vector<dso::IOWrap::Output3DWrapper *> wraps = fullSystem->outputWrapper;
        session.system = nullptr;
        delete fullSystem;
        for (dso::IOWrap::Output3DWrapper *ow : wraps) ow->reset();
        fullSystem = new dso::FullSystem(linearizeOperation, imuCalibration, imuSettings);
        fullSystem->setGammaFunction(gamma);
        fullSystem->outputWrapper = wraps;
        fullSystem->koshaHooks = &hooks;
        session.system = fullSystem;
        dso::setting_fullResetRequested = false;
        ++session.resets;
      }
    }

    if (fullSystem->isLost) {
      std::cout << "kosha_dmvio: DM-VIO reports LOST at image " << ii << std::endl;
      session.stopReason = "lost";
      break;
    }
    if ((ii + 1) % 500 == 0)
      std::cout << "kosha_dmvio: " << (ii + 1) << " / " << numImages << " images, "
                << Access::keyframes(*fullSystem) << " keyframes, status " << static_cast<int>(session.status.status)
                << std::endl;
  }

  fullSystem->blockUntilMappingIsFinished();
  session.write(true);
  std::cout << "kosha_dmvio: " << session.framesFed << " images fed, stop reason " << session.stopReason
            << ", IMU initialized " << (Access::imuUsed(*fullSystem) ? 1 : 0) << ", scale "
            << Access::scale(*fullSystem) << std::endl;

  for (dso::IOWrap::Output3DWrapper *ow : fullSystem->outputWrapper) ow->join();
  session.system = nullptr;
  delete fullSystem;
  return 0;
}

}  // namespace kosha_dmvio

int main(int argc, char **argv) {
  try {
    return kosha_dmvio::run(argc, argv);
  } catch (const std::exception &e) {
    std::cerr << "kosha_dmvio: " << e.what() << std::endl;
    return 1;
  }
}
