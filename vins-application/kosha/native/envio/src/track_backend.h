// Drives EnVIO's filter (nesl::sl_iekf) from the track files of the learned
// front end instead of EnVIO's own image processing.
//
// This file and track_backend.cpp are derived from EnVIO (src/core/sl_iekf.cpp,
// Copyright (c) 2021 Jae Hyung Jung, GPLv3): the measurement model, the state
// layout and the sign conventions are the filter's. They are distributed under
// the GNU General Public License version 3, like EnVIO.
//
// What stays EnVIO's: the state (IMU state on SE_2(3), one cloned pose of the
// previous image, one depth per feature anchored in the previous image), the
// IMU propagation, the covariance bookkeeping (stateReplacement,
// marginalizeFromIndex, validateCovMtx) and, in the photometric mode, the
// update itself (filterUpdate).
//
// What the track files replace:
//   vision_meas::processStereoImage   detection on a gradient grid, left-right
//                                     LK matching, fundamental-matrix RANSAC
//   sl_iekf::trackFeatures            "tracking" by projecting each feature
//                                     with the updated state, and the NCC /
//                                     intensity tests that end a feature
//   sl_iekf::initializeFeatures       creation of features at detected pixels
// See README.md for the details and the reasons.
#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/core/core.hpp>

#include "core/sl_iekf.h"
#include "kosha_io.hpp"

namespace kosha_envio {

struct Counters {
  long frames = 0;              // images processed
  long track_records = 0;       // records read from the track files
  long updates = 0;             // filter updates carried out
  long update_failures = 0;     // updates skipped: normal matrix not positive definite
  long measurements = 0;        // feature measurements used in updates
  long gate_rejected = 0;       // features removed by the chi-square gate
  long gate_overridden = 0;     // images where the gate was switched off (too many rejections)
  long dropped_track_end = 0;   // features removed because their id left the image
  long dropped_depth = 0;       // features removed: not in front of the camera any more
  long dropped_patch = 0;       // features removed by the NCC / intensity test
  long dropped_margin = 0;      // features removed: tracked position too close to the border
  long stereo_inits = 0;        // features created with a depth from the camera-1 record
  long mono_inits = 0;          // features created with a prior depth (camera-0 record only)
  long stereo_bad_depth = 0;    // attempts to create a feature from a camera-1 record whose
                                // triangulated depth or parallax was outside the accepted range
  long cam0_records = 0;        // camera-0 track records read
  long cam1_records = 0;        // camera-1 track records read (tracks with a stereo match)
  long features_sum = 0;        // sum over images of the features in the state
  long stereo_features_sum = 0; // sum over images of the features created from stereo
  double residual_sq_sum = 0;   // sum of squared reprojection residuals [px^2] at the prior
};

class TrackBackend {
 public:
  explicit TrackBackend(nesl::sl_iekf &filter) : f_(filter) {}

  // Reads the "/envio_node/kosha/..." parameters and the camera parameters.
  // Call after sl_iekf::LoadParameters().
  void configure(const ros::NodeHandle &n);

  // True if process() needs the camera-0 image (photometric update or the
  // patch test); otherwise the runner does not read image files at all.
  bool needsImage() const { return photometric_ || patch_check_; }

  // One image: the filter state has been propagated to the image time.
  // img_l: camera-0 image (CV_8UC1) or an empty matrix if !needsImage().
  void process(const cv::Mat &img_l, const std::vector<kosha::TrackRecord> &records);

  const Counters &counters() const { return counters_; }
  std::string describe() const;

  // Access to the private state of the filter, also used by the runner in
  // the native mode.
  static void seed(nesl::sl_iekf &f, unsigned int seed) { f.generator_.seed(seed); }
  static M3d rotation(const nesl::sl_iekf &f) { return f.Xi_.block<3, 3>(0, 0); }
  static V3d position(const nesl::sl_iekf &f) { return f.Xi_.block<3, 1>(0, 3); }
  static void setGyroBias(nesl::sl_iekf &f, const V3d &bg) { f.bg_ = bg; }
  static int numFeatures(const nesl::sl_iekf &f) { return static_cast<int>(f.photo_map_.size()); }

 private:
  typedef std::unordered_map<int, V2d> PixelMap;

  bool insideMargin(const V2d &px) const;
  bool triangulateStereo(const V2d &px_l, const V2d &px_r, double &depth_l, double &depth_r) const;
  void reprojectionUpdate(const PixelMap &z0, std::vector<char> &rejected);
  void reanchor(const std::vector<cv::Mat> &pyr, const PixelMap &z0, const PixelMap &z1,
                const std::vector<char> &rejected);
  void createFeatures(const std::vector<cv::Mat> &pyr, const std::vector<kosha::TrackRecord> &records,
                      const PixelMap &z1);
  void fillIntensity(const std::vector<cv::Mat> &pyr, const V2d &px,
                     std::vector<std::vector<double>> &intensity) const;

  nesl::sl_iekf &f_;

  // options
  bool photometric_ = false;     // update: photometric (EnVIO) or reprojection
  bool use_mono_ = true;         // create features from tracks without a camera-1 record
  bool patch_check_ = false;     // EnVIO's NCC and intensity tests at the tracked position
  double ncc_min_ = 0.80;
  double px_std_ = 1.5;          // [px] noise of a tracked position (reprojection update)
  double chi2_gate_ = 9.21;      // 2 degrees of freedom; <= 0: no gate
  double gate_max_fraction_ = 0.5;
  double mono_depth_ = 3.0;      // [m] prior depth when the state holds no usable feature
  double mono_idepth_std_ = 0.3; // [1/m]
  int mono_min_obs_ = 2;         // images a track must have been seen in before it is used
  int max_rejects_ = 2;          // a track rejected this often is never used again
  double min_depth_ = 0.3, max_depth_ = 20.0, min_parallax_ = 1.0;

  // cameras (exact pinhole parameters of the undistorted images)
  M3d Kl_ = M3d::Identity(), Kl_inv_ = M3d::Identity();
  M3d Kr_ = M3d::Identity(), Kr_inv_ = M3d::Identity();
  M4d T_rl_ = M4d::Identity(), T_lr_ = M4d::Identity();
  int width_ = 0, height_ = 0;
  double margin_ = 0.0;

  // per-track bookkeeping
  std::unordered_map<int, int> seen_;     // id -> number of consecutive images with this id
  std::unordered_map<int, int> rejects_;  // id -> times the filter rejected it
  std::unordered_map<int, char> stereo_born_;  // ids in the state that were created from stereo

  Counters counters_;
};

}  // namespace kosha_envio
