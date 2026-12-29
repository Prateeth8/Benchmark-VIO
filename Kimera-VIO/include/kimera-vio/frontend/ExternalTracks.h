/**
 * @file   ExternalTracks.h
 * @brief  Feature tracks computed outside of Kimera (Kosha front end: DISK
 * keypoints, LightGlue matching, MAGSAC++), read from one file per frame. They
 * take the place of feature detection, optical-flow tracking and sparse stereo
 * matching of the stereo frontend.
 *
 * Track file <directory>/<timestamp [ns]>.bin: little-endian records of
 *   int32 track id, int32 camera (0 left, 1 right), float32 x, float32 y
 * (16 bytes). Pixels refer to the cameras of LeftCameraParams.yaml and
 * RightCameraParams.yaml. A track id denotes one point across frames; a
 * camera-1 record with the id of a camera-0 record of the same file is the
 * stereo match of that point.
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <gflags/gflags.h>
#include <opencv2/core/core.hpp>

#include "kimera-vio/common/vio_types.h"
#include "kimera-vio/frontend/CameraParams.h"
#include "kimera-vio/frontend/Frame.h"
#include "kimera-vio/frontend/StereoCamera.h"
#include "kimera-vio/frontend/StereoFrame.h"
#include "kimera-vio/frontend/StereoMatchingParams.h"
#include "kimera-vio/utils/Macros.h"

DECLARE_string(external_tracks_dir);

namespace VIO {

class ExternalTracks {
 public:
  KIMERA_POINTER_TYPEDEFS(ExternalTracks);
  KIMERA_DELETE_COPY_CONSTRUCTORS(ExternalTracks);

  /// @param max_feature_age a point is observed in at most this many
  /// keyframes under one landmark id (as maxFeatureAge of the tracker), then
  /// it continues as a new landmark.
  ExternalTracks(const std::string& directory,
                 const StereoCamera::ConstPtr& stereo_camera,
                 const StereoMatchingParams& stereo_matching_params,
                 const size_t& max_feature_age);

  /// True if --external_tracks_dir is set.
  static bool Enabled();

  /// In place of Tracker::featureTracking: fills keypoints, landmark ids,
  /// ages, scores and versors of the left frame from its track file.
  void fillLeftFrame(Frame* left_frame);

  /// In place of FeatureDetector::featureDetection at a keyframe: ages the
  /// landmarks, and restarts the points that the geometric verification of
  /// this keyframe rejected (landmark id -1) as new landmarks.
  void updateAtKeyframe(Frame* left_frame);

  /// In place of StereoMatcher::sparseStereoReconstruction. Must follow
  /// fillLeftFrame of the same frame.
  void stereoReconstruction(StereoFrame* stereo_frame) const;

 private:
  struct Record {
    int32_t id;
    int32_t cam;
    float x;
    float y;
  };
  static_assert(sizeof(Record) == 16, "a track record has 16 bytes");

  struct TrackState {
    LandmarkId lmk_id;
    size_t age;  // number of keyframes that observed the landmark
  };

  std::vector<Record> readFile(const Timestamp& timestamp) const;

  const std::string directory_;
  const StereoMatchingParams stereo_matching_params_;
  const size_t max_feature_age_;

  //! Cameras as given in the parameter files, and their rectification.
  const CameraParams left_cam_params_;
  const CameraParams right_cam_params_;
  const cv::Mat R1_, R2_, P1_, P2_;
  //! Focal length [px] times baseline [m] of the rectified pair.
  const double fx_b_;

  //! Track id of the front end -> landmark of Kimera.
  std::unordered_map<int32_t, TrackState> tracks_;
  LandmarkId next_lmk_id_ = 0;

  //! Frame filled last: track id and right pixel per left keypoint.
  Timestamp cur_timestamp_ = -1;
  std::vector<int32_t> cur_track_ids_;
  std::vector<bool> cur_has_right_;
  KeypointsCV cur_right_keypoints_;

  //! Statistics, printed once in a while.
  size_t nr_frames_ = 0u;
  size_t nr_left_ = 0u;
  mutable size_t nr_stereo_calls_ = 0u;
  mutable size_t nr_stereo_given_ = 0u;
  mutable size_t nr_stereo_valid_ = 0u;
};

}  // namespace VIO
