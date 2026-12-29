/**
 * @file   ExternalTracks.cpp
 * @brief  Feature tracks computed outside of Kimera, see ExternalTracks.h.
 */

#include "kimera-vio/frontend/ExternalTracks.h"

#include <cmath>
#include <fstream>
#include <optional>

#include <glog/logging.h>

#include "kimera-vio/frontend/UndistorterRectifier.h"

DEFINE_string(external_tracks_dir,
              "",
              "Directory with one feature track file per frame "
              "(<timestamp [ns]>.bin). If set, the stereo frontend reads its "
              "keypoints, their association over time and their stereo "
              "matches from these files instead of detecting corners, "
              "tracking them with optical flow and matching them along the "
              "epipolar line.");
DEFINE_double(external_tracks_max_row_diff,
              2.0,
              "A stereo match of an external track is used only if its two "
              "rectified pixels differ by at most this many rows.");

namespace VIO {

static_assert(sizeof(float) == 4, "track files hold 32-bit floats");

ExternalTracks::ExternalTracks(
    const std::string& directory,
    const StereoCamera::ConstPtr& stereo_camera,
    const StereoMatchingParams& stereo_matching_params,
    const size_t& max_feature_age)
    : directory_(directory),
      stereo_matching_params_(stereo_matching_params),
      max_feature_age_(max_feature_age),
      left_cam_params_(CHECK_NOTNULL(stereo_camera.get())->getLeftCamParams()),
      right_cam_params_(stereo_camera->getRightCamParams()),
      R1_(stereo_camera->getR1()),
      R2_(stereo_camera->getR2()),
      P1_(stereo_camera->getP1()),
      P2_(stereo_camera->getP2()),
      fx_b_(stereo_camera->getStereoCalib()->fx() *
            stereo_camera->getBaseline()) {
  CHECK(!directory_.empty());
  CHECK_GT(fx_b_, 0.0);
  LOG(INFO) << "ExternalTracks: reading feature tracks from " << directory_
            << "\n rectified left camera matrix P1:\n"
            << P1_ << "\n baseline [m]: " << stereo_camera->getBaseline()
            << "\n landmark age limit [keyframes]: " << max_feature_age_;
}

bool ExternalTracks::Enabled() { return !FLAGS_external_tracks_dir.empty(); }

std::vector<ExternalTracks::Record> ExternalTracks::readFile(
    const Timestamp& timestamp) const {
  const std::string filename =
      directory_ + "/" + std::to_string(timestamp) + ".bin";
  std::ifstream fin(filename, std::ios::binary | std::ios::ate);
  LOG_IF(FATAL, !fin.is_open())
      << "ExternalTracks: no track file for the frame with timestamp "
      << timestamp << " (" << filename << "). Run the front end on this "
      << "frame, or stop Kimera before it with --final_k.";
  const std::streamsize size = fin.tellg();
  LOG_IF(FATAL, size < 0 || static_cast<size_t>(size) % sizeof(Record) != 0u)
      << "ExternalTracks: malformed track file " << filename << " (" << size
      << " bytes, expected a multiple of " << sizeof(Record) << ").";
  std::vector<Record> records(static_cast<size_t>(size) / sizeof(Record));
  if (!records.empty()) {
    fin.seekg(0, std::ios::beg);
    fin.read(reinterpret_cast<char*>(records.data()), size);
    LOG_IF(FATAL, !fin) << "ExternalTracks: could not read " << filename;
  }
  return records;
}

void ExternalTracks::fillLeftFrame(Frame* left_frame) {
  CHECK_NOTNULL(left_frame);
  CHECK(left_frame->keypoints_.empty());
  CHECK(left_frame->landmarks_.empty());
  CHECK(left_frame->landmarks_age_.empty());
  CHECK(left_frame->scores_.empty());
  CHECK(left_frame->versors_.empty());

  const std::vector<Record> records = readFile(left_frame->timestamp_);

  // Stereo matches of this frame, by track id.
  std::unordered_map<int32_t, KeypointCV> right_keypoints;
  size_t nr_left_records = 0u;
  for (const Record& record : records) {
    if (record.cam == 1) {
      if (std::isfinite(record.x) && std::isfinite(record.y)) {
        right_keypoints[record.id] = KeypointCV(record.x, record.y);
      }
    } else if (record.cam == 0) {
      ++nr_left_records;
    }
  }

  cur_timestamp_ = left_frame->timestamp_;
  cur_track_ids_.clear();
  cur_has_right_.clear();
  cur_right_keypoints_.clear();
  cur_track_ids_.reserve(nr_left_records);
  cur_has_right_.reserve(nr_left_records);
  cur_right_keypoints_.reserve(nr_left_records);
  left_frame->keypoints_.reserve(nr_left_records);
  left_frame->landmarks_.reserve(nr_left_records);
  left_frame->landmarks_age_.reserve(nr_left_records);
  left_frame->scores_.reserve(nr_left_records);
  left_frame->versors_.reserve(nr_left_records);

  // Tracks that are not in this frame have ended: only the ones seen here are
  // kept (the front end never uses a track id again).
  std::unordered_map<int32_t, TrackState> tracks_in_frame;
  tracks_in_frame.reserve(nr_left_records);
  for (const Record& record : records) {
    if (record.cam != 0) continue;
    if (!std::isfinite(record.x) || !std::isfinite(record.y)) continue;
    if (tracks_in_frame.count(record.id) > 0u) {
      LOG_FIRST_N(WARNING, 5)
          << "ExternalTracks: track " << record.id << " appears twice in the "
          << "file of timestamp " << cur_timestamp_ << "; using the first.";
      continue;
    }

    TrackState state;
    const auto it = tracks_.find(record.id);
    if (it != tracks_.end() && it->second.age <= max_feature_age_) {
      state = it->second;
    } else {
      // A new track, or one whose landmark has reached the age limit.
      state.lmk_id = next_lmk_id_++;
      state.age = 0u;
    }
    tracks_in_frame.emplace(record.id, state);

    left_frame->keypoints_.push_back(KeypointCV(record.x, record.y));
    left_frame->landmarks_.push_back(state.lmk_id);
    left_frame->landmarks_age_.push_back(state.age);
    left_frame->scores_.push_back(0.0);

    cur_track_ids_.push_back(record.id);
    const auto right_it = right_keypoints.find(record.id);
    const bool has_right = right_it != right_keypoints.end();
    cur_has_right_.push_back(has_right);
    cur_right_keypoints_.push_back(has_right ? right_it->second
                                             : KeypointCV(0.0f, 0.0f));
  }
  tracks_.swap(tracks_in_frame);

  // Versors in the rectified left camera frame (as the tracker computes them).
  if (!left_frame->keypoints_.empty()) {
    KeypointsCV normalized;
    UndistorterRectifier::UndistortRectifyKeypoints(
        left_frame->keypoints_, &normalized, left_cam_params_, R1_,
        std::nullopt);
    CHECK_EQ(normalized.size(), left_frame->keypoints_.size());
    for (const KeypointCV& kp : normalized) {
      left_frame->versors_.push_back(
          gtsam::Vector3(kp.x, kp.y, 1.0).normalized());
    }
  }

  ++nr_frames_;
  nr_left_ += left_frame->keypoints_.size();
  LOG_IF(WARNING, left_frame->keypoints_.empty())
      << "ExternalTracks: no tracks in the frame with timestamp "
      << cur_timestamp_;
  LOG_EVERY_N(INFO, 200) << "ExternalTracks: " << nr_frames_ << " frames, "
                         << nr_left_ / nr_frames_
                         << " tracks per frame on average, "
                         << next_lmk_id_ << " landmarks so far.";
}

void ExternalTracks::updateAtKeyframe(Frame* left_frame) {
  CHECK_NOTNULL(left_frame);
  CHECK_EQ(left_frame->timestamp_, cur_timestamp_);
  CHECK_EQ(left_frame->landmarks_.size(), cur_track_ids_.size());
  CHECK_EQ(left_frame->landmarks_age_.size(), cur_track_ids_.size());
  for (size_t i = 0u; i < cur_track_ids_.size(); ++i) {
    const auto it = tracks_.find(cur_track_ids_[i]);
    CHECK(it != tracks_.end());
    if (left_frame->landmarks_[i] == -1) {
      // Rejected by the geometric verification of this keyframe: not used
      // here; from the next frame on the point is a new landmark.
      it->second.lmk_id = next_lmk_id_++;
      it->second.age = 0u;
    } else {
      // landmarks_age_ counts the keyframes that observed the landmark.
      ++left_frame->landmarks_age_[i];
      it->second.age = left_frame->landmarks_age_[i];
    }
  }
}

void ExternalTracks::stereoReconstruction(StereoFrame* stereo_frame) const {
  CHECK_NOTNULL(stereo_frame);
  Frame& left_frame = stereo_frame->left_frame_;
  Frame& right_frame = stereo_frame->right_frame_;
  CHECK_EQ(left_frame.timestamp_, cur_timestamp_)
      << "ExternalTracks: stereoReconstruction must follow fillLeftFrame of "
         "the same frame.";
  const size_t n = left_frame.keypoints_.size();
  CHECK_EQ(n, cur_track_ids_.size());
  CHECK_EQ(left_frame.versors_.size(), n);

  // The images are not used: the "rectified" images only mark the frame as
  // processed (no remapping is done).
  stereo_frame->setRectifiedImages(left_frame.img_, right_frame.img_);

  stereo_frame->left_keypoints_rectified_.clear();
  stereo_frame->right_keypoints_rectified_.clear();
  stereo_frame->keypoints_depth_.clear();
  stereo_frame->keypoints_3d_.clear();
  right_frame.keypoints_.clear();
  if (n == 0u) return;

  // Left keypoints in the rectified left image.
  KeypointsCV left_rectified;
  UndistorterRectifier::UndistortRectifyKeypoints(
      left_frame.keypoints_, &left_rectified, left_cam_params_, R1_, P1_);
  CHECK_EQ(left_rectified.size(), n);

  // Right keypoints (where the front end has a stereo match) in the rectified
  // right image.
  KeypointsCV right_given;
  std::vector<size_t> right_given_idx;
  for (size_t i = 0u; i < n; ++i) {
    if (cur_has_right_[i]) {
      right_given.push_back(cur_right_keypoints_[i]);
      right_given_idx.push_back(i);
    }
  }
  KeypointsCV right_rectified;
  if (!right_given.empty()) {
    UndistorterRectifier::UndistortRectifyKeypoints(
        right_given, &right_rectified, right_cam_params_, R2_, P2_);
    CHECK_EQ(right_rectified.size(), right_given.size());
  }

  stereo_frame->left_keypoints_rectified_.reserve(n);
  stereo_frame->right_keypoints_rectified_.reserve(n);
  for (size_t i = 0u; i < n; ++i) {
    stereo_frame->left_keypoints_rectified_.push_back(
        std::make_pair(KeypointStatus::VALID, left_rectified[i]));
    stereo_frame->right_keypoints_rectified_.push_back(std::make_pair(
        KeypointStatus::NO_RIGHT_RECT, KeypointCV(0.0f, 0.0f)));
  }
  stereo_frame->keypoints_depth_.assign(n, 0.0);
  stereo_frame->keypoints_3d_.assign(n, gtsam::Vector3::Zero());
  right_frame.keypoints_.assign(n, KeypointCV(0.0f, 0.0f));

  size_t nr_valid = 0u;
  for (size_t j = 0u; j < right_given_idx.size(); ++j) {
    const size_t i = right_given_idx[j];
    const KeypointCV& left_px = left_rectified[i];
    const KeypointCV& right_px = right_rectified[j];
    const gtsam::Vector3& versor = left_frame.versors_[i];
    // disparity = left_px.x - right_px.x; depth = fx * baseline / disparity
    const double disparity = static_cast<double>(left_px.x) - right_px.x;
    const double row_diff = std::fabs(static_cast<double>(left_px.y) - right_px.y);
    bool valid = std::isfinite(disparity) && disparity > 0.0 &&
                 row_diff <= FLAGS_external_tracks_max_row_diff &&
                 versor(2) > 1e-3;
    double depth = 0.0;
    if (valid) {
      depth = fx_b_ / disparity;
      valid = depth >= stereo_matching_params_.min_point_dist_ &&
              depth <= stereo_matching_params_.max_point_dist_;
    }
    if (!valid) {
      stereo_frame->right_keypoints_rectified_[i] =
          std::make_pair(KeypointStatus::NO_DEPTH, right_px);
      continue;
    }
    stereo_frame->right_keypoints_rectified_[i] =
        std::make_pair(KeypointStatus::VALID, right_px);
    // keypoints_depth_ is the z component, not the norm.
    stereo_frame->keypoints_depth_[i] = depth;
    stereo_frame->keypoints_3d_[i] = versor * depth / versor(2);
    right_frame.keypoints_[i] = right_given[j];
    ++nr_valid;
  }

  ++nr_stereo_calls_;
  nr_stereo_given_ += right_given.size();
  nr_stereo_valid_ += nr_valid;
  LOG_EVERY_N(INFO, 100)
      << "ExternalTracks: stereo matches per keyframe on average: "
      << nr_stereo_given_ / nr_stereo_calls_ << " given, "
      << nr_stereo_valid_ / nr_stereo_calls_ << " with a depth in ["
      << stereo_matching_params_.min_point_dist_ << ", "
      << stereo_matching_params_.max_point_dist_ << "] m.";
}

}  // namespace VIO
