/*
 * Kosha front end for ov_maplab: feature tracks computed outside of OpenVINS
 * (DISK keypoints, LightGlue matching, MAGSAC++ verification; see
 * kosha/kosha_ovmaplab/frontend.py) are read from a file and take the place
 * of the KLT / ORB tracker of ov_core.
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

#ifndef OV_MAPLAB_KOSHA_EXTERNAL_TRACKS_H
#define OV_MAPLAB_KOSHA_EXTERNAL_TRACKS_H

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <Eigen/Eigen>
#include <opencv2/core.hpp>

#include "cam/CamBase.h"
#include "core/VioManager.h"
#include "core/VioManagerOptions.h"
#include "feat/FeatureDatabase.h"
#include "init/InertialInitializer.h"
#include "state/Propagator.h"
#include "state/State.h"
#include "track/TrackBase.h"
#include "update/UpdaterZeroVelocity.h"
#include "utils/print.h"
#include "utils/sensor_data.h"

namespace ov_maplab_kosha {

/**
 * @brief Feature tracks of a whole sequence, as written by kosha_ovmaplab/tracks_io.py.
 *
 * File layout (little endian):
 *   char[8]  "KTRACKS1"
 *   uint32   number of cameras C
 *   uint32   reserved (0)
 *   per frame:
 *     int64  timestamp [ns]
 *     per camera (C times):
 *       uint32 number of observations N
 *       N times { uint64 track id, float32 u, float32 v }   (pixels, raw image)
 *
 * One track id denotes one landmark, in every camera and every frame.
 */
class TrackFile {
public:
  struct Observation {
    uint64_t id;
    float u;
    float v;
  };

  struct Frame {
    int64_t t_ns = 0;
    std::vector<std::vector<Observation>> cams;
  };

  explicit TrackFile(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open())
      throw std::runtime_error("cannot open track file " + path);

    char magic[8];
    uint32_t reserved = 0;
    in.read(magic, 8);
    in.read(reinterpret_cast<char *>(&num_cams_), sizeof(uint32_t));
    in.read(reinterpret_cast<char *>(&reserved), sizeof(uint32_t));
    if (!in || std::memcmp(magic, "KTRACKS1", 8) != 0 || num_cams_ == 0 || num_cams_ > 16)
      throw std::runtime_error(path + " is not a KTRACKS1 track file");

    static_assert(sizeof(Observation) == 16, "Observation must be 16 bytes (uint64, float, float)");
    while (true) {
      Frame frame;
      in.read(reinterpret_cast<char *>(&frame.t_ns), sizeof(int64_t));
      if (in.gcount() == 0)
        break; // clean end of file
      if (!in)
        throw std::runtime_error(path + ": truncated frame header");
      frame.cams.resize(num_cams_);
      for (uint32_t c = 0; c < num_cams_; c++) {
        uint32_t n = 0;
        in.read(reinterpret_cast<char *>(&n), sizeof(uint32_t));
        if (!in || n > 1000000)
          throw std::runtime_error(path + ": truncated or corrupt frame");
        frame.cams[c].resize(n);
        if (n > 0)
          in.read(reinterpret_cast<char *>(frame.cams[c].data()), (std::streamsize)n * sizeof(Observation));
        if (!in)
          throw std::runtime_error(path + ": truncated frame");
        num_observations_ += n;
      }
      if (!frames_.empty() && frame.t_ns <= frames_.back().t_ns)
        throw std::runtime_error(path + ": frame timestamps are not increasing");
      frames_.push_back(std::move(frame));
    }
    if (frames_.empty())
      throw std::runtime_error(path + " holds no frames");
  }

  size_t num_cams() const { return num_cams_; }
  size_t num_observations() const { return num_observations_; }
  const std::vector<Frame> &frames() const { return frames_; }

  /// Frame closest to `t_ns`, or nullptr if none lies within `tol_ns`.
  const Frame *find(int64_t t_ns, int64_t tol_ns) const {
    size_t lo = 0, hi = frames_.size();
    while (lo < hi) { // first frame with timestamp >= t_ns
      size_t mid = (lo + hi) / 2;
      if (frames_[mid].t_ns < t_ns)
        lo = mid + 1;
      else
        hi = mid;
    }
    const Frame *best = nullptr;
    int64_t best_d = tol_ns + 1;
    for (size_t k = (lo > 0 ? lo - 1 : 0); k < frames_.size() && k <= lo; k++) {
      int64_t d = std::llabs(frames_[k].t_ns - t_ns);
      if (d < best_d) {
        best_d = d;
        best = &frames_[k];
      }
    }
    return best;
  }

private:
  uint32_t num_cams_ = 0;
  size_t num_observations_ = 0;
  std::vector<Frame> frames_;
};

/**
 * @brief Tracker that takes its observations from a TrackFile.
 *
 * The images of the camera message are not looked at: the observations of the
 * frame with the message's timestamp go into the feature database, with the
 * normalized coordinates computed from the camera model of the estimator (so
 * online calibration of the intrinsics keeps working as with the KLT tracker).
 */
class TrackExternal : public ov_core::TrackBase {
public:
  /**
   * @param cameras    camera models of the estimator
   * @param numaruco   highest aruco id (track ids start above the aruco ids)
   * @param tracks     tracks of the sequence
   * @param t_base_ns  message time [s] = (file time [ns] - t_base_ns) * 1e-9
   */
  TrackExternal(std::unordered_map<size_t, std::shared_ptr<ov_core::CamBase>> cameras, int numaruco, std::shared_ptr<TrackFile> tracks,
                int64_t t_base_ns)
      : ov_core::TrackBase(cameras, 0, numaruco, false, ov_core::TrackBase::HistogramMethod::NONE), tracks_(std::move(tracks)),
        t_base_ns_(t_base_ns), id_offset_(currid) {}

  void feed_new_camera(const ov_core::CameraData &message) override {
    const int64_t t_ns = t_base_ns_ + (int64_t)std::llround(message.timestamp * 1e9);
    const TrackFile::Frame *frame = tracks_->find(t_ns, 1000000); // 1 ms
    if (frame == nullptr) {
      num_missing_++;
      PRINT_WARNING(YELLOW "[kosha]: no tracks for the image at %.6f (frame skipped by the front end?)\n" RESET, message.timestamp);
    }

    for (size_t i = 0; i < message.sensor_ids.size(); i++) {
      const size_t cam_id = (size_t)message.sensor_ids.at(i);
      std::vector<cv::KeyPoint> pts;
      std::vector<size_t> ids;
      if (frame != nullptr && cam_id < frame->cams.size() && camera_calib.find(cam_id) != camera_calib.end()) {
        const auto &obs = frame->cams[cam_id];
        pts.reserve(obs.size());
        ids.reserve(obs.size());
        for (const auto &o : obs) {
          const size_t id = (size_t)o.id + id_offset_;
          cv::KeyPoint kpt;
          kpt.pt.x = o.u;
          kpt.pt.y = o.v;
          const cv::Point2f npt = camera_calib.at(cam_id)->undistort_cv(kpt.pt);
          if (!std::isfinite(npt.x) || !std::isfinite(npt.y))
            continue;
          // NOTE: the estimator compares these timestamps with ==, so the
          // NOTE: observation must carry the time of the message itself
          database->update_feature(id, message.timestamp, cam_id, kpt.pt.x, kpt.pt.y, npt.x, npt.y);
          pts.push_back(kpt);
          ids.push_back(id);
        }
        num_fed_ += pts.size();
      }

      // What the visualization and the active-track triangulation read
      std::lock_guard<std::mutex> lckv(mtx_last_vars);
      const bool have_image = i < message.images.size() && !message.images.at(i).empty();
      if (have_image) {
        img_last[cam_id] = message.images.at(i);
        img_mask_last[cam_id] = (i < message.masks.size() && !message.masks.at(i).empty())
                                    ? message.masks.at(i)
                                    : cv::Mat::zeros(message.images.at(i).size(), CV_8UC1);
      }
      pts_last[cam_id] = pts;
      ids_last[cam_id] = ids;
    }
    num_frames_++;
  }

  size_t frames_fed() const { return num_frames_; }
  size_t frames_without_tracks() const { return num_missing_; }
  size_t observations_fed() const { return num_fed_; }

private:
  std::shared_ptr<TrackFile> tracks_;
  int64_t t_base_ns_;
  size_t id_offset_;
  size_t num_frames_ = 0;
  size_t num_missing_ = 0;
  size_t num_fed_ = 0;
};

/**
 * @brief The OpenVINS estimator with its feature tracker replaced by TrackExternal.
 *
 * Everything else (initialization, propagation, MSCKF / SLAM updates,
 * zero-velocity updates, online calibration) is the unchanged VioManager.
 */
class VioManagerExternal : public ov_msckf::VioManager {
public:
  VioManagerExternal(ov_msckf::VioManagerOptions &params_, std::shared_ptr<TrackFile> tracks, int64_t t_base_ns)
      : ov_msckf::VioManager(params_) {
    if ((int)tracks->num_cams() < state->_options.num_cameras) {
      PRINT_ERROR(RED "[kosha]: the track file has %zu cameras, the estimator is configured for %d\n" RESET, tracks->num_cams(),
                  state->_options.num_cameras);
      std::exit(EXIT_FAILURE);
    }
    tracker_ = std::make_shared<TrackExternal>(state->_cam_intrinsics_cameras, state->_options.max_aruco_features, tracks, t_base_ns);
    trackFEATS = tracker_;
    // The initializer and the zero-velocity updater hold the feature database
    // of the tracker, so they are rebuilt (as VioManager does for TrackSIM)
    initializer = std::make_shared<ov_init::InertialInitializer>(params.init_options, trackFEATS->get_feature_database());
    if (params.try_zupt) {
      updaterZUPT = std::make_shared<ov_msckf::UpdaterZeroVelocity>(params.zupt_options, params.imu_noises,
                                                                    trackFEATS->get_feature_database(), propagator, params.gravity_mag,
                                                                    params.zupt_max_velocity, params.zupt_noise_multiplier,
                                                                    params.zupt_max_disparity);
    }
    PRINT_INFO("[kosha]: tracker replaced by external tracks (%zu frames, %zu observations)\n", tracks->frames().size(),
               tracks->num_observations());
  }

  std::shared_ptr<TrackExternal> tracker() { return tracker_; }

  /// True if the last camera message ended in a zero-velocity update
  bool last_update_was_zupt() const { return did_zupt_update; }

private:
  std::shared_ptr<TrackExternal> tracker_;
};

} // namespace ov_maplab_kosha

#endif // OV_MAPLAB_KOSHA_EXTERNAL_TRACKS_H
