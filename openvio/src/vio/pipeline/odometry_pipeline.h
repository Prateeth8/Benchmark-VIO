// SPDX-License-Identifier: MIT
/**
 * @file      odometry_pipeline.h
 * @brief     Runs the odometry over a dataset: reading, IMU and image order, trajectory output and callbacks.
 * @author    Seungwon Choi
 * @email     csw3575@snu.ac.kr
 * @date      2026-10-05
 * @copyright Copyright (c) 2026 Seungwon Choi. All rights reserved.
 *
 * @par License
 * This project is released under the MIT License.
 *
 * Dataset folder: images/ (or panocam/) with PNG images sorted by name, cam_timestamps.txt (one time per image) and
 * imu_data.csv (header line, then timestamp, ax, ay, az, gx, gy, gz). Like a live system, an image is processed once
 * the IMU has passed its capture time. Output: one TUM line per processed image (time x y z qx qy qz qw of the IMU
 * pose at the sensor-0 exposure).
 *
 * External front end (SetTracksPath): the features of every image are read from DIR/<image name>.bin instead of being
 * tracked by optical flow. A track file holds little-endian records of int32 track id, int32 camera (0, or 1 for the
 * second camera of a stereo rig), float32 x, float32 y [px]; one id is one point across images and cameras. The
 * camera-1 images are not read then.
 */

#pragma once

#include "vio/odometry/visual_inertial_odometry.h"
#include "vio/scene/keyframe.h"

#include <opencv2/core.hpp>

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace vio {

class OdometryPipeline {
 public:
  enum CallbackType {
    kInitializedCallback,  // The estimator was initialized with the current image
    kFrameCallback,        // An image was processed (odometry().report(), image())
    kKeyframeCallback,     // The oldest clone left the window with its final estimate (keyframe())
  };

  /**
   * @param options Odometry options
   * @param dataset_path Dataset folder
   * @param output_path Trajectory file (TUM format); empty: none
   */
  OdometryPipeline(const VisualInertialOdometryOptions& options, const std::string& dataset_path,
                   const std::string& output_path);

  void AddCallback(CallbackType type, std::function<void()> callback);

  // External front end: directory with one track file per image (empty: the feature tracker tracks)
  void SetTracksPath(const std::string& tracks_path) { tracks_path_ = tracks_path; }
  // Process only the first images of the dataset (0: all)
  void SetMaxImages(int max_images) { max_images_ = max_images; }
  // CSV file with one line per image that has a state: counts, position, velocity, biases, time offset (empty: none)
  void SetFramesPath(const std::string& frames_path) { frames_path_ = frames_path; }
  // PLY file with the map at the end of the run: the last position of every track the estimator triangulated and used
  // (window update) or holds as a landmark, colored with the image intensity at its last pixel (empty: none)
  void SetMapPath(const std::string& map_path) { map_path_ = map_path; }

  /**
   * @brief Process the whole dataset (or until Stop())
   * @return false if the dataset cannot be read, the estimator stopped or it never initialized
   */
  bool Run();

  // Ask Run() to stop after the current image (e.g. from a callback)
  void Stop() { stop_ = true; }

  // Valid inside the callbacks
  const VisualInertialOdometry& odometry() const { return *odometry_; }
  const cv::Mat& image() const { return image_; }
  const Keyframe& keyframe() const { return *odometry_->estimator().marginalized_keyframe(); }

 private:
  void Callback(CallbackType type) const;

  VisualInertialOdometryOptions options_;
  std::string dataset_path_;
  std::string output_path_;
  std::string tracks_path_;
  std::string frames_path_;
  std::string map_path_;
  int max_images_ = 0;
  std::map<CallbackType, std::vector<std::function<void()>>> callbacks_;
  std::unique_ptr<VisualInertialOdometry> odometry_;
  cv::Mat image_;
  bool stop_ = false;
};

}  // namespace vio
