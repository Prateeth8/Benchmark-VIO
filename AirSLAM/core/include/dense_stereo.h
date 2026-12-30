#ifndef DENSE_STEREO_H_
#define DENSE_STEREO_H_

#include <memory>

#include <Eigen/Core>
#include <opencv2/core/core.hpp>
#include <opencv2/calib3d.hpp>

#include "camera.h"

// Stereo depth with a standard dense matcher, for a general stereo pair (camera.h, stereo_model 1). Port of
// kosha_vio/stereo.py of Basalt-VIO-Kosha:
//
//   cam0, cam1 -> rectify the part of the view both cameras share (epipolar lines become image rows)
//              -> semi-global block matching (OpenCV StereoSGBM) -> disparity map
//   cam0 keypoint -> rectified pixel -> disparity d -> depth = focal * baseline / d
//
// It gives a depth to any cam0 keypoint in the shared view, where the sparse LightGlue stereo matches find only a
// few. On pairs with diverging cameras (Aria: 75 degrees apart) the shared view is a narrow strip; only that strip
// is rectified and matched.
class DenseStereo{
public:
  struct Options{
    // rectified images
    double focal_scale = 1.25;        // rectified focal length / cam0 focal length
    double max_tan = 1.2;             // half field of view across the baseline (50 deg)
    double max_ray_angle_deg = 75.0;  // image rays farther off the rectified axis are ignored
    // StereoSGBM
    int num_disparities = 64;         // multiple of 16
    int block_size = 5;
    int uniqueness_ratio = 10;
    int speckle_window = 60;
    int speckle_range = 2;
    int disp12_max_diff = 1;
    // per keypoint
    double min_disparity = 0.75;      // smaller = too far for a useful depth
    double neighbourhood_tol = 1.0;   // disparity spread allowed in the 3x3 patch around the keypoint
  };

  DenseStereo(CameraPtr camera, const Options& options);

  // Disparity map of an image pair (8-bit gray, as they come from the cameras, undistorted). The rectification is
  // set up with the first pair. false: no disparity map (the cameras share no view, or bad images).
  bool Compute(const cv::Mat& image_left, const cv::Mat& image_right);

  // Depth [m] along the optical axis of cam0 of a cam0 pixel, from the last disparity map.
  bool Lookup(const Eigen::Vector2d& keypoint_left, double& depth) const;

private:
  bool Setup(const cv::Size& size_left, const cv::Size& size_right);
  // rectified pixel -> pixel of the camera image, (-1, -1) outside
  void BuildMap(const Eigen::Matrix3d& K, const Eigen::Matrix3d& R_rect_cam, const cv::Size& size, 
      cv::Mat& map_x, cv::Mat& map_y, cv::Mat& inside) const;

  CameraPtr _camera;
  Options _options;
  bool _setup_done = false;
  bool _usable = false;
  bool _has_disparity = false;

  double _baseline = 0.0;
  Eigen::Matrix3d _K0 = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d _K0_inv = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d _R_r0 = Eigen::Matrix3d::Identity();  // cam0 -> rectified
  Eigen::Matrix3d _R_r1 = Eigen::Matrix3d::Identity();  // cam1 -> rectified
  double _f = 0.0, _cx = 0.0, _cy = 0.0;                // rectified camera
  int _width = 0, _height = 0;
  cv::Size _size_left, _size_right;

  cv::Mat _map_x[2], _map_y[2];   // CV_32F
  cv::Mat _inside[2];             // CV_8U: rectified pixels with image content, shrunk by the matching block
  cv::Ptr<cv::StereoSGBM> _sgbm;
  cv::Mat _disparity;             // CV_32F, negative: no match
};

typedef std::shared_ptr<DenseStereo> DenseStereoPtr;

#endif  // DENSE_STEREO_H_
