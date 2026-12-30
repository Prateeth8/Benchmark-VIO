#include "dense_stereo.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/imgproc.hpp>

namespace {

// Normalized rectified coordinates (x/z, y/z) of a grid of pixels of one camera.
void ImageRays(const Eigen::Matrix3d& K_inv, const Eigen::Matrix3d& R_rect_cam, const cv::Size& size, 
    double max_ray_angle_deg, std::vector<Eigen::Vector2d>& rays){
  rays.clear();
  const double min_cos = std::cos(max_ray_angle_deg * M_PI / 180.0);
  const int nx = std::max(2, size.width / 8);
  const int ny = std::max(2, size.height / 8);
  for(int iy = 0; iy < ny; iy++){
    const double y = (size.height - 1) * static_cast<double>(iy) / (ny - 1);
    for(int ix = 0; ix < nx; ix++){
      const double x = (size.width - 1) * static_cast<double>(ix) / (nx - 1);
      const Eigen::Vector3d r = R_rect_cam * (K_inv * Eigen::Vector3d(x, y, 1.0));
      const double norm = r.norm();
      if(norm > 1e-9 && r(2) > norm * min_cos){
        rays.emplace_back(r(0) / r(2), r(1) / r(2));
      }
    }
  }
}

}  // namespace

DenseStereo::DenseStereo(CameraPtr camera, const Options& options): _camera(camera), _options(options){
  if(_options.num_disparities <= 0 || _options.num_disparities % 16 != 0){
    std::cout << "DenseStereo: num_disparities has to be a positive multiple of 16, using 64" << std::endl;
    _options.num_disparities = 64;
  }
  if(_options.block_size < 1 || _options.block_size % 2 == 0){
    std::cout << "DenseStereo: block_size has to be odd, using 5" << std::endl;
    _options.block_size = 5;
  }
}

bool DenseStereo::Setup(const cv::Size& size_left, const cv::Size& size_right){
  _setup_done = true;
  _usable = false;
  _size_left = size_left;
  _size_right = size_right;
  if(!_camera || !_camera->GeneralStereo()){
    std::cout << "DenseStereo: needs a general stereo pair (camera file: stereo_model 1); not used" << std::endl;
    return false;
  }

  _K0 << _camera->Fx(), 0.0, _camera->Cx(), 0.0, _camera->Fy(), _camera->Cy(), 0.0, 0.0, 1.0;
  _K0_inv = _K0.inverse();
  const Eigen::Matrix3d K1 = _camera->RightCameraMatrix();
  const Eigen::Matrix3d K1_inv = K1.inverse();
  const Eigen::Matrix3d R01 = _camera->StereoRotation();
  const Eigen::Vector3d t01 = _camera->StereoTranslation();
  _baseline = t01.norm();
  if(_baseline < 1e-6){
    std::cout << "DenseStereo: the two cameras have no baseline; not used" << std::endl;
    return false;
  }

  // Rectified frame (in cam0 coordinates): x along the baseline from cam0 to cam1, z the mean optical axis made
  // perpendicular to it.
  const Eigen::Vector3d e1 = t01 / _baseline;
  const Eigen::Vector3d z_mean = Eigen::Vector3d(0.0, 0.0, 1.0) + R01.col(2);
  Eigen::Vector3d e3 = z_mean - z_mean.dot(e1) * e1;
  if(e3.norm() < 1e-6){
    std::cout << "DenseStereo: the cameras look along the baseline, cannot rectify; not used" << std::endl;
    return false;
  }
  e3.normalize();
  const Eigen::Vector3d e2 = e3.cross(e1);
  _R_r0.row(0) = e1.transpose();
  _R_r0.row(1) = e2.transpose();
  _R_r0.row(2) = e3.transpose();
  _R_r1 = _R_r0 * R01;

  // The view both cameras share, in normalized rectified coordinates.
  std::vector<Eigen::Vector2d> rays[2];
  ImageRays(_K0_inv, _R_r0, size_left, _options.max_ray_angle_deg, rays[0]);
  ImageRays(K1_inv, _R_r1, size_right, _options.max_ray_angle_deg, rays[1]);
  if(rays[0].empty() || rays[1].empty()){
    std::cout << "DenseStereo: a camera does not look towards the shared view; not used" << std::endl;
    return false;
  }
  // along the baseline: the range both cameras cover
  double x_lo = -std::numeric_limits<double>::max(), x_hi = std::numeric_limits<double>::max();
  for(int c = 0; c < 2; c++){
    double lo = std::numeric_limits<double>::max(), hi = -std::numeric_limits<double>::max();
    for(const Eigen::Vector2d& n : rays[c]){
      lo = std::min(lo, n(0));
      hi = std::max(hi, n(0));
    }
    x_lo = std::max(x_lo, lo);
    x_hi = std::min(x_hi, hi);
  }
  // across the baseline: what both see inside that range
  double y_lo = -_options.max_tan, y_hi = _options.max_tan;
  bool shared = x_hi > x_lo;
  for(int c = 0; c < 2 && shared; c++){
    double lo = std::numeric_limits<double>::max(), hi = -std::numeric_limits<double>::max();
    for(const Eigen::Vector2d& n : rays[c]){
      if(n(0) < x_lo || n(0) > x_hi) continue;
      lo = std::min(lo, n(1));
      hi = std::max(hi, n(1));
    }
    if(hi < lo) shared = false;
    y_lo = std::max(y_lo, lo);
    y_hi = std::min(y_hi, hi);
  }
  if(!shared || y_hi <= y_lo){
    std::cout << "DenseStereo: the cameras share no field of view; not used" << std::endl;
    return false;
  }

  _f = _options.focal_scale * _camera->Fx();
  const int pad = _options.num_disparities;  // SGBM cannot match the first columns
  _cx = pad - x_lo * _f;
  _cy = -y_lo * _f;
  _width = static_cast<int>(std::ceil((x_hi - x_lo) * _f)) + pad;
  _height = static_cast<int>(std::ceil((y_hi - y_lo) * _f));
  if(_width - pad < 16 || _height < 16 || _width > 8192 || _height > 8192){
    std::cout << "DenseStereo: the cameras share (almost) no field of view; not used" << std::endl;
    return false;
  }

  BuildMap(_K0, _R_r0, size_left, _map_x[0], _map_y[0], _inside[0]);
  BuildMap(K1, _R_r1, size_right, _map_x[1], _map_y[1], _inside[1]);

  const int block = _options.block_size;
  _sgbm = cv::StereoSGBM::create(0, _options.num_disparities, block, 8 * block * block, 32 * block * block, 
      _options.disp12_max_diff, 0, _options.uniqueness_ratio, _options.speckle_window, _options.speckle_range, 
      cv::StereoSGBM::MODE_SGBM_3WAY);

  _usable = true;
  std::cout << "DenseStereo: rectified " << _width << " x " << _height << " px, focal " << _f << " px, baseline " 
            << 100.0 * _baseline << " cm, depth from " << _f * _baseline / _options.num_disparities << " m" << std::endl;
  return true;
}

void DenseStereo::BuildMap(const Eigen::Matrix3d& K, const Eigen::Matrix3d& R_rect_cam, const cv::Size& size, 
    cv::Mat& map_x, cv::Mat& map_y, cv::Mat& inside) const{
  map_x = cv::Mat(_height, _width, CV_32F, cv::Scalar(-1.0));
  map_y = cv::Mat(_height, _width, CV_32F, cv::Scalar(-1.0));
  cv::Mat valid = cv::Mat::zeros(_height, _width, CV_8U);
  const Eigen::Matrix3d R_cam_rect = R_rect_cam.transpose();
  for(int v = 0; v < _height; v++){
    float* row_x = map_x.ptr<float>(v);
    float* row_y = map_y.ptr<float>(v);
    unsigned char* row_valid = valid.ptr<unsigned char>(v);
    for(int u = 0; u < _width; u++){
      const Eigen::Vector3d ray = R_cam_rect * Eigen::Vector3d((u - _cx) / _f, (v - _cy) / _f, 1.0);
      if(ray(2) <= 1e-6) continue;  // behind the camera
      const double x = K(0, 0) * ray(0) / ray(2) + K(0, 2);
      const double y = K(1, 1) * ray(1) / ray(2) + K(1, 2);
      if(x < 0.0 || x > size.width - 1 || y < 0.0 || y > size.height - 1) continue;
      row_x[u] = static_cast<float>(x);
      row_y[u] = static_cast<float>(y);
      row_valid[u] = 255;
    }
  }
  // disparities next to the image edge are extrapolated: shrink by the matching block
  const int k = 2 * _options.block_size + 1;
  cv::erode(valid, inside, cv::Mat::ones(k, k, CV_8U), cv::Point(-1, -1), 1, cv::BORDER_CONSTANT, cv::Scalar(0));
}

bool DenseStereo::Compute(const cv::Mat& image_left, const cv::Mat& image_right){
  _has_disparity = false;
  if(image_left.empty() || image_right.empty() || image_left.type() != CV_8UC1 || image_right.type() != CV_8UC1){
    return false;
  }
  if(!_setup_done) Setup(image_left.size(), image_right.size());
  if(!_usable || image_left.size() != _size_left || image_right.size() != _size_right) return false;

  cv::Mat left, right, disparity16;
  cv::remap(image_left, left, _map_x[0], _map_y[0], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0));
  cv::remap(image_right, right, _map_x[1], _map_y[1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0));
  _sgbm->compute(left, right, disparity16);
  disparity16.convertTo(_disparity, CV_32F, 1.0 / 16.0);
  _has_disparity = true;
  return true;
}

bool DenseStereo::Lookup(const Eigen::Vector2d& keypoint_left, double& depth) const{
  if(!_has_disparity) return false;
  const Eigen::Vector3d r = _R_r0 * (_K0_inv * Eigen::Vector3d(keypoint_left(0), keypoint_left(1), 1.0));
  if(r(2) <= 1e-6) return false;
  const double xn = r(0) / r(2), yn = r(1) / r(2);
  const double u = _f * xn + _cx;
  const double v = _f * yn + _cy;
  const int ui = static_cast<int>(std::lround(u));
  const int vi = static_cast<int>(std::lround(v));
  if(ui < 1 || ui >= _width - 1 || vi < 1 || vi >= _height - 1) return false;

  // 3x3 patch around the keypoint: all valid and consistent
  float lo = std::numeric_limits<float>::max(), hi = -std::numeric_limits<float>::max();
  for(int dv = -1; dv <= 1; dv++){
    const float* row = _disparity.ptr<float>(vi + dv);
    for(int du = -1; du <= 1; du++){
      lo = std::min(lo, row[ui + du]);
      hi = std::max(hi, row[ui + du]);
    }
  }
  const double d = _disparity.at<float>(vi, ui);
  if(lo < 0.0f || hi - lo > _options.neighbourhood_tol || d < _options.min_disparity) return false;

  // both ends of the match well inside their images
  const int ur = static_cast<int>(std::lround(u - d));
  if(ur < 0 || ur >= _width) return false;
  if(_inside[0].at<unsigned char>(vi, ui) == 0 || _inside[1].at<unsigned char>(vi, ur) == 0) return false;

  // the point in the rectified frame, then its depth along the optical axis of cam0
  const double z_rect = _f * _baseline / d;
  const Eigen::Vector3d point_cam0 = _R_r0.transpose() * Eigen::Vector3d(xn * z_rect, yn * z_rect, z_rect);
  depth = point_cam0(2);
  return depth > _camera->DepthLowerThr() && depth < _camera->DepthUpperThr();
}
