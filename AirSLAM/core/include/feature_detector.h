#ifndef FEATURE_DETECTOR_H_
#define FEATURE_DETECTOR_H_

#include <memory>
#include <vector>
#include <Eigen/Core>
#include <opencv2/opencv.hpp>

#include "build_options.h"
#include "super_point.h"
#include "plnet.h"
#include "read_configs.h"

class KorniaFrontend;

class FeatureDetector{
public:
  FeatureDetector(const PLNetConfig& plnet_config);

  // Stereo pairs are processed in two threads. The functions for one image use session 0 of the networks by default,
  // calls with the sessions 0 and 1 can run at the same time.
  bool Detect(cv::Mat& image, Eigen::Matrix<float, 259, Eigen::Dynamic> &features, int session = 0);
  bool Detect(cv::Mat& image, Eigen::Matrix<float, 259, Eigen::Dynamic> &features, std::vector<Eigen::Vector4d>& lines);
  bool Detect(cv::Mat& image, Eigen::Matrix<float, 259, Eigen::Dynamic> &features, std::vector<Eigen::Vector4d>& lines, Eigen::Matrix<float, 259, Eigen::Dynamic>& junctions);

  bool Detect(cv::Mat& image_left, cv::Mat& image_right, Eigen::Matrix<float, 259, Eigen::Dynamic> & left_features, 
      Eigen::Matrix<float, 259, Eigen::Dynamic> & right_features);

  bool Detect(cv::Mat& image_left, cv::Mat& image_right, Eigen::Matrix<float, 259, Eigen::Dynamic> & left_features, 
      Eigen::Matrix<float, 259, Eigen::Dynamic> & right_features, std::vector<Eigen::Vector4d>& left_lines, 
      std::vector<Eigen::Vector4d>& right_lines);

  bool Detect(cv::Mat& image_left, cv::Mat& image_right, Eigen::Matrix<float, 259, Eigen::Dynamic> & left_features, 
      Eigen::Matrix<float, 259, Eigen::Dynamic> & right_features, std::vector<Eigen::Vector4d>& left_lines, 
      std::vector<Eigen::Vector4d>& right_lines, Eigen::Matrix<float, 259, Eigen::Dynamic>& junctions);

  // true: keyframes use PLNet (points, lines, junctions); false: SuperPoint (points only)
  bool UsePLNet() const { return _use_plnet; }

private:
  // DISK keypoints (kornia) after the image preprocessing; with lines != nullptr also line segments
  bool DetectKornia(cv::Mat& image, Eigen::Matrix<float, 259, Eigen::Dynamic> &features,
      std::vector<Eigen::Vector4d>* lines);

  // Detects points (and, with PLNet, lines and junctions) on one image with the keyframe detector.
  bool DetectKeyframeFeatures(cv::Mat& image, Eigen::Matrix<float, 259, Eigen::Dynamic> &features,
      std::vector<Eigen::Vector4d>& lines, Eigen::Matrix<float, 259, Eigen::Dynamic>* junctions, int session);

  PLNetConfig _plnet_config;
  bool _use_plnet;
  bool _use_superpoint;  // normal frames
  bool _points_from_superpoint = false;  // plnet.native_points with PLNet: keyframe keypoints from SuperPoint
  // DISK from kornia (frontend.type: disk_lightglue): used for every frame when set
  std::shared_ptr<KorniaFrontend> _kornia;
#if AIRSLAM_WITH_TENSORRT
  SuperPointPtr _superpoint;
#if AIRSLAM_PLNET_SUPPORTED
  PLNetPtr _plnet;
#endif
#endif
};

typedef std::shared_ptr<FeatureDetector> FeatureDetectorPtr;

#endif  // FEATURE_DETECTOR_H_ 
