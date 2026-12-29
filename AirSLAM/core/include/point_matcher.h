#ifndef POINT_MATCHING_H_
#define POINT_MATCHING_H_

#include <memory>
#include <vector>
#include <Eigen/Core>
#include <opencv2/opencv.hpp>

#include "build_options.h"
#include "super_glue.h"
#include "light_glue.h"
#include "read_configs.h"

class KorniaFrontend;

class PointMatcher{
public:
  PointMatcher(const PointMatcherConfig& _config);

  void NormalizeKeypoints(const Eigen::Matrix<float, 259, Eigen::Dynamic> &features, 
      Eigen::Matrix<float, 259, Eigen::Dynamic>& normalized_features, 
      int width, int height, float scale);

  int MatchingPoints(const Eigen::Matrix<float, 259, Eigen::Dynamic>& features0, 
      const Eigen::Matrix<float, 259, Eigen::Dynamic>& features1, 
      std::vector<cv::DMatch>& matches,  bool outlier_rejection=false, int session = 0);

  // true: MatchingPoints with the sessions 0 and 1 can run at the same time in two threads
  bool ParallelSessions() const { return _config.matcher == 0; }

  // Intrinsics of the (undistorted) images. With them the outlier rejection of the kornia matcher (matcher 2) fits
  // an essential matrix with MAGSAC++; without them a fundamental matrix.
  void SetCameraMatrix(double fx, double fy, double cx, double cy);

private:
  // matcher 2: LightGlue (kornia) and, with outlier_rejection, MAGSAC++
  int MatchingPointsKornia(const Eigen::Matrix<float, 259, Eigen::Dynamic>& features0, 
      const Eigen::Matrix<float, 259, Eigen::Dynamic>& features1, 
      std::vector<cv::DMatch>& matches, bool outlier_rejection);

  PointMatcherConfig _config;
  std::shared_ptr<KorniaFrontend> _kornia;
  cv::Mat _camera_matrix;  // empty: unknown
#if AIRSLAM_WITH_TENSORRT
  SuperPointLightGluePtr _lightglue;
  SuperGluePtr _superglue;
#endif
};


typedef std::shared_ptr<PointMatcher> PointMatcherPtr;

#endif  // POINT_MATCHING_H_ 
