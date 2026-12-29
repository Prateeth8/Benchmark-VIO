#include "point_matcher.h"

#include <opencv2/opencv.hpp>
#include <opencv2/core/version.hpp>

#include "stage_times.h"
#if AIRSLAM_WITH_KORNIA
#include "kornia_frontend.h"
#endif

// MAGSAC++ is part of OpenCV since 4.5 (cv::USAC_MAGSAC)
#define AIRSLAM_HAVE_MAGSAC (CV_VERSION_MAJOR > 4 || (CV_VERSION_MAJOR == 4 && CV_VERSION_MINOR >= 5))


PointMatcher::PointMatcher(const PointMatcherConfig& config) : _config(config){
  if(_config.matcher == 2){ // LightGlue for DISK features from kornia
#if AIRSLAM_WITH_KORNIA && AIRSLAM_HAVE_MAGSAC
    _kornia = KorniaFrontend::Get(_config.kornia);
    std::cout << "Point matcher: LightGlue (kornia, DISK), outlier rejection MAGSAC++ with " 
              << _config.kornia.magsac_px_threshold << " px" << std::endl;
    return;
#elif AIRSLAM_WITH_KORNIA
    std::cout << "Error: the kornia matcher rejects outliers with MAGSAC++, which needs OpenCV >= 4.5 (found " 
              << CV_VERSION << ")." << std::endl;
    exit(1);
#else
    std::cout << "Error: point_matcher.matcher = 2 (kornia), but this build has no kornia front end "
              << "(configure with -DAIRSLAM_WITH_KORNIA=ON)." << std::endl;
    exit(1);
#endif
  }

#if !AIRSLAM_WITH_TENSORRT
  std::cout << "Error: this build has no TensorRT networks (AIRSLAM_WITH_TENSORRT=OFF). "
            << "Set frontend.type to disk_lightglue in the config." << std::endl;
  exit(1);
#else
  if(_config.matcher == 0){ // lightglue
    _config.dla_core = -1;
    _config.input_tensor_names.push_back("keypoints_0");
    _config.input_tensor_names.push_back("keypoints_1");
    _config.input_tensor_names.push_back("descriptors_0");
    _config.input_tensor_names.push_back("descriptors_1");
    _config.output_tensor_names.push_back("scores");

    _lightglue = std::shared_ptr<SuperPointLightGlue>(new SuperPointLightGlue(_config));
    if (!_lightglue->build()){
      std::cout << "Erron lightglue building" << std::endl;
    }
  }else if(_config.matcher == 1){
    _config.dla_core = -1;
    _config.input_tensor_names.push_back("keypoints_0");
    _config.input_tensor_names.push_back("scores_0");
    _config.input_tensor_names.push_back("descriptors_0");
    _config.input_tensor_names.push_back("keypoints_1");
    _config.input_tensor_names.push_back("scores_1");
    _config.input_tensor_names.push_back("descriptors_1");
    _config.output_tensor_names.push_back("scores");

    _superglue = std::shared_ptr<SuperGlue>(new SuperGlue(_config));
    if (!_superglue->build()){
      std::cout << "Erron superglue building" << std::endl;
    }
  }else{
    std::cout << "Plese select the point matcher! (0 for lightglue and 1 for superglue)" << std::endl;
    exit(0);
  }
#endif  // AIRSLAM_WITH_TENSORRT
}

void PointMatcher::SetCameraMatrix(double fx, double fy, double cx, double cy){
  _camera_matrix = (cv::Mat_<double>(3, 3) << fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0);
}

int PointMatcher::MatchingPointsKornia(const Eigen::Matrix<float, 259, Eigen::Dynamic>& features0,
    const Eigen::Matrix<float, 259, Eigen::Dynamic>& features1, std::vector<cv::DMatch>& matches, 
    bool outlier_rejection){
  matches.clear();
#if AIRSLAM_WITH_KORNIA && AIRSLAM_HAVE_MAGSAC
  // LightGlue normalizes the keypoints itself: they are passed in pixels
  std::vector<std::pair<int, int>> pairs;
  std::vector<float> scores;
  if(!_kornia->Match(features0, features1, _config.image_width, _config.image_height, pairs, scores)){
    return 0;
  }
  matches.reserve(pairs.size());
  for(size_t i = 0; i < pairs.size(); i++){
    matches.emplace_back(pairs[i].first, pairs[i].second, 1.0f - scores[i]);
  }
  GlobalStageTimes().Count("lightglue_matches", static_cast<long>(matches.size()));
  if(!outlier_rejection) return matches.size();

  // MAGSAC++. With too few matches for a reliable model all of them are kept: the pose optimization that follows 
  // has its own outlier test.
  const KorniaFrontendConfig& kc = _config.kornia;
  if(static_cast<int>(matches.size()) < std::max(kc.magsac_min_matches, 8)) return matches.size();

  std::vector<cv::Point2f> points0, points1;
  points0.reserve(matches.size());
  points1.reserve(matches.size());
  for(const cv::DMatch& match : matches){
    points0.emplace_back(features0(1, match.queryIdx), features0(2, match.queryIdx));
    points1.emplace_back(features1(1, match.trainIdx), features1(2, match.trainIdx));
  }

  std::vector<uchar> inliers;
  cv::setRNGSeed(0);  // the same random samples on every run
  try{
    if(!_camera_matrix.empty()){
      cv::findEssentialMat(points0, points1, _camera_matrix, cv::USAC_MAGSAC, kc.magsac_confidence, 
          kc.magsac_px_threshold, inliers);
    }else{
      cv::findFundamentalMat(points0, points1, cv::USAC_MAGSAC, kc.magsac_px_threshold, kc.magsac_confidence, inliers);
    }
  }catch(const cv::Exception& e){
    inliers.clear();
  }
  // no model (degenerate configuration): keep the matches
  if(inliers.size() != matches.size()) return matches.size();

  size_t j = 0;
  for(size_t i = 0; i < matches.size(); i++){
    if(inliers[i]){
      matches[j++] = matches[i];
    }
  }
  // a model that keeps almost nothing is not a model of the scene
  if(j < 8) return matches.size();
  matches.resize(j);
  GlobalStageTimes().Count("magsac_inliers", static_cast<long>(matches.size()));
#endif
  return matches.size();
}

void PointMatcher::NormalizeKeypoints(const Eigen::Matrix<float, 259, Eigen::Dynamic> &features, 
                                      Eigen::Matrix<float, 259, Eigen::Dynamic>& normalized_features, 
                                      int width, int height, float scale) {
  normalized_features = features;
  float L_inv = 1.0 / std::max(width, height) * scale;
  for (int col = 0; col < features.cols(); ++col) {
    normalized_features(1, col) = (features(1, col) - width / 2) * L_inv;
    normalized_features(2, col) = (features(2, col) - height / 2) * L_inv;
  }
}

int PointMatcher::MatchingPoints(const Eigen::Matrix<float, 259, Eigen::Dynamic>& features0,
                                  const Eigen::Matrix<float, 259, Eigen::Dynamic>& features1, 
                                  std::vector<cv::DMatch>& matches, bool outlier_rejection, int session){
  if(features0.cols() < 1 || features1.cols() < 1){
    matches.clear();
    return 0;
  }
  if(_config.matcher == 2){
    return MatchingPointsKornia(features0, features1, matches, outlier_rejection);
  }

#if !AIRSLAM_WITH_TENSORRT
  matches.clear();
  return 0;
#else
  Eigen::Matrix<float, 259, Eigen::Dynamic> normalized_features0, normalized_features1; 
  float scale = _config.matcher ? 0.7 : 0.5;
  NormalizeKeypoints(features0, normalized_features0, _config.image_width, _config.image_height, scale);
  NormalizeKeypoints(features1, normalized_features1, _config.image_width, _config.image_height, scale);

  matches.clear();
  // sub-pixel keypoints: cv::Point (int) would truncate them before the fundamental-matrix RANSAC
  std::vector<cv::Point> points0, points1;  // kept as upstream (int)
  if(_config.matcher == 0){ // lightglue
    Eigen::Matrix<int, Eigen::Dynamic, 2> matches_index;
    Eigen::Matrix<float, Eigen::Dynamic, 1> matches_score;
    _lightglue->infer(normalized_features0, normalized_features1, matches_index, matches_score, session);

    for (size_t i = 0; i < matches_index.rows(); i++) {
      matches.emplace_back(matches_index(i, 0), matches_index(i, 1), 1.0 - matches_score(i));
      if(outlier_rejection){
        points0.emplace_back(features0(1, matches_index(i, 0)), features0(2, matches_index(i, 0)));
        points1.emplace_back(features1(1, matches_index(i, 1)), features1(2, matches_index(i, 1)));
      }
    }
  }else if(_config.matcher == 1){ // superglue
    Eigen::VectorXi indices0, indices1;
    Eigen::VectorXd mscores0, mscores1;
    _superglue->infer(normalized_features0, normalized_features1, indices0, indices1, mscores0, mscores1);
    int num_match = 0;
    std::vector<int> point_indexes;
    for(size_t i = 0; i < indices0.size(); i++){
      if(indices0(i) < indices1.size() && indices0(i) >= 0 && indices1(indices0(i)) == i){
        double d = 1.0 - (mscores0[i] + mscores1[indices0[i]]) / 2.0;
        matches.emplace_back(i, indices0[i], d);
        if(outlier_rejection){
          points0.emplace_back(features0(1, i), features0(2, i));
          points1.emplace_back(features1(1, indices0(i)), features1(2, indices0(i)));
        }
      }
    }
  }

  // reject outliers
  if(outlier_rejection && matches.size() > 8){
    std::vector<uchar> inliers;
    cv::findFundamentalMat(points0, points1, cv::FM_RANSAC, 20, 0.99, inliers);
    // RANSAC failure (degenerate configuration) leaves the mask empty: keep the matches instead of reading past it
    if(inliers.size() != matches.size()) return matches.size();
    int j = 0;
    for(int i = 0; i < matches.size(); i++){
      if(inliers[i]){
        matches[j++] = matches[i];
      }
    }
    matches.resize(j);
  }

  return matches.size();
#endif  // AIRSLAM_WITH_TENSORRT
}
