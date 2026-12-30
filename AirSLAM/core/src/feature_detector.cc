#include <future>

#include <algorithm>
#include <cmath>

#include <opencv2/opencv.hpp>
#include <opencv2/ximgproc.hpp>

#include "plnet.h"
#include "feature_detector.h"
#include "utils.h"
#include "stage_times.h"
#if AIRSLAM_WITH_KORNIA
#include "kornia_frontend.h"
#include "image_preprocess.h"
#endif

FeatureDetector::FeatureDetector(const PLNetConfig& plnet_config) : _plnet_config(plnet_config){
  if(_plnet_config.kornia.enabled){
#if AIRSLAM_WITH_KORNIA
    // points only: the keyframes have no lines and no junctions, as with plnet.use_plnet = 0
    _use_plnet = false;
    _use_superpoint = true;
    _points_from_superpoint = false;
    _kornia = KorniaFrontend::Get(_plnet_config.kornia);
    std::cout << "Feature detector: DISK (kornia) on all frames, up to " << _plnet_config.kornia.max_keypoints
              << " keypoints; preprocessing:" << (_plnet_config.kornia.clahe ? " CLAHE" : "")
              << (_plnet_config.kornia.bilateral ? " bilateral" : "") << (_plnet_config.kornia.unsharp ? " unsharp" : "")
              << ((_plnet_config.kornia.clahe || _plnet_config.kornia.bilateral || _plnet_config.kornia.unsharp) ? "" : " none")
              << "; keyframe lines: " << (_plnet_config.kornia.lines ? "FastLineDetector" : "none") << std::endl;
    return;
#else
    std::cout << "Error: frontend.type = disk_lightglue, but this build has no kornia front end "
              << "(configure with -DAIRSLAM_WITH_KORNIA=ON)." << std::endl;
    exit(1);
#endif
  }

#if !AIRSLAM_WITH_TENSORRT
  std::cout << "Error: this build has no TensorRT networks (AIRSLAM_WITH_TENSORRT=OFF). "
            << "Set frontend.type to disk_lightglue in the config." << std::endl;
  exit(1);
#else
  // keyframe detector: PLNet if configured so, or by default when this TensorRT version can run it
#if AIRSLAM_PLNET_SUPPORTED
  _use_plnet = (_plnet_config.use_plnet != 0);
#else
  if(_plnet_config.use_plnet > 0){
    std::cout << "Error: plnet.use_plnet = 1, but this build has no PLNet (it needs TensorRT >= 8.6, found "
              << NV_TENSORRT_MAJOR << "." << NV_TENSORRT_MINOR << "). Set plnet.use_plnet to 0 or -1." << std::endl;
    exit(1);
  }
  _use_plnet = false;
#endif
  _use_superpoint = _plnet_config.use_superpoint || !_use_plnet;
  // native-size keypoints come from SuperPoint, on keyframes too
  _points_from_superpoint = _plnet_config.native_points && _use_plnet;
  std::cout << "Feature detector: keyframes " << (_use_plnet ? "PLNet (points and lines)" : "SuperPoint (points only, no lines)")
            << ", other frames " << (_use_superpoint ? "SuperPoint" : "PLNet")
            << (_plnet_config.native_points ? "; keypoints from SuperPoint at the image size" : "")
            << (_plnet_config.subpixel ? ", sub-pixel" : "") << std::endl;

  if(_use_superpoint || _points_from_superpoint){
    SuperPointConfig superpoint_config;
    superpoint_config.max_keypoints = plnet_config.max_keypoints;
    superpoint_config.keypoint_threshold = plnet_config.keypoint_threshold;
    superpoint_config.remove_borders = plnet_config.remove_borders;
    superpoint_config.subpixel = plnet_config.subpixel;
    superpoint_config.native_size = plnet_config.native_points;
    superpoint_config.dla_core = -1;

    superpoint_config.input_tensor_names.push_back("input");
    superpoint_config.output_tensor_names.push_back("scores");
    superpoint_config.output_tensor_names.push_back("descriptors");

    superpoint_config.onnx_file = plnet_config.superpoint_onnx;
    superpoint_config.engine_file = plnet_config.superpoint_engine;

    _superpoint = std::shared_ptr<SuperPoint>(new SuperPoint(superpoint_config));
    if (!_superpoint->build()){
      std::cout << "Error in SuperPoint building" << std::endl;
      exit(0);
    }
  }

#if AIRSLAM_PLNET_SUPPORTED
  if(_use_plnet){
    _plnet = std::shared_ptr<PLNet>(new PLNet(_plnet_config));
    if (!_plnet->build()){
      std::cout << "Error in PLNet building" << std::endl;
      exit(1);
    }
  }
#endif
#endif  // AIRSLAM_WITH_TENSORRT
}

bool FeatureDetector::DetectKornia(cv::Mat& image, Eigen::Matrix<float, 259, Eigen::Dynamic> &features,
    std::vector<Eigen::Vector4d>* lines){
  if(lines) lines->clear();
#if AIRSLAM_WITH_KORNIA
  const KorniaFrontendConfig& kc = _plnet_config.kornia;
  cv::Mat prepared = image;
  if(kc.clahe || kc.bilateral || kc.unsharp){
    ScopedStage stage("feature.preprocess");
    prepared = PreprocessImage(image, kc);
  }
  const bool good_infer = _kornia->Detect(prepared, features);
  if(!good_infer){
    std::cout << "Failed when extracting point features !" << std::endl;
    return false;
  }

  if(lines && prepared.type() == CV_8UC1){
    ScopedStage stage("feature.detect_lines");
    const float min_length = std::max(10.0f, _plnet_config.line_length_threshold);
    std::vector<cv::Vec4f> segments;
    try{
      cv::Ptr<cv::ximgproc::FastLineDetector> detector = cv::ximgproc::createFastLineDetector(
          static_cast<int>(min_length), 1.41421356f, kc.line_canny_th1, kc.line_canny_th2, 3, kc.line_merge != 0);
      detector->detect(prepared, segments);
    }catch(const cv::Exception& e){
      segments.clear();
    }
    // the longest ones first
    std::vector<std::pair<float, size_t>> order;
    for(size_t i = 0; i < segments.size(); i++){
      const float dx = segments[i][2] - segments[i][0];
      const float dy = segments[i][3] - segments[i][1];
      const float length = std::sqrt(dx * dx + dy * dy);
      if(length >= min_length) order.emplace_back(length, i);
    }
    std::sort(order.begin(), order.end(), [](const std::pair<float, size_t>& a, const std::pair<float, size_t>& b){
      return a.first > b.first;
    });
    const size_t max_lines = static_cast<size_t>(std::max(0, kc.max_lines));
    for(size_t i = 0; i < order.size() && i < max_lines; i++){
      const cv::Vec4f& segment = segments[order[i].second];
      lines->emplace_back(segment[0], segment[1], segment[2], segment[3]);
    }
    GlobalStageTimes().Count("lines_detected", static_cast<long>(lines->size()));
  }
  return true;
#else
  return false;
#endif
}

bool FeatureDetector::DetectKeyframeFeatures(cv::Mat& image, Eigen::Matrix<float, 259, Eigen::Dynamic> &features,
    std::vector<Eigen::Vector4d>& lines, Eigen::Matrix<float, 259, Eigen::Dynamic>* junctions, int session){
  lines.clear();
  if(junctions) junctions->resize(259, 0);
  bool good_infer = false;
#if AIRSLAM_WITH_KORNIA
  if(_kornia){
    // lines in the left image; in the right one only when they are asked for (frontend.lines: 2)
    const int lines_mode = _plnet_config.kornia.lines;
    const bool with_lines = lines_mode > 1 || (lines_mode == 1 && session == 0);
    return DetectKornia(image, features, with_lines ? &lines : nullptr);
  }
#endif
#if AIRSLAM_WITH_TENSORRT
#if AIRSLAM_PLNET_SUPPORTED
  if(_use_plnet && _points_from_superpoint){
    // lines and junctions from PLNet (512x512), keypoints from SuperPoint at the image size
    std::future<bool> points = std::async(std::launch::async, [&]{ return _superpoint->infer(image, features, session); });
    const bool good_lines = _plnet->infer(image, nullptr, lines, junctions, session);
    good_infer = points.get() && good_lines;
  }else if(_use_plnet){
    good_infer = _plnet->infer(image, &features, lines, junctions, session);
  }else
#endif
  {
    good_infer = _superpoint->infer(image, features, session);
  }
#endif  // AIRSLAM_WITH_TENSORRT

  if(!good_infer){
    std::cout << "Failed when extracting point features !" << std::endl;
  }
  return good_infer;
}

bool FeatureDetector::Detect(cv::Mat& image, Eigen::Matrix<float, 259, Eigen::Dynamic> &features, int session){
  if(_kornia){
    return DetectKornia(image, features, nullptr);  // frames between keyframes: points only
  }
  if(!_use_superpoint){
    std::vector<Eigen::Vector4d> lines;
    return DetectKeyframeFeatures(image, features, lines, nullptr, session);
  }
  bool good_infer = false;
#if AIRSLAM_WITH_TENSORRT
  good_infer = _superpoint->infer(image, features, session);
#endif
  if(!good_infer){
    std::cout << "Failed when extracting point features !" << std::endl;
  }
  return good_infer; 
}

bool FeatureDetector::Detect(cv::Mat& image, Eigen::Matrix<float, 259, Eigen::Dynamic> &features, 
    std::vector<Eigen::Vector4d>& lines){
  return DetectKeyframeFeatures(image, features, lines, nullptr, 0);
}

bool FeatureDetector::Detect(cv::Mat& image, Eigen::Matrix<float, 259, Eigen::Dynamic> &features, 
    std::vector<Eigen::Vector4d>& lines, Eigen::Matrix<float, 259, Eigen::Dynamic>& junctions){
  return DetectKeyframeFeatures(image, features, lines, &junctions, 0);
}

bool FeatureDetector::Detect(cv::Mat& image_left, cv::Mat& image_right, 
    Eigen::Matrix<float, 259, Eigen::Dynamic> & left_features, 
    Eigen::Matrix<float, 259, Eigen::Dynamic> & right_features){
  std::future<bool> right = std::async(std::launch::async, [&]{ return Detect(image_right, right_features, 1); });
  const bool good_infer_left = Detect(image_left, left_features, 0);
  return right.get() && good_infer_left;
}

bool FeatureDetector::Detect(cv::Mat& image_left, cv::Mat& image_right, 
    Eigen::Matrix<float, 259, Eigen::Dynamic> & left_features, 
    Eigen::Matrix<float, 259, Eigen::Dynamic> & right_features, 
    std::vector<Eigen::Vector4d>& left_lines, 
    std::vector<Eigen::Vector4d>& right_lines){
  std::future<bool> right = std::async(std::launch::async, 
      [&]{ return DetectKeyframeFeatures(image_right, right_features, right_lines, nullptr, 1); });
  const bool good_infer_left = DetectKeyframeFeatures(image_left, left_features, left_lines, nullptr, 0);
  return right.get() && good_infer_left;
}

bool FeatureDetector::Detect(cv::Mat& image_left, cv::Mat& image_right, Eigen::Matrix<float, 259, Eigen::Dynamic> & left_features, 
    Eigen::Matrix<float, 259, Eigen::Dynamic> & right_features, std::vector<Eigen::Vector4d>& left_lines, 
    std::vector<Eigen::Vector4d>& right_lines, Eigen::Matrix<float, 259, Eigen::Dynamic>& junctions){
  std::future<bool> right = std::async(std::launch::async, 
      [&]{ return DetectKeyframeFeatures(image_right, right_features, right_lines, nullptr, 1); });
  const bool good_infer_left = DetectKeyframeFeatures(image_left, left_features, left_lines, &junctions, 0);
  return right.get() && good_infer_left;
}
