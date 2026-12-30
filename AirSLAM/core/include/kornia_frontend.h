#ifndef KORNIA_FRONTEND_H_
#define KORNIA_FRONTEND_H_

#include <memory>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core/core.hpp>

#include "build_options.h"
#include "read_configs.h"

// DISK keypoints and LightGlue matching from kornia, run in a Python interpreter embedded in this process
// (python/airslam_kornia/disk_lightglue.py). The features have the layout the rest of AirSLAM uses: one column per
// keypoint with score, x, y and a descriptor of 256 values. DISK descriptors have 128 values, they fill the first
// 128 rows and the other rows are zero.
//
// One interpreter and one copy of the networks serve the whole process: Get() returns the same object every time.
// The functions can be called from any thread; calls are serialized by the interpreter lock while they are in Python
// code and run side by side while they are inside PyTorch.
class KorniaFrontend{
public:
  // Starts the interpreter and loads the networks at the first call. Exits the program with a message if that fails.
  static std::shared_ptr<KorniaFrontend> Get(const KorniaFrontendConfig& config);

  ~KorniaFrontend();

  // image: 8-bit gray image
  bool Detect(const cv::Mat& image, Eigen::Matrix<float, 259, Eigen::Dynamic>& features);

  // features with keypoints in pixels. matches: (index in features0, index in features1); scores in [0, 1].
  bool Match(const Eigen::Matrix<float, 259, Eigen::Dynamic>& features0, 
      const Eigen::Matrix<float, 259, Eigen::Dynamic>& features1, int image_width, int image_height, 
      std::vector<std::pair<int, int>>& matches, std::vector<float>& scores);

  int DescriptorDim() const { return _descriptor_dim; }

  // MixVPR descriptor of an 8-bit gray image (unit norm). false: place recognition is off (frontend.vpr) or failed.
  bool DescribePlace(const cv::Mat& image, Eigen::VectorXf& descriptor);
  bool HasPlaceRecognition() const { return _place_dim > 0; }

private:
  explicit KorniaFrontend(const KorniaFrontendConfig& config);

  struct Impl;
  std::unique_ptr<Impl> _impl;
  int _descriptor_dim = 128;
  int _place_dim = 0;
};

typedef std::shared_ptr<KorniaFrontend> KorniaFrontendPtr;

#endif  // KORNIA_FRONTEND_H_
