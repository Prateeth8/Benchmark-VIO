// Stand-in for <cv_bridge/cv_bridge.h>: toCvCopy() of the stand-in image.
#pragma once

#include <memory>
#include <string>

#include <opencv2/core/core.hpp>

#include <sensor_msgs/Image.h>

namespace cv_bridge {

struct CvImage {
  std_msgs::Header header;
  std::string encoding;
  cv::Mat image;
};

typedef std::shared_ptr<CvImage> CvImagePtr;

// The stand-in image is always 8-bit grayscale, so `encoding` (EnVIO asks for
// MONO8) needs no conversion.
inline CvImagePtr toCvCopy(const sensor_msgs::ImageConstPtr &source, const std::string &encoding) {
  CvImagePtr out = std::make_shared<CvImage>();
  out->header = source->header;
  out->encoding = encoding;
  out->image = source->image.clone();
  return out;
}

}  // namespace cv_bridge
