// Stand-in for <sensor_msgs/Image.h>: an 8-bit grayscale image held as a
// cv::Mat (the runner reads PNG files, there is no message buffer to decode).
#pragma once

#include <memory>
#include <string>

#include <opencv2/core/core.hpp>

#include <std_msgs/Header.h>

namespace sensor_msgs {

struct Image {
  std_msgs::Header header;
  cv::Mat image;  // CV_8UC1
};

typedef std::shared_ptr<Image> ImagePtr;
typedef std::shared_ptr<const Image> ImageConstPtr;

namespace image_encodings {
const std::string MONO8 = "mono8";
}

}  // namespace sensor_msgs
