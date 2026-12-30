#include "image_preprocess.h"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

double EstimateNoiseSigma(const cv::Mat& image){
  if(image.rows < 3 || image.cols < 3) return 0.0;
  cv::Mat scaled;
  image.convertTo(scaled, CV_32F, 1.0 / 255.0);
  const cv::Mat kernel = (cv::Mat_<float>(3, 3) << 1.0f, -2.0f, 1.0f, -2.0f, 4.0f, -2.0f, 1.0f, -2.0f, 1.0f);
  cv::Mat response;
  cv::filter2D(scaled, response, CV_32F, kernel);
  // without the border pixels, whose response depends on the padding
  const cv::Mat inner = cv::abs(response(cv::Rect(1, 1, image.cols - 2, image.rows - 2)));
  return cv::mean(inner)[0] * std::sqrt(M_PI / 2.0) / 6.0;
}

cv::Mat PreprocessImage(const cv::Mat& image, const KorniaFrontendConfig& config){
  if(image.empty() || image.type() != CV_8UC1) return image;
  cv::Mat current = image;

  if(config.clahe){
    const int grid = std::max(1, config.clahe_grid);
    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(config.clahe_clip_limit, cv::Size(grid, grid));
    cv::Mat equalized;
    clahe->apply(current, equalized);
    current = equalized;
  }

  if(config.bilateral){
    const double sigma = EstimateNoiseSigma(current);
    if(sigma >= config.noise_sigma_min){
      const double sigma_color = std::min(config.sigma_color_gain * sigma, config.sigma_color_max) * 255.0;
      cv::Mat filtered;
      cv::bilateralFilter(current, filtered, config.bilateral_kernel, sigma_color, config.sigma_space);
      current = filtered;
    }
  }

  if(config.unsharp && config.unsharp_amount > 0.0){
    const int kernel = std::max(3, config.unsharp_kernel | 1);  // odd
    cv::Mat blurred, sharpened;
    cv::GaussianBlur(current, blurred, cv::Size(kernel, kernel), config.unsharp_sigma, config.unsharp_sigma);
    cv::addWeighted(current, 1.0 + config.unsharp_amount, blurred, -config.unsharp_amount, 0.0, sharpened);
    current = sharpened;
  }
  return current;
}
