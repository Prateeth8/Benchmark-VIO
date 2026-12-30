#ifndef IMAGE_PREPROCESS_H_
#define IMAGE_PREPROCESS_H_

#include <opencv2/core/core.hpp>

#include "read_configs.h"

// Image preprocessing of version 2 of the DISK front end, as in kosha_vio/preprocess.py of Basalt-VIO-Kosha:
//   8-bit gray image -> CLAHE -> noise-adaptive bilateral filter -> unsharp mask
// CLAHE lifts the local contrast in dark or washed-out regions, the bilateral filter removes the noise that CLAHE
// amplifies while keeping edges (it is skipped on images with little noise), the unsharp mask restores edge contrast.
// Each step is switched in the "frontend" node of the config (clahe, bilateral, unsharp).
cv::Mat PreprocessImage(const cv::Mat& image, const KorniaFrontendConfig& config);

// Gaussian noise estimate (Immerkaer, 1996) of an 8-bit gray image, as a fraction of the intensity range.
// Texture inflates it: an upper bound.
double EstimateNoiseSigma(const cv::Mat& image);

#endif  // IMAGE_PREPROCESS_H_
