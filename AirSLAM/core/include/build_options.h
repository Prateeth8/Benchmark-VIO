#ifndef BUILD_OPTIONS_H_
#define BUILD_OPTIONS_H_

// Build switches, set by core/cmake/air_slam_core.cmake.
//
// AIRSLAM_WITH_TENSORRT  1: the TensorRT networks of AirSLAM (SuperPoint, PLNet, LightGlue, SuperGlue).
//                        0: they are left out, the build needs neither TensorRT nor CUDA.
// AIRSLAM_WITH_KORNIA    1: the DISK + LightGlue front end that runs kornia in an embedded Python interpreter
//                        (kornia_frontend.h), selected with "frontend: type: disk_lightglue" in the config.
#ifndef AIRSLAM_WITH_TENSORRT
#define AIRSLAM_WITH_TENSORRT 1
#endif

#ifndef AIRSLAM_WITH_KORNIA
#define AIRSLAM_WITH_KORNIA 0
#endif

// The TensorRT headers used to bring these in for the files that include them.
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#endif  // BUILD_OPTIONS_H_
