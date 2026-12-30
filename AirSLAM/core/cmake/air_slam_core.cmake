# air_slam_core: the SLAM system without ROS, included by the ROS 1 and ROS 2 packages.
# Set AIR_SLAM_CORE_DIR (this repository's core/) before including it.

set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(POLICY CMP0146)
  cmake_policy(SET CMP0146 OLD)   # FindCUDA
endif()
list(APPEND CMAKE_MODULE_PATH ${AIR_SLAM_CORE_DIR}/cmake)

# The front ends that are built. The including project can set other defaults before this file is included.
#   AIRSLAM_WITH_TENSORRT  SuperPoint, PLNet, LightGlue and SuperGlue with TensorRT (needs TensorRT and CUDA)
#   AIRSLAM_WITH_KORNIA    DISK + LightGlue from kornia in an embedded Python interpreter, MAGSAC++ from OpenCV
#                          (needs Python with its development files, pybind11 and OpenCV >= 4.5)
option(AIRSLAM_WITH_TENSORRT "Build the TensorRT networks of AirSLAM" ON)
option(AIRSLAM_WITH_KORNIA "Build the DISK + LightGlue front end (kornia, embedded Python)" OFF)
if(NOT AIRSLAM_WITH_TENSORRT AND NOT AIRSLAM_WITH_KORNIA)
  message(FATAL_ERROR "AIRSLAM_WITH_TENSORRT and AIRSLAM_WITH_KORNIA are both OFF: no front end to build")
endif()
message(STATUS "AirSLAM front ends: TensorRT ${AIRSLAM_WITH_TENSORRT}, kornia ${AIRSLAM_WITH_KORNIA}")

find_package(OpenCV 4.2 REQUIRED)
find_package(Eigen3 REQUIRED)
if(AIRSLAM_WITH_TENSORRT)
  find_package(CUDA REQUIRED)
endif()
if(AIRSLAM_WITH_KORNIA)
  if(OpenCV_VERSION VERSION_LESS 4.5)
    message(FATAL_ERROR "AIRSLAM_WITH_KORNIA needs OpenCV >= 4.5 for MAGSAC++ (cv::USAC_MAGSAC), found ${OpenCV_VERSION}")
  endif()
  # the interpreter of the active virtual environment decides the Python version
  set(Python3_FIND_VIRTUALENV FIRST)
  find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
  if(NOT pybind11_DIR)
    execute_process(COMMAND ${Python3_EXECUTABLE} -m pybind11 --cmakedir
      OUTPUT_VARIABLE AIRSLAM_PYBIND11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(AIRSLAM_PYBIND11_DIR)
      set(pybind11_DIR ${AIRSLAM_PYBIND11_DIR})
    endif()
  endif()
  set(PYBIND11_FINDPYTHON ON)
  find_package(pybind11 CONFIG REQUIRED)
  message(STATUS "AirSLAM kornia front end: Python ${Python3_VERSION} (${Python3_EXECUTABLE}), pybind11 ${pybind11_VERSION}")
endif()
find_package(yaml-cpp REQUIRED)
find_package(Boost REQUIRED COMPONENTS serialization)
find_package(G2O REQUIRED)
list(FILTER G2O_LIBRARIES EXCLUDE REGEX "NOTFOUND")   # optional g2o libraries that are not installed
# g2o headers include <ceres/internal/fixed_array.h>: the copy g2o installs with its own headers, or else the one
# of the Ceres package (libceres-dev)
find_path(AIRSLAM_CERES_INCLUDE_DIR ceres/internal/fixed_array.h
  HINTS ${G2O_INCLUDE_DIR}/g2o/EXTERNAL ${G2O_INCLUDE_DIR}/EXTERNAL ${G2O_INCLUDE_DIR}
        /usr/local/include/g2o/EXTERNAL /usr/include/g2o/EXTERNAL)
if(AIRSLAM_CERES_INCLUDE_DIR)
  message(STATUS "ceres headers for g2o: ${AIRSLAM_CERES_INCLUDE_DIR}")
else()
  set(AIRSLAM_CERES_INCLUDE_DIR "")
  message(WARNING "ceres/internal/fixed_array.h was not found; if g2o headers ask for it, install libceres-dev")
endif()
find_package(Gflags REQUIRED)
find_package(Glog REQUIRED)

if(AIRSLAM_WITH_TENSORRT)
  add_subdirectory(${AIR_SLAM_CORE_DIR}/3rdparty/tensorrtbuffer ${CMAKE_CURRENT_BINARY_DIR}/tensorrtbuffer)
endif()
add_subdirectory(${AIR_SLAM_CORE_DIR}/3rdparty/DBoW2 ${CMAKE_CURRENT_BINARY_DIR}/DBoW2)

set(AIR_SLAM_CORE_INCLUDE_DIRS
  ${AIR_SLAM_CORE_DIR}
  ${AIR_SLAM_CORE_DIR}/include
  ${OpenCV_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
  ${YAML_CPP_INCLUDE_DIR}
  ${Boost_INCLUDE_DIRS}
  ${G2O_INCLUDE_DIR}
  ${AIRSLAM_CERES_INCLUDE_DIR}
  ${GFLAGS_INCLUDE_DIRS}
  ${GLOG_INCLUDE_DIRS}
)

set(AIR_SLAM_CORE_SOURCES
  g2o_optimization/vertex_line3d.cc
  g2o_optimization/vertex_vi_pose.cc
  g2o_optimization/vertex_imu.cc
  g2o_optimization/edge_project_point.cc
  g2o_optimization/edge_project_line.cc
  g2o_optimization/edge_imu.cc
  g2o_optimization/edge_relative_pose.cc
  g2o_optimization/state_prior.cc
  g2o_optimization/loop_geometry.cc
  g2o_optimization/g2o_optimization.cc
  bow/FSuperpoint.cc
  bow/database.cc
  feature_detector.cc
  utils.cc
  camera.cc
  imu.cc
  dataset.cc
  frame.cc
  point_matcher.cc
  mappoint.cc
  mapline.cc
  line_processor.cc
  map.cc
  map_builder.cc
  map_refiner.cc
  map_user.cc
  timer.cc
  debug.cc
  apps.cc
  image_preprocess.cc
  dense_stereo.cc
  loop_detector.cc
)
if(AIRSLAM_WITH_TENSORRT)
  list(APPEND AIR_SLAM_CORE_SOURCES super_point.cpp super_glue.cpp light_glue.cpp plnet.cpp)
endif()
if(AIRSLAM_WITH_KORNIA)
  list(APPEND AIR_SLAM_CORE_SOURCES kornia_frontend.cc)
endif()
list(TRANSFORM AIR_SLAM_CORE_SOURCES PREPEND ${AIR_SLAM_CORE_DIR}/src/)

add_library(air_slam_core SHARED ${AIR_SLAM_CORE_SOURCES})
target_compile_options(air_slam_core PRIVATE -w PUBLIC -Wno-deprecated-declarations)
target_include_directories(air_slam_core PUBLIC ${AIR_SLAM_CORE_INCLUDE_DIRS})
target_link_libraries(air_slam_core
  ${OpenCV_LIBRARIES}
  ${Boost_LIBRARIES}
  ${G2O_LIBRARIES}
  ${GFLAGS_LIBRARIES}
  ${GLOG_LIBRARIES}
  yaml-cpp
  DBoW2
)

if(AIRSLAM_WITH_TENSORRT)
  target_compile_definitions(air_slam_core PUBLIC AIRSLAM_WITH_TENSORRT=1)
  target_include_directories(air_slam_core PUBLIC ${CUDA_INCLUDE_DIRS})
  target_link_libraries(air_slam_core nvinfer nvonnxparser nvinfer_plugin ${CUDA_LIBRARIES} tensorrtbuffer)
else()
  target_compile_definitions(air_slam_core PUBLIC AIRSLAM_WITH_TENSORRT=0)
endif()

if(AIRSLAM_WITH_KORNIA)
  get_filename_component(AIR_SLAM_PYTHON_DIR "${AIR_SLAM_CORE_DIR}/../python" REALPATH)
  target_compile_definitions(air_slam_core PUBLIC AIRSLAM_WITH_KORNIA=1
    PRIVATE AIRSLAM_PYTHON_DIR="${AIR_SLAM_PYTHON_DIR}")
  target_link_libraries(air_slam_core pybind11::embed)
else()
  target_compile_definitions(air_slam_core PUBLIC AIRSLAM_WITH_KORNIA=0)
endif()

# Feature detection test: test_feature <camera yaml> <image folder> <model folder> <output folder>
if(AIRSLAM_WITH_TENSORRT)
  add_executable(test_feature ${AIR_SLAM_CORE_DIR}/test/test_feature.cc)
  target_link_libraries(test_feature air_slam_core)
endif()
