# AirSLAM without ROS: one program, airslam_vo, that runs the mapping (visual or visual-inertial odometry) on a
# dataset folder and writes the trajectories. Used for the benchmark runs on machines without ROS.
#
#   cmake -S standalone -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build -j
#
# Defaults: the DISK + LightGlue front end from kornia (embedded Python), no TensorRT. Run cmake inside the Python
# environment that has torch and kornia: the program uses the same Python version at run time. To build the
# TensorRT networks of AirSLAM too: -DAIRSLAM_WITH_TENSORRT=ON.
cmake_minimum_required(VERSION 3.16)
project(airslam_standalone LANGUAGES C CXX)

option(AIRSLAM_WITH_TENSORRT "Build the TensorRT networks of AirSLAM" OFF)
option(AIRSLAM_WITH_KORNIA "Build the DISK + LightGlue front end (kornia, embedded Python)" ON)

get_filename_component(AIR_SLAM_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." REALPATH)
set(AIR_SLAM_CORE_DIR "${AIR_SLAM_ROOT_DIR}/core")
include(${AIR_SLAM_CORE_DIR}/cmake/air_slam_core.cmake)

add_executable(airslam_vo src/airslam_vo.cc)
target_link_libraries(airslam_vo air_slam_core)
