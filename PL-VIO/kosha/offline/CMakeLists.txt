# PL-VIO estimator as one offline program without ROS.
#
# Compiles the unchanged estimator sources of ../../vins_estimator/src against
# the stand-in headers in ros_shim/ and adds plvio_offline.cpp, which replaces
# estimator_node.cpp (ROS subscribers) and utility/visualization.cpp (ROS
# publishers). Loop closure is not part of it (off in PL-VIO's configurations).
#
#   cmake -S kosha/offline -B <build dir> -DCMAKE_BUILD_TYPE=Release
#   cmake --build <build dir> -j
cmake_minimum_required(VERSION 3.10)
project(plvio_offline CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# C++14: needed by Ceres 2.x. No -march=native: the estimator keeps Eigen
# vectors in standard containers without aligned allocators, which is only
# safe with the default (SSE2) alignment.
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc calib3d)
find_package(Ceres REQUIRED)
find_package(Threads REQUIRED)

if(Ceres_VERSION AND NOT Ceres_VERSION VERSION_LESS 2.2)
  message(FATAL_ERROR
    "Ceres ${Ceres_VERSION} found: PL-VIO uses ceres::LocalParameterization, "
    "which Ceres 2.2 removed. Use Ceres 2.1 or older (scripts/setup_pod.sh "
    "builds 2.1.0 when the system package is too new).")
endif()

set(EST ${CMAKE_CURRENT_SOURCE_DIR}/../../vins_estimator/src)

add_executable(plvio_offline
  plvio_offline.cpp
  ${EST}/parameters.cpp
  ${EST}/estimator.cpp
  ${EST}/feature_manager.cpp
  ${EST}/factor/pose_local_parameterization.cpp
  ${EST}/factor/projection_factor.cpp
  ${EST}/factor/marginalization_factor.cpp
  ${EST}/factor/line_parameterization.cpp
  ${EST}/factor/line_projection_factor.cpp
  ${EST}/utility/utility.cpp
  ${EST}/utility/line_geometry.cpp
  ${EST}/initial/solve_5pts.cpp
  ${EST}/initial/initial_aligment.cpp
  ${EST}/initial/initial_sfm.cpp
  ${EST}/initial/initial_ex_rotation.cpp
)

# ros_shim first: <ros/ros.h>, <std_msgs/Header.h> must resolve to it.
target_include_directories(plvio_offline BEFORE PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/ros_shim
  ${EST}
)
target_include_directories(plvio_offline SYSTEM PRIVATE
  ${EIGEN3_INCLUDE_DIR}
  ${OpenCV_INCLUDE_DIRS}
  ${CERES_INCLUDE_DIRS}
)
target_link_libraries(plvio_offline PRIVATE
  ${OpenCV_LIBS}
  ${CERES_LIBRARIES}
  Threads::Threads
)
# A function that ends without returning a value is undefined behaviour that
# optimizing compilers turn into crashes; make it visible at build time.
target_compile_options(plvio_offline PRIVATE -Wall -Wno-unused -Wno-sign-compare -Wreturn-type)
