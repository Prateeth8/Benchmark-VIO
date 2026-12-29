# kosha_envio: EnVIO's filter and image preprocessor compiled without ROS,
# plus the runner and the track back end of this folder.
#
#   cmake -S kosha/native/envio -B build -DENVIO_DIR=<patched EnVIO checkout>
cmake_minimum_required(VERSION 3.16)
project(kosha_envio CXX)

set(ENVIO_DIR "" CACHE PATH "EnVIO checkout at the pinned commit with patches/ applied")
if(NOT EXISTS "${ENVIO_DIR}/src/core/sl_iekf.cpp")
  message(FATAL_ERROR "ENVIO_DIR (${ENVIO_DIR}) does not hold EnVIO's sources")
endif()

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# C++17: EnVIO keeps fixed-size Eigen types in std::vector and in classes
# without aligned allocators, which is only safe from C++17 on.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Eigen3 REQUIRED NO_MODULE)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs calib3d video)

add_executable(kosha_envio
  src/kosha_envio.cpp
  src/track_backend.cpp
  ${ENVIO_DIR}/src/core/sl_iekf.cpp
  ${ENVIO_DIR}/src/core/vision_meas.cpp
  ${ENVIO_DIR}/src/utils/Attitude.cpp
  ${ENVIO_DIR}/src/utils/utils.cpp)

# KOSHA_NO_ROS removes the publishers of sl_iekf (see the patch).
target_compile_definitions(kosha_envio PRIVATE KOSHA_NO_ROS)

# EnVIO includes Eigen both as <Eigen/...> and as <eigen3/Eigen/...>; the
# second form needs the folder above Eigen's include directory.
get_target_property(KOSHA_EIGEN_INCLUDE Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
set(KOSHA_EIGEN_PARENTS "")
foreach(dir ${KOSHA_EIGEN_INCLUDE})
  get_filename_component(parent "${dir}" DIRECTORY)
  list(APPEND KOSHA_EIGEN_PARENTS "${parent}")
endforeach()

target_include_directories(kosha_envio PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/ros_shim
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/../common
  ${ENVIO_DIR}/src
  ${OpenCV_INCLUDE_DIRS}
  ${KOSHA_EIGEN_PARENTS})
target_link_libraries(kosha_envio PRIVATE Eigen3::Eigen ${OpenCV_LIBS})
target_compile_options(kosha_envio PRIVATE -O2 -w)
