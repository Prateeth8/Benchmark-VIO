# kosha_rovio: ROVIO's filter core (header templates) plus its three source
# files, compiled without ROS/catkin into one executable.
#
#   cmake -S . -B build -DROVIO_DIR=<patched rovio checkout> -DKINDR_DIR=<kindr checkout>
#         -DKOSHA_COMMON_DIR=<kosha/native/common>
#         [-DROVIO_NMAXFEATURE=25] [-DROVIO_NCAM=1]
cmake_minimum_required(VERSION 3.13)
project(kosha_rovio CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# C++14 and no -march=native (upstream sets it): with SSE2 only, fixed-size
# Eigen members need 16-byte alignment, which malloc gives. ROVIO stores such
# objects in std::map without an aligned allocator, so wider vectors (AVX)
# would need C++17 aligned new. It also keeps the binary usable on another CPU.
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(ROVIO_DIR "" CACHE PATH "rovio checkout (with lightweight_filtering), patches applied")
set(KINDR_DIR "" CACHE PATH "kindr checkout (header only)")
set(KOSHA_COMMON_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../common" CACHE PATH "folder of kosha_io.hpp")
set(ROVIO_NMAXFEATURE 25 CACHE STRING "Feature slots of the filter state")
set(ROVIO_NCAM 1 CACHE STRING "Cameras used by the filter (1 or 2)")
set(ROVIO_NLEVELS 4 CACHE STRING "Image pyramid levels")
set(ROVIO_PATCHSIZE 6 CACHE STRING "Patch edge length in pixels (even)")
set(ROVIO_NPOSE 0 CACHE STRING "Additional pose states (not used)")

foreach(f "${ROVIO_DIR}/include/rovio/RovioFilter.hpp"
          "${ROVIO_DIR}/lightweight_filtering/include/lightweight_filtering/FilterBase.hpp"
          "${KINDR_DIR}/include/kindr/Core"
          "${KOSHA_COMMON_DIR}/kosha_io.hpp")
  if(NOT EXISTS "${f}")
    message(FATAL_ERROR "missing ${f}: set ROVIO_DIR, KINDR_DIR and KOSHA_COMMON_DIR")
  endif()
endforeach()

find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc features2d highgui imgcodecs)
find_package(Boost REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(YamlCpp REQUIRED yaml-cpp>=0.5)

add_executable(kosha_rovio
  kosha_rovio.cpp
  ${ROVIO_DIR}/src/Camera.cpp
  ${ROVIO_DIR}/src/FeatureCoordinates.cpp
  ${ROVIO_DIR}/src/FeatureDistance.cpp)
target_compile_definitions(kosha_rovio PRIVATE
  ROVIO_NMAXFEATURE=${ROVIO_NMAXFEATURE}
  ROVIO_NCAM=${ROVIO_NCAM}
  ROVIO_NLEVELS=${ROVIO_NLEVELS}
  ROVIO_PATCHSIZE=${ROVIO_PATCHSIZE}
  ROVIO_NPOSE=${ROVIO_NPOSE})
target_include_directories(kosha_rovio PRIVATE
  ${KOSHA_COMMON_DIR}
  ${ROVIO_DIR}/include
  ${ROVIO_DIR}/lightweight_filtering/include
  ${KINDR_DIR}/include)
target_include_directories(kosha_rovio SYSTEM PRIVATE
  ${EIGEN3_INCLUDE_DIR}
  ${OpenCV_INCLUDE_DIRS}
  ${Boost_INCLUDE_DIRS}
  ${YamlCpp_INCLUDE_DIRS})
if(TARGET Eigen3::Eigen)
  target_link_libraries(kosha_rovio PRIVATE Eigen3::Eigen)
endif()
target_link_directories(kosha_rovio PRIVATE ${YamlCpp_LIBRARY_DIRS})
target_link_libraries(kosha_rovio PRIVATE ${OpenCV_LIBS} ${YamlCpp_LIBRARIES})
# The upstream headers produce many warnings that say nothing about this build.
target_compile_options(kosha_rovio PRIVATE -w)
