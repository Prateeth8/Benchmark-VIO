# kosha_openvins: OpenVINS (ov_core, ov_init, ov_msckf) compiled without ROS
# together with the runner of this folder. The upstream CMake files are not
# used: they build the simulator and test programs as well, need the ArUco
# module of opencv_contrib and fix the language level at C++14, which the
# headers of Ceres 2.2 (Ubuntu 24.04) do not accept.
#
#   cmake -S . -B build -DOPENVINS_DIR=/path/to/open_vins [-DOPENVINS_COMMIT=hash]
cmake_minimum_required(VERSION 3.16)
project(kosha_openvins CXX)

set(OPENVINS_DIR "" CACHE PATH "checkout of https://github.com/rpng/open_vins at the pinned commit")
set(OPENVINS_COMMIT "unknown" CACHE STRING "commit of the checkout, written to stats.txt")
set(KOSHA_COMMON_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../common" CACHE PATH "folder of kosha_io.hpp")

if (NOT EXISTS "${OPENVINS_DIR}/ov_msckf/src/core/VioManager.cpp")
    message(FATAL_ERROR "OPENVINS_DIR='${OPENVINS_DIR}' is not an OpenVINS checkout")
endif ()
if (NOT EXISTS "${KOSHA_COMMON_DIR}/kosha_io.hpp")
    message(FATAL_ERROR "KOSHA_COMMON_DIR='${KOSHA_COMMON_DIR}' does not hold kosha_io.hpp")
endif ()

if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif ()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Eigen3 REQUIRED)
find_package(OpenCV 4 REQUIRED)
find_package(Boost REQUIRED COMPONENTS filesystem thread date_time)
find_package(Ceres REQUIRED)
find_package(Threads REQUIRED)
message(STATUS "OpenCV ${OpenCV_VERSION} | Boost ${Boost_VERSION} | Ceres ${Ceres_VERSION}")

# ---- OpenVINS as one static library ---------------------------------------
# Paths are filtered relative to OPENVINS_DIR, so that a folder named "sim" or
# "ros" above the checkout does not remove everything.
file(GLOB_RECURSE OV_SOURCES_RELATIVE RELATIVE "${OPENVINS_DIR}"
        "${OPENVINS_DIR}/ov_core/src/*.cpp"
        "${OPENVINS_DIR}/ov_init/src/*.cpp"
        "${OPENVINS_DIR}/ov_msckf/src/*.cpp")
# programs with a main(), ROS nodes and the documentation stubs
list(FILTER OV_SOURCES_RELATIVE EXCLUDE REGEX "/(test_[^/]*|run_[^/]*|ros1_[^/]*|dummy)\\.cpp$")
# ROS visualizers and the simulators (they are only used by the programs above)
list(FILTER OV_SOURCES_RELATIVE EXCLUDE REGEX "^ov_msckf/src/(ros|sim)/")
list(FILTER OV_SOURCES_RELATIVE EXCLUDE REGEX "^ov_init/src/sim/")
set(OV_SOURCES "")
foreach (source ${OV_SOURCES_RELATIVE})
    list(APPEND OV_SOURCES "${OPENVINS_DIR}/${source}")
endforeach ()
list(LENGTH OV_SOURCES OV_SOURCE_COUNT)
message(STATUS "OpenVINS: ${OV_SOURCE_COUNT} source files from ${OPENVINS_DIR}")

add_library(openvins STATIC ${OV_SOURCES})
target_include_directories(openvins PUBLIC
        "${OPENVINS_DIR}/ov_core/src"
        "${OPENVINS_DIR}/ov_init/src"
        "${OPENVINS_DIR}/ov_msckf/src")
target_include_directories(openvins SYSTEM PUBLIC
        ${EIGEN3_INCLUDE_DIR}
        ${OpenCV_INCLUDE_DIRS}
        ${Boost_INCLUDE_DIRS}
        ${CERES_INCLUDE_DIRS})
# ROS_AVAILABLE=0: no ROS code in the headers. ENABLE_ARUCO_TAGS=0: the ArUco
# tracker is compiled as a stub (no opencv_contrib needed; use_aruco is off).
target_compile_definitions(openvins PUBLIC ROS_AVAILABLE=0 ENABLE_ARUCO_TAGS=0)
target_compile_options(openvins PUBLIC -include "${CMAKE_CURRENT_SOURCE_DIR}/kosha_prelude.hpp")
target_compile_options(openvins PRIVATE -w)
target_link_libraries(openvins PUBLIC
        ${OpenCV_LIBS}
        ${CERES_LIBRARIES}
        Boost::filesystem Boost::thread Boost::date_time
        Threads::Threads)

# ---- the runner -----------------------------------------------------------
add_executable(kosha_openvins main.cpp)
target_include_directories(kosha_openvins PRIVATE "${KOSHA_COMMON_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_definitions(kosha_openvins PRIVATE KOSHA_OPENVINS_COMMIT="${OPENVINS_COMMIT}")
target_compile_options(kosha_openvins PRIVATE -Wall)
target_link_libraries(kosha_openvins PRIVATE openvins)

# ---- test of the quaternion conversion (standard library only) -------------
add_executable(kosha_openvins_test_pose test_pose.cpp)
target_include_directories(kosha_openvins_test_pose PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
