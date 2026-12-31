# ROS-free build of the unmodified OpenVINS estimator with a serial runner that reads ASL-style image files:
#
#   cmake -S kosha/cpp -B <build> -DCMAKE_BUILD_TYPE=Release
#   cmake --build <build> -j
#
# It compiles the ov_core, ov_init and ov_msckf sources of this repository with the file lists that
# ov_msckf/cmake/ROS1.cmake uses when ROS is not found, and kosha_serial_msckf.cpp. No OpenVINS source is changed.
cmake_minimum_required(VERSION 3.12)
project(openvins_kosha CXX)

get_filename_component(OPENVINS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
if (NOT EXISTS "${OPENVINS_DIR}/ov_msckf/src/core/VioManager.cpp")
    message(FATAL_ERROR "${OPENVINS_DIR} is not the OpenVINS source tree")
endif ()
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif ()

find_package(Eigen3 REQUIRED)
find_package(OpenCV 4 REQUIRED)
find_package(Boost REQUIRED COMPONENTS system filesystem thread date_time)
find_package(Ceres REQUIRED)
find_package(Threads REQUIRED)
message(STATUS "OPENCV: ${OpenCV_VERSION} | BOOST: ${Boost_VERSION} | CERES: ${Ceres_VERSION}")

# as ov_msckf/CMakeLists.txt
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -fno-signed-zeros -fno-math-errno -funroll-loops")

# no ROS; no aruco tag tracker (it needs the OpenCV contrib modules and no config here uses it)
add_definitions(-DROS_AVAILABLE=0 -DENABLE_ARUCO_TAGS=0)

file(GLOB_RECURSE OVCORE_SOURCES "${OPENVINS_DIR}/ov_core/src/*.cpp")
list(FILTER OVCORE_SOURCES EXCLUDE REGEX ".*test_profile\\.cpp$")
list(FILTER OVCORE_SOURCES EXCLUDE REGEX ".*test_webcam\\.cpp$")
list(FILTER OVCORE_SOURCES EXCLUDE REGEX ".*test_tracking\\.cpp$")

file(GLOB_RECURSE OVINIT_SOURCES "${OPENVINS_DIR}/ov_init/src/*.cpp")
list(FILTER OVINIT_SOURCES EXCLUDE REGEX ".*test_dynamic_init\\.cpp$")
list(FILTER OVINIT_SOURCES EXCLUDE REGEX ".*test_dynamic_mle\\.cpp$")
list(FILTER OVINIT_SOURCES EXCLUDE REGEX ".*test_simulation\\.cpp$")
list(FILTER OVINIT_SOURCES EXCLUDE REGEX ".*Simulator\\.cpp$")

set(OVMSCKF_SOURCES
        ${OPENVINS_DIR}/ov_msckf/src/dummy.cpp
        ${OPENVINS_DIR}/ov_msckf/src/sim/Simulator.cpp
        ${OPENVINS_DIR}/ov_msckf/src/state/State.cpp
        ${OPENVINS_DIR}/ov_msckf/src/state/StateHelper.cpp
        ${OPENVINS_DIR}/ov_msckf/src/state/Propagator.cpp
        ${OPENVINS_DIR}/ov_msckf/src/core/VioManager.cpp
        ${OPENVINS_DIR}/ov_msckf/src/core/VioManagerHelper.cpp
        ${OPENVINS_DIR}/ov_msckf/src/update/UpdaterHelper.cpp
        ${OPENVINS_DIR}/ov_msckf/src/update/UpdaterMSCKF.cpp
        ${OPENVINS_DIR}/ov_msckf/src/update/UpdaterSLAM.cpp
        ${OPENVINS_DIR}/ov_msckf/src/update/UpdaterZeroVelocity.cpp
)

add_library(openvins_noros STATIC ${OVCORE_SOURCES} ${OVINIT_SOURCES} ${OVMSCKF_SOURCES})
target_include_directories(openvins_noros PUBLIC
        ${OPENVINS_DIR}/ov_core/src
        ${OPENVINS_DIR}/ov_init/src
        ${OPENVINS_DIR}/ov_msckf/src
        ${EIGEN3_INCLUDE_DIR}
        ${OpenCV_INCLUDE_DIRS}
        ${Boost_INCLUDE_DIRS}
        ${CERES_INCLUDE_DIRS}
)
target_link_libraries(openvins_noros PUBLIC ${OpenCV_LIBS} ${Boost_LIBRARIES} ${CERES_LIBRARIES} Threads::Threads)
# OpenVINS is not warning-free on current compilers; newer GCC versions no longer pull in <cstdint> through
# other headers
target_compile_options(openvins_noros PRIVATE -w -include cstdint)

add_executable(kosha_serial_msckf ${CMAKE_CURRENT_SOURCE_DIR}/kosha_serial_msckf.cpp)
target_link_libraries(kosha_serial_msckf openvins_noros)
target_compile_options(kosha_serial_msckf PRIVATE -Wall -include cstdint)
