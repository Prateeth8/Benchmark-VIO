# kosha_vins_fusion: the VINS-Fusion estimator and the camodocal camera models
# it needs, built without ROS. VINS_SRC is the build copy that build.sh makes:
#   ${VINS_SRC}/vins_estimator/src   patched copy of ../../../vins_estimator/src
#   ${VINS_SRC}/camera_models        copy of ../../../camera_models (include, src)
cmake_minimum_required(VERSION 3.16)
project(kosha_vins_fusion CXX)

set(VINS_SRC "" CACHE PATH "build copy of vins_estimator/src and camera_models")
if(NOT EXISTS "${VINS_SRC}/vins_estimator/src/estimator/estimator.cpp")
  message(FATAL_ERROR "VINS_SRC='${VINS_SRC}' does not hold vins_estimator/src; run build.sh")
endif()

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# Ceres 2.2 needs C++17. No -march=native: the fixed-size Eigen types that
# cross into the packaged Ceres library must have the same alignment there.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)  # the estimator uses variable length arrays (GNU extension)
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED)
find_package(Ceres REQUIRED)
find_package(Boost REQUIRED)
find_package(Threads REQUIRED)
message(STATUS "OpenCV ${OpenCV_VERSION}, Ceres ${CERES_VERSION}, Boost ${Boost_VERSION}")
# Same as upstream ("-O3" without NDEBUG): the asserts of the estimator stay on.

set(EST "${VINS_SRC}/vins_estimator/src")
set(CAM "${VINS_SRC}/camera_models")

# Of camodocal only the camera models (CameraFactory names all of them) and
# gpl.cc; the calibration tool, chessboard detection and the Ceres cost
# functions of the calibration are not built.
add_library(kosha_vins_camera_models STATIC
  ${CAM}/src/camera_models/Camera.cc
  ${CAM}/src/camera_models/CameraFactory.cc
  ${CAM}/src/camera_models/PinholeCamera.cc
  ${CAM}/src/camera_models/PinholeFullCamera.cc
  ${CAM}/src/camera_models/CataCamera.cc
  ${CAM}/src/camera_models/EquidistantCamera.cc
  ${CAM}/src/camera_models/ScaramuzzaCamera.cc
  ${CAM}/src/gpl/gpl.cc)
target_include_directories(kosha_vins_camera_models PUBLIC ${CAM}/include)
target_include_directories(kosha_vins_camera_models SYSTEM PUBLIC
  ${OpenCV_INCLUDE_DIRS} ${CERES_INCLUDE_DIRS} ${Boost_INCLUDE_DIRS})
target_link_libraries(kosha_vins_camera_models PUBLIC Eigen3::Eigen ${OpenCV_LIBS} ${CERES_LIBRARIES})

# The estimator of vins_estimator/CMakeLists.txt (vins_lib) with
# utility/visualization.cpp replaced by the stub that build.sh copied over it
# and without utility/CameraPoseVisualization.cpp (RViz markers).
add_library(kosha_vins_lib STATIC
  ${EST}/estimator/parameters.cpp
  ${EST}/estimator/estimator.cpp
  ${EST}/estimator/feature_manager.cpp
  ${EST}/factor/pose_local_parameterization.cpp
  ${EST}/factor/projectionTwoFrameOneCamFactor.cpp
  ${EST}/factor/projectionTwoFrameTwoCamFactor.cpp
  ${EST}/factor/projectionOneFrameTwoCamFactor.cpp
  ${EST}/factor/marginalization_factor.cpp
  ${EST}/utility/utility.cpp
  ${EST}/utility/visualization.cpp
  ${EST}/initial/solve_5pts.cpp
  ${EST}/initial/initial_aligment.cpp
  ${EST}/initial/initial_sfm.cpp
  ${EST}/initial/initial_ex_rotation.cpp
  ${EST}/featureTracker/feature_tracker.cpp)
target_include_directories(kosha_vins_lib PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/ros_shim
  ${EST})
target_link_libraries(kosha_vins_lib PUBLIC
  kosha_vins_camera_models ${OpenCV_LIBS} ${CERES_LIBRARIES} Threads::Threads)

add_executable(kosha_vins_fusion kosha_vins_fusion.cpp)
target_include_directories(kosha_vins_fusion PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../common)
target_link_libraries(kosha_vins_fusion PRIVATE kosha_vins_lib)

install(TARGETS kosha_vins_fusion RUNTIME DESTINATION bin)
