# kosha_dmvio: DM-VIO (patched, see patches/) and the runner in one target.
#
# Upstream's CMakeLists.txt is not used: it needs Pangolin for the dataset
# executable and builds the test suite. The source list below is the one of
# upstream's `dmvio` library at the pinned commit, without the Pangolin viewer,
# the OpenCV image display and src/live (RealSense input).
#
#   cmake -S kosha/native/dmvio -B build -DDMVIO_DIR=<patched dm-vio checkout> \
#         -DGTSAM_DIR=<gtsam install>/lib/cmake/GTSAM -DKOSHA_COMMON_DIR=kosha/native/common
cmake_minimum_required(VERSION 3.10)
project(kosha_dmvio CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)

set(DMVIO_DIR "" CACHE PATH "patched checkout of lukasvst/dm-vio")
set(KOSHA_COMMON_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../common" CACHE PATH "folder of kosha_io.hpp")
if(NOT EXISTS "${DMVIO_DIR}/src/dso/FullSystem/FullSystem.cpp")
  message(FATAL_ERROR "DMVIO_DIR=${DMVIO_DIR} is not a dm-vio checkout")
endif()
if(NOT EXISTS "${KOSHA_COMMON_DIR}/kosha_io.hpp")
  message(FATAL_ERROR "KOSHA_COMMON_DIR=${KOSHA_COMMON_DIR} does not hold kosha_io.hpp")
endif()

find_package(Eigen3 REQUIRED NO_MODULE)
find_package(Boost REQUIRED COMPONENTS system thread filesystem)
find_package(GTSAM REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(Threads REQUIRED)

set(DSO_DIR ${DMVIO_DIR}/src/dso)
set(dso_SOURCES
  ${DSO_DIR}/FullSystem/FullSystem.cpp
  ${DSO_DIR}/FullSystem/FullSystemOptimize.cpp
  ${DSO_DIR}/FullSystem/FullSystemOptPoint.cpp
  ${DSO_DIR}/FullSystem/FullSystemDebugStuff.cpp
  ${DSO_DIR}/FullSystem/FullSystemMarginalize.cpp
  ${DSO_DIR}/FullSystem/Residuals.cpp
  ${DSO_DIR}/FullSystem/CoarseTracker.cpp
  ${DSO_DIR}/FullSystem/CoarseInitializer.cpp
  ${DSO_DIR}/FullSystem/ImmaturePoint.cpp
  ${DSO_DIR}/FullSystem/HessianBlocks.cpp
  ${DSO_DIR}/FullSystem/PixelSelector2.cpp
  ${DSO_DIR}/OptimizationBackend/EnergyFunctional.cpp
  ${DSO_DIR}/OptimizationBackend/AccumulatedTopHessian.cpp
  ${DSO_DIR}/OptimizationBackend/AccumulatedSCHessian.cpp
  ${DSO_DIR}/OptimizationBackend/EnergyFunctionalStructs.cpp
  ${DSO_DIR}/util/settings.cpp
  ${DSO_DIR}/util/Undistort.cpp
  ${DSO_DIR}/util/globalCalib.cpp
  # images are read with OpenCV, nothing is displayed
  ${DSO_DIR}/IOWrapper/OpenCV/ImageRW_OpenCV.cpp
  ${DSO_DIR}/IOWrapper/ImageDisplay_dummy.cpp
)
set(dmvio_SOURCES
  ${DMVIO_DIR}/src/IMU/IMUIntegration.cpp
  ${DMVIO_DIR}/src/GTSAMIntegration/Sim3GTSAM.cpp
  ${DMVIO_DIR}/src/IMUInitialization/GravityInitializer.cpp
  ${DMVIO_DIR}/src/IMU/IMUTypes.cpp
  ${DMVIO_DIR}/src/IMU/IMUSettings.cpp
  ${DMVIO_DIR}/src/util/TimeMeasurement.cpp
  ${DMVIO_DIR}/src/util/SettingsUtil.cpp
  ${DMVIO_DIR}/src/GTSAMIntegration/BAGTSAMIntegration.cpp
  ${DMVIO_DIR}/src/IMU/CoarseIMULogic.cpp
  ${DMVIO_DIR}/src/IMU/BAIMULogic.cpp
  ${DMVIO_DIR}/src/GTSAMIntegration/PoseTransformation.cpp
  ${DMVIO_DIR}/src/GTSAMIntegration/Marginalization.cpp
  ${DMVIO_DIR}/src/GTSAMIntegration/PoseTransformationIMU.cpp
  ${DMVIO_DIR}/src/GTSAMIntegration/PoseTransformationFactor.cpp
  ${DMVIO_DIR}/src/IMUInitialization/CoarseIMUInitOptimizer.cpp
  ${DMVIO_DIR}/src/IMUInitialization/IMUInitializer.cpp
  ${DMVIO_DIR}/src/IMU/IMUUtils.cpp
  ${DMVIO_DIR}/src/IMUInitialization/IMUInitSettings.cpp
  ${DMVIO_DIR}/src/GTSAMIntegration/GTSAMUtils.cpp
  ${DMVIO_DIR}/src/GTSAMIntegration/DelayedMarginalization.cpp
  ${DMVIO_DIR}/src/IMUInitialization/PoseGraphBundleAdjustment.cpp
  ${DMVIO_DIR}/src/GTSAMIntegration/FEJValues.cpp
  ${DMVIO_DIR}/src/IMUInitialization/IMUInitializerStates.cpp
  ${DMVIO_DIR}/src/IMUInitialization/IMUInitializerLogic.cpp
  ${DMVIO_DIR}/src/IMUInitialization/IMUInitializerTransitions.cpp
  ${DMVIO_DIR}/src/GTSAMIntegration/AugmentedScatter.cpp
  ${DMVIO_DIR}/src/util/MainSettings.cpp
)

add_executable(kosha_dmvio kosha_dmvio.cpp ${dso_SOURCES} ${dmvio_SOURCES})
target_include_directories(kosha_dmvio PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${KOSHA_COMMON_DIR}
  ${DMVIO_DIR}/src
  ${DMVIO_DIR}/src/dso
  ${DMVIO_DIR}/thirdparty/Sophus
  ${DMVIO_DIR}/thirdparty/sse2neon
  ${OpenCV_INCLUDE_DIRS}
  ${Boost_INCLUDE_DIRS}
  ${YAML_CPP_INCLUDE_DIR}
)
# ENABLE_SSE is upstream's definition. KOSHA_NO_PANGOLIN selects the stand-in
# for pangolin::Var in src/util/SettingsUtil.h (patch). The Boost definition
# keeps the global _1, _2 placeholders that the DSO code uses with boost::bind.
target_compile_definitions(kosha_dmvio PRIVATE ENABLE_SSE KOSHA_NO_PANGOLIN BOOST_BIND_GLOBAL_PLACEHOLDERS)
target_compile_options(kosha_dmvio PRIVATE -w)

if(TARGET yaml-cpp::yaml-cpp)
  set(KOSHA_YAML_LIBRARIES yaml-cpp::yaml-cpp)
elseif(TARGET yaml-cpp)
  set(KOSHA_YAML_LIBRARIES yaml-cpp)
else()
  set(KOSHA_YAML_LIBRARIES ${YAML_CPP_LIBRARIES})
endif()
# gtsam is an imported target that carries its include directories (Eigen,
# Boost) and definitions.
target_link_libraries(kosha_dmvio PRIVATE
  gtsam Eigen3::Eigen ${Boost_LIBRARIES} ${KOSHA_YAML_LIBRARIES} ${OpenCV_LIBS} Threads::Threads)

install(TARGETS kosha_dmvio RUNTIME DESTINATION bin)
