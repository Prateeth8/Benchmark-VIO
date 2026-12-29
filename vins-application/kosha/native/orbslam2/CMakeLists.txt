# Builds kosha_orbslam2: ORB-SLAM2 (patched checkout, see build.sh) with its
# bundled DBoW2 and g2o, the track front end (KoshaTracks.cc) and the runner,
# as one program. The viewer (Viewer.cc, FrameDrawer.cc, MapDrawer.cc) is left
# out, so Pangolin and OpenGL are not needed.
#
#   cmake -S . -B build -DORB_SLAM2_DIR=/path/to/patched/ORB_SLAM2
cmake_minimum_required(VERSION 3.10)
project(kosha_orbslam2 C CXX)

set(ORB_SLAM2_DIR "" CACHE PATH "ORB_SLAM2 checkout with patches/kosha.patch applied")
if(NOT EXISTS "${ORB_SLAM2_DIR}/src/Tracking.cc")
  message(FATAL_ERROR "ORB_SLAM2_DIR does not point to an ORB_SLAM2 checkout: '${ORB_SLAM2_DIR}'")
endif()
get_filename_component(KOSHA_COMMON_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../common" ABSOLUTE)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ORB-SLAM2 is C++11 code with a global "using namespace std" (DBoW2); C++14
# is what kosha_io.hpp needs and avoids the names C++17 adds to std.
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_C_FLAGS_RELEASE "-O3 -DNDEBUG")
# All translation units get the same flags, so Eigen's alignment assumptions
# agree between g2o and ORB-SLAM2. -march=native is off by default because the
# build folder may be reused on a pod with another CPU.
option(KOSHA_NATIVE_ARCH "Compile with -march=native" OFF)
if(KOSHA_NATIVE_ARCH)
  add_compile_options(-march=native)
endif()
add_compile_options(-w)  # upstream code is not warning-free on current compilers

find_package(OpenCV REQUIRED COMPONENTS core imgproc features2d calib3d imgcodecs)
if(OpenCV_VERSION VERSION_LESS 3.0)
  message(FATAL_ERROR "OpenCV 3 or 4 is required, found ${OpenCV_VERSION}")
endif()
find_package(Eigen3 3.1 REQUIRED NO_MODULE)
find_package(Threads REQUIRED)

set(G2O_DIR ${ORB_SLAM2_DIR}/Thirdparty/g2o)
set(DBOW2_DIR ${ORB_SLAM2_DIR}/Thirdparty/DBoW2)

# g2o includes "../../config.h"; upstream generates it into its source folder.
configure_file(${G2O_DIR}/config.h.in ${G2O_DIR}/config.h)
add_definitions(-DUNIX -DCOMPILEDWITHC11)

# The source lists are the ones of the upstream CMakeLists.txt files.
set(G2O_SOURCES
  ${G2O_DIR}/g2o/types/types_sba.cpp
  ${G2O_DIR}/g2o/types/types_six_dof_expmap.cpp
  ${G2O_DIR}/g2o/types/types_seven_dof_expmap.cpp
  ${G2O_DIR}/g2o/core/hyper_graph_action.cpp
  ${G2O_DIR}/g2o/core/hyper_graph.cpp
  ${G2O_DIR}/g2o/core/marginal_covariance_cholesky.cpp
  ${G2O_DIR}/g2o/core/matrix_structure.cpp
  ${G2O_DIR}/g2o/core/batch_stats.cpp
  ${G2O_DIR}/g2o/core/parameter.cpp
  ${G2O_DIR}/g2o/core/cache.cpp
  ${G2O_DIR}/g2o/core/optimizable_graph.cpp
  ${G2O_DIR}/g2o/core/solver.cpp
  ${G2O_DIR}/g2o/core/optimization_algorithm_factory.cpp
  ${G2O_DIR}/g2o/core/estimate_propagator.cpp
  ${G2O_DIR}/g2o/core/factory.cpp
  ${G2O_DIR}/g2o/core/sparse_optimizer.cpp
  ${G2O_DIR}/g2o/core/hyper_dijkstra.cpp
  ${G2O_DIR}/g2o/core/parameter_container.cpp
  ${G2O_DIR}/g2o/core/optimization_algorithm.cpp
  ${G2O_DIR}/g2o/core/optimization_algorithm_with_hessian.cpp
  ${G2O_DIR}/g2o/core/optimization_algorithm_levenberg.cpp
  ${G2O_DIR}/g2o/core/jacobian_workspace.cpp
  ${G2O_DIR}/g2o/core/robust_kernel.cpp
  ${G2O_DIR}/g2o/core/robust_kernel_factory.cpp
  ${G2O_DIR}/g2o/core/robust_kernel_impl.cpp
  ${G2O_DIR}/g2o/stuff/timeutil.cpp
  ${G2O_DIR}/g2o/stuff/os_specific.c
  ${G2O_DIR}/g2o/stuff/string_tools.cpp
  ${G2O_DIR}/g2o/stuff/property.cpp
)
set(DBOW2_SOURCES
  ${DBOW2_DIR}/DBoW2/BowVector.cpp
  ${DBOW2_DIR}/DBoW2/FORB.cpp
  ${DBOW2_DIR}/DBoW2/FeatureVector.cpp
  ${DBOW2_DIR}/DBoW2/ScoringObject.cpp
  ${DBOW2_DIR}/DUtils/Random.cpp
  ${DBOW2_DIR}/DUtils/Timestamp.cpp
)
set(ORB_SLAM2_SOURCES
  ${ORB_SLAM2_DIR}/src/System.cc
  ${ORB_SLAM2_DIR}/src/Tracking.cc
  ${ORB_SLAM2_DIR}/src/LocalMapping.cc
  ${ORB_SLAM2_DIR}/src/LoopClosing.cc
  ${ORB_SLAM2_DIR}/src/ORBextractor.cc
  ${ORB_SLAM2_DIR}/src/ORBmatcher.cc
  ${ORB_SLAM2_DIR}/src/Converter.cc
  ${ORB_SLAM2_DIR}/src/MapPoint.cc
  ${ORB_SLAM2_DIR}/src/KeyFrame.cc
  ${ORB_SLAM2_DIR}/src/Map.cc
  ${ORB_SLAM2_DIR}/src/Optimizer.cc
  ${ORB_SLAM2_DIR}/src/PnPsolver.cc
  ${ORB_SLAM2_DIR}/src/Frame.cc
  ${ORB_SLAM2_DIR}/src/KeyFrameDatabase.cc
  ${ORB_SLAM2_DIR}/src/Sim3Solver.cc
  ${ORB_SLAM2_DIR}/src/Initializer.cc
)

add_executable(kosha_orbslam2
  kosha_orbslam2.cc
  KoshaTracks.cc
  ${ORB_SLAM2_SOURCES}
  ${DBOW2_SOURCES}
  ${G2O_SOURCES}
)
target_include_directories(kosha_orbslam2 PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${KOSHA_COMMON_DIR}
  ${ORB_SLAM2_DIR}
  ${ORB_SLAM2_DIR}/include
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(kosha_orbslam2 PRIVATE ${OpenCV_LIBS} Eigen3::Eigen Threads::Threads)
