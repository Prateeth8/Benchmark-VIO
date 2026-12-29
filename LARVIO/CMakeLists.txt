cmake_minimum_required(VERSION 3.10)

set(CMAKE_BUILD_TYPE "Release")
# C++17: required by Ceres 2.2 (Ubuntu 24.04); Ceres 2.0 (Ubuntu 22.04) needs C++14.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

project(larvio)

set(CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake)
#set(EXECUTABLE_OUTPUT_PATH ${PROJECT_SOURCE_DIR}/bin)

# The viewer app (app/larvioMain.cpp) needs Pangolin and a display. The app
# without a window (app/larvioTracks.cpp) does not.
option(LARVIO_BUILD_VIEWER "Build the Pangolin viewer app (larvio)" ON)

find_package(OpenCV REQUIRED)
find_package(Boost REQUIRED)
# Config mode first, so that the Eigen3::Eigen target Ceres 2 links to exists;
# the module in cmake/ only sets variables.
find_package(Eigen3 QUIET NO_MODULE)
if(NOT Eigen3_FOUND)
    find_package(Eigen3 REQUIRED)
endif()
if(NOT EIGEN3_INCLUDE_DIR AND TARGET Eigen3::Eigen)
    get_target_property(EIGEN3_INCLUDE_DIR Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
endif()
find_package(Ceres REQUIRED)

find_package(SuiteSparse QUIET)
if(NOT SUITESPARSE_FOUND)
    # Newer SuiteSparse layouts the module in cmake/ does not know: the
    # estimator only needs SPQR and CHOLMOD (Eigen/SPQRSupport).
    find_library(LARVIO_SPQR_LIBRARY spqr)
    find_library(LARVIO_CHOLMOD_LIBRARY cholmod)
    find_path(LARVIO_SUITESPARSE_INCLUDE_DIR SuiteSparseQR.hpp PATH_SUFFIXES suitesparse)
    if(NOT LARVIO_SPQR_LIBRARY OR NOT LARVIO_CHOLMOD_LIBRARY OR NOT LARVIO_SUITESPARSE_INCLUDE_DIR)
        message(FATAL_ERROR "SuiteSparse (SPQR, CHOLMOD) not found; install libsuitesparse-dev")
    endif()
    set(SUITESPARSE_LIBRARIES ${LARVIO_SPQR_LIBRARY} ${LARVIO_CHOLMOD_LIBRARY})
    set(SUITESPARSE_INCLUDE_DIRS ${LARVIO_SUITESPARSE_INCLUDE_DIR})
endif()

if(LARVIO_BUILD_VIEWER)
    find_package(Pangolin QUIET)
    if(NOT Pangolin_FOUND)
        message(STATUS "Pangolin not found: the viewer app (larvio) is not built")
        set(LARVIO_BUILD_VIEWER OFF)
    endif()
endif()

include_directories(
    ${PROJECT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
    ${SUITESPARSE_INCLUDE_DIRS}
    ${CERES_INCLUDE_DIRS}
    ${Boost_INCLUDE_DIR}
    ${EIGEN3_INCLUDE_DIR}
)

# Image processor
add_library(image_processor
    ${PROJECT_SOURCE_DIR}/src/image_processor.cpp
    ${PROJECT_SOURCE_DIR}/src/ORBDescriptor.cpp
)
target_link_libraries(image_processor
    ${OpenCV_LIBRARIES}
)

# Initializer
# -- Static Initializer
add_library(staticInitializer
    ${PROJECT_SOURCE_DIR}/src/StaticInitializer.cpp
)
target_link_libraries(staticInitializer
    ${SUITESPARSE_LIBRARIES}
)
# -- Dynamic Initializer
add_library(dynamicInitializer
    ${PROJECT_SOURCE_DIR}/src/StaticInitializer.cpp
    ${PROJECT_SOURCE_DIR}/src/DynamicInitializer.cpp
    ${PROJECT_SOURCE_DIR}/src/feature_manager.cpp
    ${PROJECT_SOURCE_DIR}/src/initial_alignment.cpp
    ${PROJECT_SOURCE_DIR}/src/initial_sfm.cpp
    ${PROJECT_SOURCE_DIR}/src/solve_5pts.cpp
)
target_link_libraries(dynamicInitializer
    ${SUITESPARSE_LIBRARIES}
    ${CERES_LIBRARIES}
    ${OpenCV_LIBRARIES}
)
# -- Flexible Initializer
add_library(flexibleInitializer
    ${PROJECT_SOURCE_DIR}/src/FlexibleInitializer.cpp
)
target_link_libraries(flexibleInitializer
    staticInitializer
    dynamicInitializer
)

# Estimator
add_library(estimator
    ${PROJECT_SOURCE_DIR}/src/larvio.cpp
)
target_link_libraries(estimator
    flexibleInitializer
    ${SUITESPARSE_LIBRARIES}
    ${OpenCV_LIBRARIES}
)

# App: viewer, with LARVIO's own front end
if(LARVIO_BUILD_VIEWER)
    add_executable(larvio app/larvioMain.cpp)
    target_include_directories(larvio PRIVATE ${Pangolin_INCLUDE_DIRS})
    target_link_libraries(larvio
        image_processor
        estimator
        ${OpenCV_LIBS}
        ${Pangolin_LIBRARIES}
    )
endif()

# App: no window, feature tracks from an external front end (track file)
add_executable(larvio_tracks app/larvioTracks.cpp)
target_link_libraries(larvio_tracks
    estimator
    ${OpenCV_LIBS}
)

# Test of the track feed (standard library only)
add_executable(test_track_feed tests/test_track_feed.cpp)
enable_testing()
add_test(NAME track_feed COMMAND test_track_feed)
