# Build of the MSCKF without ROS: the filter (src/msckf_core.cpp) as the
# Python module pymsckf. The catkin build in ../CMakeLists.txt is unchanged.
#
#   cmake -S standalone -B <build dir> -DCMAKE_BUILD_TYPE=Release \
#         -Dpybind11_DIR=$(python -m pybind11 --cmakedir) -DPython_EXECUTABLE=$(command -v python)
#   cmake --build <build dir> -j
#
# Needs Eigen 3, SuiteSparse (SPQR, CHOLMOD) and the Boost headers:
#   apt-get install libeigen3-dev libsuitesparse-dev libboost-dev
cmake_minimum_required(VERSION 3.18)
project(msckf_vio_standalone CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(MSCKF_ROOT "${CMAKE_CURRENT_LIST_DIR}/..")
list(APPEND CMAKE_MODULE_PATH "${MSCKF_ROOT}/cmake")

find_package(Eigen3 REQUIRED)
find_package(Boost REQUIRED)
find_package(SuiteSparse QUIET)
if(NOT SUITESPARSE_FOUND)
  # The find module of this package predates current SuiteSparse layouts;
  # only SPQR and CHOLMOD are used here.
  find_path(MSCKF_SPQR_INCLUDE_DIR SuiteSparseQR.hpp PATH_SUFFIXES suitesparse)
  find_library(MSCKF_SPQR_LIBRARY spqr)
  find_library(MSCKF_CHOLMOD_LIBRARY cholmod)
  if(NOT MSCKF_SPQR_INCLUDE_DIR OR NOT MSCKF_SPQR_LIBRARY OR NOT MSCKF_CHOLMOD_LIBRARY)
    message(FATAL_ERROR "SuiteSparse (SPQR, CHOLMOD) not found: apt-get install libsuitesparse-dev")
  endif()
  set(SUITESPARSE_INCLUDE_DIRS ${MSCKF_SPQR_INCLUDE_DIR})
  set(SUITESPARSE_LIBRARIES ${MSCKF_SPQR_LIBRARY} ${MSCKF_CHOLMOD_LIBRARY})
endif()
message(STATUS "SuiteSparse: ${SUITESPARSE_LIBRARIES}")
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

if(TARGET Eigen3::Eigen)
  get_target_property(MSCKF_EIGEN_INCLUDE_DIRS Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
else()
  set(MSCKF_EIGEN_INCLUDE_DIRS ${EIGEN3_INCLUDE_DIR})
endif()

pybind11_add_module(pymsckf
  "${MSCKF_ROOT}/python/pymsckf.cpp"
  "${MSCKF_ROOT}/src/msckf_core.cpp"
)
target_include_directories(pymsckf PRIVATE
  "${MSCKF_ROOT}/include"
  ${MSCKF_EIGEN_INCLUDE_DIRS}
  ${Boost_INCLUDE_DIRS}
  ${SUITESPARSE_INCLUDE_DIRS}
)
target_link_libraries(pymsckf PRIVATE ${SUITESPARSE_LIBRARIES})

# The module is written next to the Python code that imports it.
set(MSCKF_PYTHON_OUTPUT_DIR "${MSCKF_ROOT}/benchmark" CACHE PATH
  "Directory that receives the pymsckf module")
set_target_properties(pymsckf PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${MSCKF_PYTHON_OUTPUT_DIR}")
