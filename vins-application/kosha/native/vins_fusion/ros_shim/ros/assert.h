// Stand-in for <ros/assert.h>. A failed assertion prints where it failed and
// aborts, also in a release build (ROS behaves the same unless NDEBUG is set;
// here the checks stay on because an offline run should not continue with a
// broken state).
#pragma once

#include <cstdio>
#include <cstdlib>

#include "ros/console.h"  // as in ROS, where assert.h brings the logging macros

#define ROS_BREAK()                                                              \
  do {                                                                           \
    std::fprintf(stderr, "[vins fatal] ROS_BREAK at %s:%d\n", __FILE__, __LINE__); \
    std::abort();                                                                \
  } while (0)

#define ROS_ASSERT(cond)                                                          \
  do {                                                                            \
    if (!(cond)) {                                                                \
      std::fprintf(stderr, "[vins fatal] assertion failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::abort();                                                               \
    }                                                                             \
  } while (0)

#define ROS_ASSERT_MSG(cond, ...)                                                 \
  do {                                                                            \
    if (!(cond)) {                                                                \
      std::fprintf(stderr, "[vins fatal] assertion failed at %s:%d: %s: ", __FILE__, __LINE__, #cond); \
      std::fprintf(stderr, __VA_ARGS__);                                          \
      std::fputc('\n', stderr);                                                   \
      std::abort();                                                               \
    }                                                                             \
  } while (0)
