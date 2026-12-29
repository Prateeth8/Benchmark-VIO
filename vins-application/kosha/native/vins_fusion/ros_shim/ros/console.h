// Stand-in for <ros/console.h>: the logging macros the VINS-Fusion estimator
// uses, without ROS. INFO, WARN and ERROR go to stderr; DEBUG is compiled out
// (the arguments are not evaluated, as in a ROS build above the debug level).
#pragma once

#include <cstdarg>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>

namespace kosha_ros {

inline void log(const char *level, const char *format, ...) {
  std::fprintf(stderr, "[vins %s] ", level);
  va_list args;
  va_start(args, format);
  std::vfprintf(stderr, format, args);
  va_end(args);
  std::fputc('\n', stderr);
}

inline void log_string(const char *level, const std::string &text) {
  std::fprintf(stderr, "[vins %s] %s\n", level, text.c_str());
}

}  // namespace kosha_ros

#define ROS_DEBUG(...) ((void)0)
#define ROS_DEBUG_STREAM(args) ((void)0)
#define ROS_INFO(...) ::kosha_ros::log("info", __VA_ARGS__)
#define ROS_WARN(...) ::kosha_ros::log("warn", __VA_ARGS__)
#define ROS_ERROR(...) ::kosha_ros::log("error", __VA_ARGS__)

#define KOSHA_ROS_STREAM(level, args)            \
  do {                                           \
    std::ostringstream kosha_ros_stream;         \
    kosha_ros_stream << args;                    \
    ::kosha_ros::log_string(level, kosha_ros_stream.str()); \
  } while (0)

#define ROS_INFO_STREAM(args) KOSHA_ROS_STREAM("info", args)
#define ROS_WARN_STREAM(args) KOSHA_ROS_STREAM("warn", args)
#define ROS_ERROR_STREAM(args) KOSHA_ROS_STREAM("error", args)
