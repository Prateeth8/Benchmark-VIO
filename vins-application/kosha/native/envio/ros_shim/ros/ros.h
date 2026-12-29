// Stand-in for <ros/ros.h>: the few ROS names EnVIO's filter and image
// preprocessor use, without ROS. Standard library only.
//
//  * ros::Time / ros::Duration: now() is a monotonic wall clock (EnVIO uses it
//    for timing printouts and for the time limit of the iterated update).
//  * ros::NodeHandle: getParam() / param() read from one global table of
//    "name -> text" that the runner fills from its configuration file
//    (envio_config.txt). The names are the ROS parameter names EnVIO asks
//    for, e.g. "/envio_node/cam0/intrinsics".
//  * ROS_INFO / ROS_WARN go to std::cout, ROS_ERROR to std::cerr.
#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ros {

struct Duration {
  double sec_ = 0.0;
  Duration() {}
  explicit Duration(double s) : sec_(s) {}
  double toSec() const { return sec_; }
};

struct Time {
  double sec_ = 0.0;
  Time() {}
  explicit Time(double s) : sec_(s) {}
  double toSec() const { return sec_; }
  static Time now() {
    using clock = std::chrono::steady_clock;
    return Time(std::chrono::duration<double>(clock::now().time_since_epoch()).count());
  }
};

inline Duration operator-(const Time &a, const Time &b) { return Duration(a.sec_ - b.sec_); }

// The parameter table: full parameter name -> value text (numbers separated
// by spaces for a list).
inline std::map<std::string, std::string> &kosha_param_table() {
  static std::map<std::string, std::string> table;
  return table;
}

namespace kosha_detail {

inline bool parse(const std::string &text, std::string &out) {
  out = text;
  return true;
}
inline bool parse(const std::string &text, double &out) {
  char *end = nullptr;
  const double v = std::strtod(text.c_str(), &end);
  if (end == text.c_str()) return false;
  out = v;
  return true;
}
inline bool parse(const std::string &text, int &out) {
  double v = 0;
  if (!parse(text, v)) return false;
  out = static_cast<int>(v);
  return true;
}
inline bool parse(const std::string &text, bool &out) {
  if (text == "true" || text == "True" || text == "1") { out = true; return true; }
  if (text == "false" || text == "False" || text == "0") { out = false; return true; }
  return false;
}
template <typename T>
inline bool parse(const std::string &text, std::vector<T> &out) {
  std::vector<T> values;
  std::stringstream ss(text);
  std::string item;
  while (ss >> item) {
    T v;
    if (!parse(item, v)) return false;
    values.push_back(v);
  }
  out = values;
  return true;
}

}  // namespace kosha_detail

class NodeHandle {
 public:
  // A parameter without a default must exist: EnVIO does not check the
  // result of getParam() and would index an empty vector.
  template <typename T>
  bool getParam(const std::string &name, T &value) const {
    const std::map<std::string, std::string> &table = kosha_param_table();
    auto it = table.find(name);
    if (it == table.end())
      throw std::runtime_error("configuration: parameter " + name + " is missing");
    if (!kosha_detail::parse(it->second, value))
      throw std::runtime_error("configuration: cannot read parameter " + name + " = " + it->second);
    return true;
  }

  template <typename T>
  bool param(const std::string &name, T &value, const T &fallback) const {
    const std::map<std::string, std::string> &table = kosha_param_table();
    auto it = table.find(name);
    if (it == table.end()) {
      value = fallback;
      return false;
    }
    if (!kosha_detail::parse(it->second, value))
      throw std::runtime_error("configuration: cannot read parameter " + name + " = " + it->second);
    return true;
  }
};

}  // namespace ros

// ROS_INFO and ROS_WARN write to std::cout like EnVIO's own per-image
// printouts, so the runner can silence all of them together (verbose=0).
#define ROS_INFO(...)                                         \
  do {                                                        \
    char kosha_buf_[1024];                                    \
    std::snprintf(kosha_buf_, sizeof(kosha_buf_), __VA_ARGS__); \
    std::cout << kosha_buf_ << std::endl;                     \
  } while (0)
#define ROS_WARN(...)                                         \
  do {                                                        \
    char kosha_buf_[1024];                                    \
    std::snprintf(kosha_buf_, sizeof(kosha_buf_), __VA_ARGS__); \
    std::cout << "[warn] " << kosha_buf_ << std::endl;        \
  } while (0)
#define ROS_ERROR(...)                                        \
  do {                                                        \
    char kosha_buf_[1024];                                    \
    std::snprintf(kosha_buf_, sizeof(kosha_buf_), __VA_ARGS__); \
    std::cerr << "[error] " << kosha_buf_ << std::endl;       \
  } while (0)
