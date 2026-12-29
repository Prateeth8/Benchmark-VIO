// Stand-in for <ros/time.h>: a time stamp that holds seconds as a double,
// which is all the estimator does with ros::Time (it builds one from the
// image time and reads it back with toSec()).
#pragma once

namespace ros {

class Time {
 public:
  Time() : sec_(0.0) {}
  explicit Time(double seconds) : sec_(seconds) {}
  double toSec() const { return sec_; }

 private:
  double sec_;
};

}  // namespace ros
