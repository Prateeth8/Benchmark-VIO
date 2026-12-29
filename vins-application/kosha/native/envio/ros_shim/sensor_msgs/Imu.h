// Stand-in for <sensor_msgs/Imu.h>: the fields EnVIO reads.
#pragma once

#include <memory>

#include <std_msgs/Header.h>

namespace sensor_msgs {

struct KoshaVector3 {
  double x = 0, y = 0, z = 0;
};

struct Imu {
  std_msgs::Header header;
  KoshaVector3 angular_velocity;     // rad/s
  KoshaVector3 linear_acceleration;  // m/s^2
};

typedef std::shared_ptr<Imu> ImuPtr;
typedef std::shared_ptr<const Imu> ImuConstPtr;

}  // namespace sensor_msgs
