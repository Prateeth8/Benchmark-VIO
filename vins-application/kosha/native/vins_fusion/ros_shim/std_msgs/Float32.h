// Stand-in for <std_msgs/Float32.h> (estimator.h includes it and does not use it).
#pragma once

namespace std_msgs {

struct Float32 {
  float data = 0.0f;
};

}  // namespace std_msgs
