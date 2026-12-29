// Conversion of the orientation OpenVINS estimates into the orientation
// estimate.txt holds. Standard library only, so that it compiles and is
// tested without OpenVINS (test_pose.cpp).
//
// Conventions
// -----------
// OpenVINS: state->_imu->quat() is q_GtoI, a JPL quaternion stored as
//   (x, y, z, w). Its rotation matrix (ov_core::quat_2_Rot, Trawny & Roumeliotis
//   eq. 62) is
//       R_GtoI = (2 w^2 - 1) I - 2 w [v]x + 2 v v^T,      v = (x, y, z),
//   and it maps a vector given in the global frame G into the IMU frame I.
// estimate.txt: world_from_imu as a Hamilton quaternion (x, y, z, w), the
//   convention of Eigen, ROS, evo and the ground-truth files. Its matrix is
//       R_ItoG = (2 w^2 - 1) I + 2 w [v]x + 2 v v^T
//   and it maps a vector given in the IMU frame into the world frame G.
// The two formulas differ only in the sign of the [v]x term, that is, by a
// transposition. Hence the Hamilton quaternion of R_ItoG = R_GtoI^T has the
// same four numbers as the JPL quaternion q_GtoI. The runner does not rely on
// that coincidence: it takes the rotation matrix R_GtoI from the state,
// transposes it and converts the matrix (rotation_to_hamilton_xyzw); the
// test checks that both routes agree.
#pragma once

#include <cmath>

namespace kosha_openvins {

// Rotation matrix (row-major) of a JPL quaternion (x, y, z, w), exactly the
// formula of ov_core::quat_2_Rot.
inline void jpl_quat_to_rotation(const double q[4], double R[9]) {
  const double x = q[0], y = q[1], z = q[2], w = q[3];
  const double s = 2.0 * w * w - 1.0;
  // skew(v) = [0 -z y; z 0 -x; -y x 0]
  R[0] = s + 2.0 * x * x;
  R[1] = 2.0 * w * z + 2.0 * x * y;
  R[2] = -2.0 * w * y + 2.0 * x * z;
  R[3] = -2.0 * w * z + 2.0 * y * x;
  R[4] = s + 2.0 * y * y;
  R[5] = 2.0 * w * x + 2.0 * y * z;
  R[6] = 2.0 * w * y + 2.0 * z * x;
  R[7] = -2.0 * w * x + 2.0 * z * y;
  R[8] = s + 2.0 * z * z;
}

// Rotation matrix (row-major) of a Hamilton quaternion (x, y, z, w).
inline void hamilton_quat_to_rotation(const double q[4], double R[9]) {
  const double x = q[0], y = q[1], z = q[2], w = q[3];
  const double s = 2.0 * w * w - 1.0;
  R[0] = s + 2.0 * x * x;
  R[1] = -2.0 * w * z + 2.0 * x * y;
  R[2] = 2.0 * w * y + 2.0 * x * z;
  R[3] = 2.0 * w * z + 2.0 * y * x;
  R[4] = s + 2.0 * y * y;
  R[5] = -2.0 * w * x + 2.0 * y * z;
  R[6] = -2.0 * w * y + 2.0 * z * x;
  R[7] = 2.0 * w * x + 2.0 * z * y;
  R[8] = s + 2.0 * z * z;
}

inline void transpose3(const double R[9], double Rt[9]) {
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) Rt[3 * r + c] = R[3 * c + r];
}

// Hamilton quaternion (x, y, z, w), w >= 0, of a rotation matrix (row-major).
inline void rotation_to_hamilton_xyzw(const double R[9], double q[4]) {
  const double m00 = R[0], m01 = R[1], m02 = R[2];
  const double m10 = R[3], m11 = R[4], m12 = R[5];
  const double m20 = R[6], m21 = R[7], m22 = R[8];
  const double trace = m00 + m11 + m22;
  double x, y, z, w;
  if (trace > 0.0) {
    const double s = 2.0 * std::sqrt(1.0 + trace);  // 4 w
    w = 0.25 * s;
    x = (m21 - m12) / s;
    y = (m02 - m20) / s;
    z = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const double s = 2.0 * std::sqrt(1.0 + m00 - m11 - m22);  // 4 x
    w = (m21 - m12) / s;
    x = 0.25 * s;
    y = (m01 + m10) / s;
    z = (m02 + m20) / s;
  } else if (m11 > m22) {
    const double s = 2.0 * std::sqrt(1.0 + m11 - m00 - m22);  // 4 y
    w = (m02 - m20) / s;
    x = (m01 + m10) / s;
    y = 0.25 * s;
    z = (m12 + m21) / s;
  } else {
    const double s = 2.0 * std::sqrt(1.0 + m22 - m00 - m11);  // 4 z
    w = (m10 - m01) / s;
    x = (m02 + m20) / s;
    y = (m12 + m21) / s;
    z = 0.25 * s;
  }
  const double n = std::sqrt(x * x + y * y + z * z + w * w);
  const double sign = (w < 0.0) ? -1.0 : 1.0;
  q[0] = sign * x / n;
  q[1] = sign * y / n;
  q[2] = sign * z / n;
  q[3] = sign * w / n;
}

// world_from_imu (Hamilton, x y z w) from the rotation matrix R_GtoI
// (row-major) of the OpenVINS state.
inline void world_from_imu_xyzw(const double R_GtoI[9], double q[4]) {
  double R_ItoG[9];
  transpose3(R_GtoI, R_ItoG);
  rotation_to_hamilton_xyzw(R_ItoG, q);
}

}  // namespace kosha_openvins
