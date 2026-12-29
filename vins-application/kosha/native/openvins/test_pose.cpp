// Test of kosha_pose.hpp (standard library only). build.sh compiles and runs
// it before the runner is installed; it returns nonzero on a failure.
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "kosha_pose.hpp"

static int failures = 0;

static void expect_near(double a, double b, double tol, const char *what) {
  if (!(std::fabs(a - b) <= tol)) {
    std::fprintf(stderr, "FAIL %s: %.12f vs %.12f\n", what, a, b);
    ++failures;
  }
}

// xorshift, so that the test does not depend on the C library's rand()
static double uniform(unsigned long long &state) {
  state ^= state << 13;
  state ^= state >> 7;
  state ^= state << 17;
  return static_cast<double>(state % 2000001ULL) / 1000000.0 - 1.0;  // [-1, 1]
}

int main() {
  using namespace kosha_openvins;

  // 1. A known case. The IMU frame is the world frame turned by +90 degrees
  //    about the world z axis, so the IMU x axis points along world y:
  //    R_ItoG = [0 -1 0; 1 0 0; 0 0 1], Hamilton q = (0, 0, sin 45, cos 45).
  {
    const double h = std::sqrt(0.5);
    const double R_ItoG[9] = {0, -1, 0, 1, 0, 0, 0, 0, 1};
    double R_GtoI[9], q[4];
    transpose3(R_ItoG, R_GtoI);
    world_from_imu_xyzw(R_GtoI, q);
    expect_near(q[0], 0.0, 1e-12, "known qx");
    expect_near(q[1], 0.0, 1e-12, "known qy");
    expect_near(q[2], h, 1e-12, "known qz");
    expect_near(q[3], h, 1e-12, "known qw");
    // The JPL quaternion q_GtoI OpenVINS holds for this attitude has the
    // same numbers.
    double R_from_jpl[9];
    jpl_quat_to_rotation(q, R_from_jpl);
    for (int i = 0; i < 9; ++i) expect_near(R_from_jpl[i], R_GtoI[i], 1e-12, "known JPL matrix");
  }

  // 2. Random attitudes, including w near 0 and negative w.
  unsigned long long seed = 88172645463325252ULL;
  for (int k = 0; k < 2000; ++k) {
    double q_jpl[4];
    double n = 0;
    for (int i = 0; i < 4; ++i) {
      q_jpl[i] = uniform(seed);
      n += q_jpl[i] * q_jpl[i];
    }
    if (k % 10 == 0) q_jpl[3] *= 1e-4;  // exercise the branches without a dominant w
    n = 0;
    for (int i = 0; i < 4; ++i) n += q_jpl[i] * q_jpl[i];
    n = std::sqrt(n);
    if (n < 1e-3) continue;
    for (int i = 0; i < 4; ++i) q_jpl[i] /= n;

    double R_GtoI[9], R_ItoG[9], q[4], R_check[9];
    jpl_quat_to_rotation(q_jpl, R_GtoI);
    transpose3(R_GtoI, R_ItoG);
    world_from_imu_xyzw(R_GtoI, q);

    // (a) the result is a unit Hamilton quaternion of R_ItoG
    hamilton_quat_to_rotation(q, R_check);
    for (int i = 0; i < 9; ++i) expect_near(R_check[i], R_ItoG[i], 1e-9, "Hamilton matrix");
    expect_near(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3], 1.0, 1e-12, "unit norm");
    // (b) it equals the JPL quaternion up to the common sign
    const double sign = (q_jpl[0] * q[0] + q_jpl[1] * q[1] + q_jpl[2] * q[2] + q_jpl[3] * q[3]) < 0 ? -1.0 : 1.0;
    for (int i = 0; i < 4; ++i) expect_near(sign * q_jpl[i], q[i], 1e-9, "same numbers as JPL");
    // (c) R_GtoI * R_ItoG = I
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) {
        double v = 0;
        for (int j = 0; j < 3; ++j) v += R_GtoI[3 * r + j] * R_ItoG[3 * j + c];
        expect_near(v, r == c ? 1.0 : 0.0, 1e-9, "orthonormal");
      }
  }

  if (failures) {
    std::fprintf(stderr, "test_pose: %d failures\n", failures);
    return EXIT_FAILURE;
  }
  std::printf("test_pose: ok\n");
  return EXIT_SUCCESS;
}
