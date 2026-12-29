"""IMU samples: slicing between image times and the initial attitude."""

from __future__ import annotations

from typing import Tuple

import numpy as np

GRAVITY = 9.81  # m/s^2; the world z axis points up


class ImuData:
    """Gyroscope [rad/s] and accelerometer [m/s^2] samples with timestamps [ns]."""

    def __init__(self, t_ns: np.ndarray, gyro: np.ndarray, accel: np.ndarray):
        self.t_ns = np.asarray(t_ns, dtype=np.int64)
        self.gyro = np.asarray(gyro, dtype=np.float64)
        self.accel = np.asarray(accel, dtype=np.float64)
        if not (len(self.t_ns) == len(self.gyro) == len(self.accel)) or len(self.t_ns) < 2:
            raise ValueError("IMU arrays are empty or differ in length")

    def covers(self, t0_ns: int, t1_ns: int) -> bool:
        return bool(self.t_ns[0] <= t0_ns and self.t_ns[-1] >= t1_ns)

    def _at(self, t_ns: int) -> Tuple[np.ndarray, np.ndarray]:
        """Linearly interpolated (gyro, accel) at one instant."""
        j = int(np.searchsorted(self.t_ns, t_ns, side="right"))
        j = min(max(j, 1), len(self.t_ns) - 1)
        ta, tb = self.t_ns[j - 1], self.t_ns[j]
        a = 0.0 if tb == ta else min(max((t_ns - ta) / float(tb - ta), 0.0), 1.0)
        return ((1 - a) * self.gyro[j - 1] + a * self.gyro[j],
                (1 - a) * self.accel[j - 1] + a * self.accel[j])

    def segments(self, t0_ns: int, t1_ns: int):
        """Split (t0, t1] into steps between consecutive samples.

        Returns (dt [s] (M,), gyro (M,3), accel (M,3)); each step carries the
        mean of the measurements at its two ends (trapezoidal rule), with the
        values at t0 and t1 interpolated.
        """
        if t1_ns <= t0_ns:
            return np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3))
        lo = int(np.searchsorted(self.t_ns, t0_ns, side="right"))
        hi = int(np.searchsorted(self.t_ns, t1_ns, side="left"))
        g0, a0 = self._at(t0_ns)
        g1, a1 = self._at(t1_ns)
        t = np.concatenate(([t0_ns], self.t_ns[lo:hi], [t1_ns])).astype(np.float64)
        g = np.vstack([g0[None], self.gyro[lo:hi], g1[None]])
        a = np.vstack([a0[None], self.accel[lo:hi], a1[None]])
        dt = np.diff(t) * 1e-9
        keep = dt > 0
        return dt[keep], (0.5 * (g[:-1] + g[1:]))[keep], (0.5 * (a[:-1] + a[1:]))[keep]

    def integrate_into(self, pim, t0_ns: int, t1_ns: int) -> float:
        """Add the samples of (t0, t1] to a GTSAM preintegration. Returns the
        peak angular rate [rad/s] of the interval."""
        dt, gyro, accel = self.segments(t0_ns, t1_ns)
        for k in range(len(dt)):
            pim.integrateMeasurement(accel[k], gyro[k], float(dt[k]))
        return float(np.linalg.norm(gyro, axis=1).max()) if len(dt) else 0.0

    def mean_accel(self, t_ns: int, window_s: float = 0.25) -> Tuple[np.ndarray, float]:
        """Mean accelerometer reading around t and the standard deviation of
        its norm (large when the device is being moved)."""
        half = int(window_s * 0.5e9)
        lo = int(np.searchsorted(self.t_ns, t_ns - half, side="left"))
        hi = int(np.searchsorted(self.t_ns, t_ns + half, side="right"))
        if hi - lo < 2:
            lo, hi = max(0, lo - 1), min(len(self.t_ns), lo + 2)
        a = self.accel[lo:hi]
        return a.mean(axis=0), float(np.linalg.norm(a, axis=1).std())


def attitude_from_accel(accel_body: np.ndarray) -> np.ndarray:
    """Rotation world <- body with the measured specific force on world +z
    (z up, so gravity is (0, 0, -g)). The heading is arbitrary: the rotation
    is the shortest one that aligns the two directions."""
    f = np.asarray(accel_body, dtype=np.float64)
    f = f / np.linalg.norm(f)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(f, z)
    s, c = np.linalg.norm(v), float(f @ z)
    if s < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))
