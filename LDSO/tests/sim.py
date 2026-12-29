"""Synthetic stereo + IMU data for the CPU-only tests: a walk around a room
with the Aria rig geometry, noisy IMU samples with biases and noisy track
observations with a few outliers. No images, no networks."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from kosha_ldso.calibration import Rig, TUNED_IMU_NOISE, quat_xyzw_to_matrix
from kosha_ldso.imu import GRAVITY, ImuData


def aria_rig() -> Rig:
    """Geometry of the LaMAria pinhole calibration (R_01_easy)."""
    def pose(q, t):
        T = np.eye(4)
        T[:3, :3] = quat_xyzw_to_matrix(q)
        T[:3, 3] = t
        return T

    noise = dict(TUNED_IMU_NOISE, update_rate=1000.0)
    return Rig(
        K=[(241.605, 241.605, 382.429, 286.530), (241.327, 241.327, 380.415, 284.052)],
        size=[(758, 572), (757, 569)],
        T_b_c=[pose([0.78720, 0.08408, -0.05362, 0.60859], [0.01678, -0.10893, 0.07606]),
               pose([0.99699, 0.01267, -0.07642, 0.00264], [-0.00211, -0.00018, -0.00636])],
        imu_noise=noise, imu_noise_source="tuned",
    )


class Simulation:
    def __init__(self, duration_s=40.0, laps=1.0, cam_hz=20.0, imu_hz=1000.0, seed=0,
                 num_points=6000, pixel_noise=0.5, outlier_ratio=0.02,
                 max_tracks=350, track_life=8.0, start_moving=False):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.rig = aria_rig()
        self.pixel_noise, self.outlier_ratio = pixel_noise, outlier_ratio
        self.max_tracks, self.track_life = max_tracks, track_life
        self.duration, self.laps, self.start_moving = duration_s, laps, start_moving

        # A rotation that puts the camera pair roughly level, looking along +x.
        R_b_c0 = self.rig.T_b_c[0][:3, :3]
        level = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # world <- cam
        self.R_w_b0 = level @ R_b_c0.T

        # IMU
        dt = 1.0 / imu_hz
        t = np.arange(0.0, duration_s + 0.2, dt)
        eps = 1e-4
        acc_w = (self.position(t + eps) - 2 * self.position(t) + self.position(t - eps)) / eps**2
        R = self.rotation(t)
        R2 = self.rotation(t + eps)
        omega = Rotation.from_matrix(np.transpose(R, (0, 2, 1)) @ R2).as_rotvec() / eps
        f = np.einsum("nji,nj->ni", R, acc_w + np.array([0.0, 0.0, GRAVITY]))
        self.bias_acc = np.array([0.05, -0.08, 0.03])
        self.bias_gyro = np.array([0.004, -0.003, 0.002])
        n = self.rig.imu_noise
        sd = np.sqrt(imu_hz)
        accel = f + self.bias_acc + rng.normal(0, 0.2 * n["accelerometer_noise_density"] * sd, f.shape)
        gyro = omega + self.bias_gyro + rng.normal(0, 0.2 * n["gyroscope_noise_density"] * sd, f.shape)
        self.t0_ns = 1_000_000_000_000
        self.imu = ImuData(self.t0_ns + np.round(t * 1e9).astype(np.int64), gyro, accel)

        # frames
        self.frame_t = np.arange(0.05, duration_s, 1.0 / cam_hz)
        self.frame_t_ns = self.t0_ns + np.round(self.frame_t * 1e9).astype(np.int64)
        self.gt_pos = self.position(self.frame_t)
        self.gt_rot = self.rotation(self.frame_t)

        # points on the walls, floor and ceiling of a 12 x 12 x 3.2 m room
        pts = rng.uniform([-6, -6, -1.6], [6, 6, 1.6], (num_points, 3))
        face = rng.integers(0, 6, num_points)
        for axis, value, sel in ((0, -6, 0), (0, 6, 1), (1, -6, 2), (1, 6, 3), (2, -1.6, 4), (2, 1.6, 5)):
            pts[face == sel, axis] = value
        self.points = pts
        self._alive: dict = {}  # point index -> track id
        self._next_id = 0

    def _phase(self, t):
        t = np.asarray(t, dtype=np.float64)
        if self.start_moving:
            return 2 * np.pi * self.laps * t / self.duration
        # smooth start from rest
        s = np.clip(t / 3.0, 0.0, 1.0)
        ramp = np.where(t < 3.0, 3.0 * (s**3 - 0.5 * s**4), t - 1.5)
        return 2 * np.pi * self.laps * ramp / (self.duration - 1.5)

    def position(self, t):
        a = self._phase(t)
        t = np.asarray(t, dtype=np.float64)
        return np.stack([3.0 * np.cos(a) - 3.0, 3.0 * np.sin(a),
                         0.04 * np.sin(2 * np.pi * 1.8 * t) * np.clip(t / 3.0, 0, 1)], axis=-1)

    def rotation(self, t):
        a = self._phase(t)
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        yaw = np.atleast_1d(a) + np.pi / 2 + 0.25 * np.sin(0.7 * t)
        pitch = 0.08 * np.sin(1.1 * t)
        roll = 0.05 * np.sin(1.7 * t + 0.3)
        return Rotation.from_euler("ZYX", np.stack([yaw, pitch, roll], axis=1)).as_matrix() @ self.R_w_b0

    def pose(self, i):
        T = np.eye(4)
        T[:3, :3] = self.gt_rot[i]
        T[:3, 3] = self.gt_pos[i]
        return T

    def visible(self, i, cam):
        T_c_w = np.linalg.inv(self.pose(i) @ self.rig.T_b_c[cam])
        pc = self.points @ T_c_w[:3, :3].T + T_c_w[:3, 3]
        px, ok = self.rig.project(cam, pc)
        w, h = self.rig.size[cam]
        ok &= (pc[:, 2] > 0.3) & (px[:, 0] > 4) & (px[:, 0] < w - 5) & (px[:, 1] > 4) & (px[:, 1] < h - 5)
        return px, ok

    def observe(self, i):
        """Tracks of frame i: (ids0, pts0, ids1, pts1). Tracks end at random
        (mean life `track_life` frames) and when the point leaves cam0."""
        rng = self.rng
        px0, ok0 = self.visible(i, 0)
        px1, ok1 = self.visible(i, 1)
        for p in list(self._alive):
            if not ok0[p] or rng.random() < 1.0 / self.track_life:
                del self._alive[p]
        free = np.nonzero(ok0)[0]
        rng.shuffle(free)
        for p in free:
            if len(self._alive) >= self.max_tracks:
                break
            if p not in self._alive:
                self._alive[int(p)] = self._next_id
                self._next_id += 1
        idx = np.array(sorted(self._alive), dtype=np.int64)
        ids = np.array([self._alive[int(p)] for p in idx], dtype=np.int64)
        pts0 = px0[idx] + rng.normal(0, self.pixel_noise, (len(idx), 2))
        bad = rng.random(len(idx)) < self.outlier_ratio
        pts0[bad] += rng.uniform(-25, 25, (int(bad.sum()), 2))
        s = ok1[idx] & (rng.random(len(idx)) < 0.8)
        pts1 = px1[idx][s] + rng.normal(0, self.pixel_noise, (int(s.sum()), 2))
        self._last = (idx, ids, pts0)
        return ids, pts0, ids[s], pts1

    def features(self):
        """Stand-in for the DISK features of the last observed frame: the
        tracked points, each tagged with the index of its 3D point."""
        idx, ids, pts0 = self._last
        return {"kpts": pts0.astype(np.float32), "ids": ids.copy(), "point": idx.copy(),
                "size": self.rig.size[0]}

    def match(self, old, new, threshold_px=2.0):
        """Stand-in for LightGlue + MAGSAC++: features of the same 3D point
        match; one match in twenty is wrong."""
        _, a, b = np.intersect1d(old["point"], new["point"], return_indices=True)
        wrong = self.rng.random(len(a)) < 0.05
        b = b.copy()
        b[wrong] = self.rng.integers(0, len(new["point"]), int(wrong.sum()))
        return a, b, len(a)
