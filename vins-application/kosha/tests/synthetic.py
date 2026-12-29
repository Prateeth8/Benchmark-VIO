"""A small synthetic recording in the LaMAria ASL layout, for the tests.

A two-camera rig (camera 1 turned 75 degrees about the vertical axis, like
Aria) moves through a cloud of points. Besides the files it returns the true
motion, so that tests can compare against it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

W, H, F = 320, 240, 150.0


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def quat_xyzw(R):
    from kosha_frontend.calibration import matrix_to_quat

    return matrix_to_quat(R)


def rig():
    """T_imu_cam of the two cameras."""
    T0 = np.eye(4)
    T0[:3, :3] = rot_x(0.1)
    T0[:3, 3] = [0.01, 0.02, 0.0]
    T1 = np.eye(4)
    T1[:3, :3] = T0[:3, :3] @ rot_y(np.radians(75.0))
    T1[:3, 3] = [0.12, 0.02, 0.0]
    return [T0, T1]


def poses(n, rate=10.0):
    """World_from_imu poses: forward motion with a gentle turn and bobbing."""
    out = []
    for k in range(n):
        t = k / rate
        R = rot_y(0.15 * t) @ rot_x(0.03 * np.sin(2.0 * t))
        p = np.array([0.6 * np.sin(0.3 * t), 0.05 * np.sin(3.0 * t), 0.8 * t])
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, p
        out.append(T)
    return out


def landmarks(count=3000, seed=0):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(-25, 25, count), rng.uniform(-6, 6, count), rng.uniform(-10, 40, count)])


def project(T_w_i, T_i_c, pts):
    """Pixels and validity of world points in one camera."""
    T_c_w = np.linalg.inv(T_w_i @ T_i_c)
    pc = pts @ T_c_w[:3, :3].T + T_c_w[:3, 3]
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = F * pc[:, 0] / z + (W - 1) / 2.0
        v = F * pc[:, 1] / z + (H - 1) / 2.0
    ok = (z > 0.5) & (z < 30) & (u >= 6) & (u <= W - 7) & (v >= 6) & (v <= H - 7)
    return np.column_stack([u, v]), ok


def write_sequence(root, n=12, rate=10.0, t0_ns=5_000_000_000, with_gt=True, gt_sensor="imu"):
    """Write <root>/{cam0,cam1,imu0,calibration.json,gt/pose_gt.txt}.
    Returns dict(stamps, poses, rig, points)."""
    import cv2

    root = Path(root)
    T_i_c = rig()
    Ts = poses(n, rate)
    pts = landmarks()
    stamps = [t0_ns + int(round(k * 1e9 / rate)) for k in range(n)]

    for cam in range(2):
        d = root / f"cam{cam}" / "data"
        d.mkdir(parents=True, exist_ok=True)
        with open(root / f"cam{cam}" / "data.csv", "w") as f:
            f.write("#timestamp [ns],filename\n")
            for k, t in enumerate(stamps):
                img = np.full((H, W), 40, np.uint8)
                px, ok = project(Ts[k], T_i_c[cam], pts)
                for (u, v) in px[ok]:
                    cv2.circle(img, (int(round(u)), int(round(v))), 2, 220, -1)
                cv2.imwrite(str(d / f"{t}.png"), img)
                f.write(f"{t},{t}.png\n")

    (root / "imu0").mkdir(parents=True, exist_ok=True)
    with open(root / "imu0" / "data.csv", "w") as f:
        f.write("#timestamp [ns],w_x,w_y,w_z,a_x,a_y,a_z\n")
        t = stamps[0] - 500_000_000
        while t <= stamps[-1] + 500_000_000:
            f.write(f"{t},0.0,0.15,0.0,0.0,-9.81,0.0\n")
            t += 5_000_000  # 200 Hz

    def entry(T):
        return {"model": "PINHOLE", "params": [F, F, (W - 1) / 2.0, (H - 1) / 2.0],
                "resolution": {"width": W, "height": H},
                "T_b_s": {"qvec": quat_xyzw(T[:3, :3]).tolist(), "tvec": T[:3, 3].tolist()}}

    calib = {"cam0": entry(T_i_c[0]), "cam1": entry(T_i_c[1]),
             "imu0": {"acc_noise_density": 8e-4, "gyro_noise_density": 1e-4,
                      "acc_bias_random_walk_sigma": 2.4e-3, "gyro_bias_random_walk_sigma": 6.4e-4,
                      "imu_rate": 200}}
    with open(root / "calibration.json", "w") as f:
        json.dump(calib, f)

    if with_gt:
        (root / "gt").mkdir(exist_ok=True)
        with open(root / "gt" / "pose_gt.txt", "w") as f:
            for t, T in zip(stamps, Ts):
                G = T @ T_i_c[0] if gt_sensor == "cam0" else T
                q = quat_xyzw(G[:3, :3])
                f.write(f"{t} {G[0, 3]:.9f} {G[1, 3]:.9f} {G[2, 3]:.9f} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")
    return {"stamps": stamps, "poses": Ts, "rig": T_i_c, "points": pts}
