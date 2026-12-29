"""Stereo + IMU rig calibration for the LaMAria sequences.

Same reading of the LaMAria "pinhole calibration" JSON as Basalt-VIO-Kosha
(kosha_vio/lamaria.py):

    {"cam0": {"model": "PINHOLE", "params": [fx, fy, cx, cy],
              "resolution": {"width": W, "height": H},
              "T_b_s": {"qvec": [qx, qy, qz, qw], "tvec": [x, y, z]}},
     "cam1": {...},
     "imu0": {"acc_noise_density": ..., "gyro_noise_density": ...,
              "acc_bias_random_walk_sigma": ...,
              "gyro_bias_random_walk_sigma": ..., "imu_rate": 1000}}

The body frame is the right IMU, so ``T_b_s`` of a camera is ``T_imu_cam``.
The images of the ASL folders are undistorted to the PINHOLE model.

A Basalt calibration JSON (``{"value0": {"T_imu_cam": ..., ...}}``, as written
by Basalt-VIO-Kosha into every run folder) is accepted as well.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Key names used by the LaMAria calibration files, followed by the Kalibr names.
IMU_KEY_ALIASES = {
    "accelerometer_noise_density": ("acc_noise_density", "accelerometer_noise_density"),
    "accelerometer_random_walk": ("acc_bias_random_walk_sigma", "accelerometer_random_walk"),
    "gyroscope_noise_density": ("gyro_noise_density", "gyroscope_noise_density"),
    "gyroscope_random_walk": ("gyro_bias_random_walk_sigma", "gyroscope_random_walk"),
    "update_rate": ("imu_rate", "update_rate"),
}

# Used only when the calibration file has no IMU noise entry (continuous time).
DEFAULT_IMU_NOISE = {
    "accelerometer_noise_density": 1.0e-2,  # m/s^2/sqrt(Hz)
    "accelerometer_random_walk": 1.0e-3,  # m/s^3/sqrt(Hz)
    "gyroscope_noise_density": 1.0e-3,  # rad/s/sqrt(Hz)
    "gyroscope_random_walk": 1.0e-4,  # rad/s^2/sqrt(Hz)
    "update_rate": 1000.0,  # Hz (Aria right IMU)
}

# The model Basalt-VIO-Kosha settled on in its version 3 (TUNED_IMU_NOISE).
# The LaMAria file holds datasheet densities of a sensor at rest: its
# accelerometer noise is 20 times smaller than this, so the IMU outweighs the
# 1 px image measurements, and its bias random walks are larger, so the biases
# absorb whatever does not fit.
TUNED_IMU_NOISE = {
    "accelerometer_noise_density": 1.6e-2,
    "accelerometer_random_walk": 1.0e-3,
    "gyroscope_noise_density": 2.82e-4,
    "gyroscope_random_walk": 1.0e-4,
}


def quat_xyzw_to_matrix(q: Sequence[float]) -> np.ndarray:
    qx, qy, qz, qw = [float(v) for v in q]
    n = (qx * qx + qy * qy + qz * qz + qw * qw) ** 0.5
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])


def _pose(q_xyzw: Sequence[float], t: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = quat_xyzw_to_matrix(q_xyzw)
    T[:3, 3] = [float(v) for v in t]
    return T


def _find_key(node: Any, keys: Sequence[str]) -> Optional[float]:
    """Depth-first search for a numeric value stored under one of `keys`."""
    if isinstance(node, dict):
        for k, v in node.items():
            if k.lower() in keys and isinstance(v, (int, float)):
                return float(v)
        for v in node.values():
            found = _find_key(v, keys)
            if found is not None:
                return found
    elif isinstance(node, list):
        for v in node:
            found = _find_key(v, keys)
            if found is not None:
                return found
    return None


@dataclass
class Rig:
    """Pinhole cameras rigidly attached to an IMU (the body frame)."""

    K: List[Tuple[float, float, float, float]]  # per camera fx, fy, cx, cy
    size: List[Tuple[int, int]]  # per camera width, height
    T_b_c: List[np.ndarray]  # per camera 4x4, body (IMU) from camera
    imu_noise: Dict[str, float] = field(default_factory=dict)
    imu_noise_source: str = ""

    # --- the interface the front end uses (that of the pybasalt calibration) --

    @property
    def num_cams(self) -> int:
        return len(self.K)

    def T_i_c(self, cam: int) -> np.ndarray:
        return self.T_b_c[cam]

    def intrinsics(self, cam: int) -> np.ndarray:
        return np.asarray(self.K[cam], dtype=np.float64)

    def resolution(self, cam: int) -> np.ndarray:
        return np.asarray(self.size[cam], dtype=np.int64)

    def unproject(self, cam: int, px: np.ndarray):
        """Pixels (N,2) -> bearings (N,3) with z = 1, valid (N,)."""
        fx, fy, cx, cy = self.K[cam]
        px = np.asarray(px, dtype=np.float64).reshape(-1, 2)
        b = np.stack([(px[:, 0] - cx) / fx, (px[:, 1] - cy) / fy, np.ones(len(px))], axis=1)
        return b, np.isfinite(b).all(axis=1)

    def project(self, cam: int, pts: np.ndarray):
        """Points (N,3) in the camera frame -> pixels (N,2), valid (N,)."""
        fx, fy, cx, cy = self.K[cam]
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        z = pts[:, 2]
        ok = z > 1e-6
        zs = np.where(ok, z, 1.0)
        px = np.stack([fx * pts[:, 0] / zs + cx, fy * pts[:, 1] / zs + cy], axis=1)
        return px, ok

    def camera_matrix(self, cam: int) -> np.ndarray:
        fx, fy, cx, cy = self.K[cam]
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])

    @property
    def baseline(self) -> float:
        if self.num_cams < 2:
            return 0.0
        return float(np.linalg.norm(self.T_b_c[0][:3, 3] - self.T_b_c[1][:3, 3]))

    def describe(self) -> str:
        lines = []
        for c in range(self.num_cams):
            fx, fy, cx, cy = self.K[c]
            lines.append(f"cam{c}: {self.size[c][0]}x{self.size[c][1]} pinhole "
                         f"f {fx:.2f} {fy:.2f} c {cx:.2f} {cy:.2f}, "
                         f"t_imu_cam {np.round(self.T_b_c[c][:3, 3], 4).tolist()}")
        if self.num_cams > 1:
            T01 = np.linalg.inv(self.T_b_c[0]) @ self.T_b_c[1]
            angle = np.degrees(np.arccos(np.clip((np.trace(T01[:3, :3]) - 1) / 2, -1, 1)))
            lines.append(f"stereo head: baseline {self.baseline:.4f} m, "
                         f"optical axes {angle:.1f} deg apart")
        n = self.imu_noise
        lines.append(f"IMU noise ({self.imu_noise_source}): accelerometer "
                     f"{n['accelerometer_noise_density']:.2e}, gyroscope "
                     f"{n['gyroscope_noise_density']:.2e}, bias random walks "
                     f"{n['accelerometer_random_walk']:.2e} / {n['gyroscope_random_walk']:.2e}")
        return "\n".join(lines)


def _camera_entry(calib: Dict[str, Any], labels) -> Optional[Dict[str, Any]]:
    for label in labels:
        if label in calib:
            return calib[label]
    return None


def _imu_is_body(calib: Dict[str, Any], tol: float = 1e-9) -> bool:
    entry = calib.get("imu0", {}).get("T_b_s")
    if not entry:
        return True
    T = _pose(entry["qvec"], entry["tvec"])
    return bool(np.abs(T - np.eye(4)).max() < tol)


def _load_lamaria(calib: Dict[str, Any], path: str):
    if not _imu_is_body(calib):
        raise ValueError(f"{path}: imu0.T_b_s is not the identity, so the camera "
                         "extrinsics are not T_imu_cam; this layout is not supported")
    cam0 = _camera_entry(calib, ("cam0", "camera-slam-left"))
    cam1 = _camera_entry(calib, ("cam1", "camera-slam-right"))
    if cam0 is None:
        raise KeyError(f"{path}: no cam0 entry")
    K, size, T_b_c = [], [], []
    for cam in (cam0, cam1):
        if cam is None:
            continue
        model = str(cam.get("model", "PINHOLE")).upper()
        if model != "PINHOLE":
            raise ValueError(f"camera model {model} is not supported; use the LaMAria "
                             "pinhole calibration with the ASL folder (undistorted images)")
        K.append(tuple(float(v) for v in cam["params"][:4]))
        res = cam["resolution"]
        size.append((int(res["width"]), int(res["height"])))
        T_b_c.append(_pose(cam["T_b_s"]["qvec"], cam["T_b_s"]["tvec"]))

    noise, missing = {}, []
    for key, default in DEFAULT_IMU_NOISE.items():
        value = _find_key(calib, IMU_KEY_ALIASES[key])
        if value is None:
            missing.append(key)
            value = default
        noise[key] = value
    if missing:
        print(f"WARNING: {path} has no {missing}; using generic defaults")
    return K, size, T_b_c, noise


def _load_basalt(calib: Dict[str, Any], path: str):
    v = calib["value0"]
    K, size, T_b_c = [], [], []
    for T, intr, res in zip(v["T_imu_cam"], v["intrinsics"], v["resolution"]):
        if intr["camera_type"] != "pinhole":
            raise ValueError(f"{path}: camera type {intr['camera_type']} is not supported")
        k = intr["intrinsics"]
        K.append((float(k["fx"]), float(k["fy"]), float(k["cx"]), float(k["cy"])))
        size.append((int(res[0]), int(res[1])))
        T_b_c.append(_pose([T["qx"], T["qy"], T["qz"], T["qw"]], [T["px"], T["py"], T["pz"]]))
    noise = {
        "accelerometer_noise_density": float(v["accel_noise_std"][0]),
        "gyroscope_noise_density": float(v["gyro_noise_std"][0]),
        "accelerometer_random_walk": float(v["accel_bias_std"][0]),
        "gyroscope_random_walk": float(v["gyro_bias_std"][0]),
        "update_rate": float(v.get("imu_update_rate", 1000.0)),
    }
    return K, size, T_b_c, noise


def load_rig(path: str, imu_noise: str = "tuned", imu_noise_scale: float = 1.0,
             stereo: bool = True) -> Rig:
    """Read a LaMAria pinhole calibration or a Basalt calibration.

    imu_noise: "tuned" uses TUNED_IMU_NOISE, "file" the densities of the file.
    imu_noise_scale multiplies all four values after that.
    """
    if imu_noise not in ("tuned", "file"):
        raise ValueError(f"unknown imu_noise {imu_noise!r}")
    with open(path) as f:
        calib = json.load(f)
    if isinstance(calib, dict) and "T_imu_cam" in calib.get("value0", {}):
        K, size, T_b_c, noise = _load_basalt(calib, path)
        source = "Basalt calibration file"
    else:
        K, size, T_b_c, noise = _load_lamaria(calib, path)
        source = "LaMAria calibration file"
    if imu_noise == "tuned":
        noise.update(TUNED_IMU_NOISE)
        source = "tuned, as Basalt-VIO-Kosha version 3"
    s = float(imu_noise_scale)
    for key in TUNED_IMU_NOISE:
        noise[key] *= s
    if s != 1.0:
        source += f", x{s:g}"
    if not stereo:
        K, size, T_b_c = K[:1], size[:1], T_b_c[:1]
    return Rig(K=K, size=size, T_b_c=T_b_c, imu_noise=noise, imu_noise_source=source)


def load_imu_intrinsics(path: str):
    """imu_intrinsics.json of Basalt-VIO-Kosha's check_calibration.py ->
    (gyro matrix 3x3, gyro bias, accel bias)."""
    with open(path) as f:
        d = json.load(f)
    M = np.asarray(d.get("gyro_matrix", np.eye(3)), dtype=np.float64).reshape(3, 3)
    bg = np.asarray(d.get("gyro_bias", [0, 0, 0]), dtype=np.float64).reshape(3)
    ba = np.asarray(d.get("accel_bias", [0, 0, 0]), dtype=np.float64).reshape(3)
    if not (np.isfinite(M).all() and np.isfinite(bg).all() and np.isfinite(ba).all()):
        raise ValueError(f"{path}: values are not finite")
    if np.abs(M - np.eye(3)).max() > 0.1 or np.abs(bg).max() > 0.2 or np.abs(ba).max() > 3.0:
        raise ValueError(f"{path}: implausible IMU intrinsics")
    return M, bg, ba
