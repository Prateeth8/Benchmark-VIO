"""Calibration of a LaMAria sequence (the reader of Basalt-VIO-Kosha's layout,
as in openvio/kosha of this repository).

The ASL folders of LaMAria contain images undistorted to the PINHOLE model and
ship with a "pinhole calibration" JSON:

    {"cam0": {"model": "PINHOLE", "params": [fx, fy, cx, cy],
              "resolution": {"width": W, "height": H},
              "T_b_s": {"qvec": [qx, qy, qz, qw], "tvec": [x, y, z]}},
     "cam1": {...},
     "imu0": {"acc_noise_density": ..., "gyro_noise_density": ...,
              "acc_bias_random_walk_sigma": ...,
              "gyro_bias_random_walk_sigma": ..., "imu_rate": 1000}}

The body frame is the right IMU, so ``T_b_s`` of a camera is ``T_imu_cam``
(p_imu = R p_cam + t), which is what OpenVINS reads as ``T_imu_cam`` in
kalibr_imucam_chain.yaml (config.py writes it).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Key names used by the LaMAria calibration files, followed by the Kalibr names.
IMU_KEY_ALIASES = {
    "accel_noise": ("acc_noise_density", "accelerometer_noise_density"),
    "accel_walk": ("acc_bias_random_walk_sigma", "accelerometer_random_walk"),
    "gyro_noise": ("gyro_noise_density", "gyroscope_noise_density"),
    "gyro_walk": ("gyro_bias_random_walk_sigma", "gyroscope_random_walk"),
}

# Continuous-time IMU noise models [rad/s/sqrt(Hz), rad/s^2/sqrt(Hz),
# m/s^2/sqrt(Hz), m/s^3/sqrt(Hz)].
IMU_NOISE_MODELS = {
    # What OpenVINS ships for a hand-held consumer IMU (config/tum_vi/kalibr_imu_chain.yaml). The same reasoning as "tuned" in Basalt-VIO-Kosha:
    # the datasheet densities of the LaMAria file describe a perfect sensor at
    # rest and make the estimator trust the IMU far more than the images.
    "openvins": {"gyro_noise": 1.6e-4, "gyro_walk": 2.2e-5, "accel_noise": 2.8e-3, "accel_walk": 8.6e-4},
    # The model Basalt-VIO-Kosha uses from version 3 on (Basalt's own values).
    "kosha": {"gyro_noise": 2.82e-4, "gyro_walk": 1.0e-4, "accel_noise": 1.6e-2, "accel_walk": 1.0e-3},
}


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


def _pose(qxyzw: Sequence[float], t: Sequence[float]) -> np.ndarray:
    """4x4 transform from a quaternion (x, y, z, w) and a translation."""
    qx, qy, qz, qw = [float(v) for v in qxyzw]
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if not n > 0.0:
        raise ValueError("zero quaternion in the calibration")
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    T = np.eye(4)
    T[:3, :3] = [
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ]
    T[:3, 3] = [float(v) for v in t]
    return T


@dataclass
class PinholeRig:
    """Calibrated pinhole cameras fixed to an IMU.

    The methods are the ones the front end calls on the pybasalt back end in
    Basalt-VIO-Kosha: ``num_cams``, ``T_i_c``, ``intrinsics``, ``resolution``,
    ``project`` and ``unproject``.
    """

    K: List[Tuple[float, float, float, float]]  # per camera: fx, fy, cx, cy
    size: List[Tuple[int, int]]  # per camera: width, height
    T_imu_cam: List[np.ndarray]  # per camera: 4x4, p_imu = R p_cam + t
    imu_noise: Dict[str, float] = field(default_factory=dict)  # datasheet values of the file
    source: str = ""

    @property
    def num_cams(self) -> int:
        return len(self.K)

    def T_i_c(self, cam: int) -> np.ndarray:
        return self.T_imu_cam[cam].copy()

    def intrinsics(self, cam: int) -> np.ndarray:
        return np.asarray(self.K[cam], dtype=np.float64)

    def resolution(self, cam: int) -> np.ndarray:
        return np.asarray(self.size[cam], dtype=np.int64)

    def project(self, cam: int, points: np.ndarray):
        """Points (N,3) in the camera frame -> pixels (N,2), valid (N,)."""
        fx, fy, cx, cy = self.K[cam]
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        valid = p[:, 2] > 1e-9
        z = np.where(valid, p[:, 2], 1.0)
        px = np.stack([fx * p[:, 0] / z + cx, fy * p[:, 1] / z + cy], axis=1)
        return px, valid

    def unproject(self, cam: int, px: np.ndarray):
        """Pixels (N,2) -> unit rays (N,3) in the camera frame, valid (N,)."""
        fx, fy, cx, cy = self.K[cam]
        q = np.asarray(px, dtype=np.float64).reshape(-1, 2)
        rays = np.stack([(q[:, 0] - cx) / fx, (q[:, 1] - cy) / fy, np.ones(len(q))], axis=1)
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        return rays, np.isfinite(rays).all(axis=1)

    def monocular(self) -> "PinholeRig":
        """The rig with camera 0 only."""
        return PinholeRig(self.K[:1], self.size[:1], self.T_imu_cam[:1], dict(self.imu_noise), self.source)

    def baseline(self) -> float:
        if self.num_cams < 2:
            return 0.0
        return float(np.linalg.norm(self.T_imu_cam[0][:3, 3] - self.T_imu_cam[1][:3, 3]))

    def axes_angle_deg(self) -> float:
        """Angle between the optical axes of camera 0 and camera 1."""
        if self.num_cams < 2:
            return 0.0
        c = float(self.T_imu_cam[0][:3, 2] @ self.T_imu_cam[1][:3, 2])
        return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _load_lamaria(calib: Dict[str, Any], path: str) -> PinholeRig:
    imu_pose = calib.get("imu0", {}).get("T_b_s")
    if imu_pose:
        T = _pose(imu_pose["qvec"], imu_pose["tvec"])
        if np.abs(T - np.eye(4)).max() > 1e-9:
            raise ValueError(
                f"{path}: imu0.T_b_s is not the identity, so the camera extrinsics "
                "are not T_imu_cam; this layout is not supported"
            )
    K, size, T_imu_cam = [], [], []
    for labels in (("cam0", "camera-slam-left"), ("cam1", "camera-slam-right")):
        cam = next((calib[name] for name in labels if name in calib), None)
        if cam is None:
            if not K:
                raise KeyError(f"{path}: none of the camera labels {labels} found")
            break  # a monocular calibration
        model = str(cam.get("model", "PINHOLE")).upper()
        if model != "PINHOLE":
            raise ValueError(
                f"{path}: camera model {model} is not supported; use the LaMAria pinhole "
                "calibration together with the ASL folder (undistorted images)"
            )
        fx, fy, cx, cy = [float(v) for v in cam["params"][:4]]
        K.append((fx, fy, cx, cy))
        size.append((int(cam["resolution"]["width"]), int(cam["resolution"]["height"])))
        T_imu_cam.append(_pose(cam["T_b_s"]["qvec"], cam["T_b_s"]["tvec"]))
    noise = {}
    for key, aliases in IMU_KEY_ALIASES.items():
        value = _find_key(calib, aliases)
        if value is not None:
            noise[key] = value
    return PinholeRig(K, size, T_imu_cam, noise, path)


def _load_basalt(calib: Dict[str, Any], path: str) -> PinholeRig:
    v = calib["value0"]
    K, size, T_imu_cam = [], [], []
    for pose, intr, res in zip(v["T_imu_cam"], v["intrinsics"], v["resolution"]):
        if intr["camera_type"] != "pinhole":
            raise ValueError(f"{path}: camera type {intr['camera_type']} is not supported (pinhole only)")
        k = intr["intrinsics"]
        K.append((float(k["fx"]), float(k["fy"]), float(k["cx"]), float(k["cy"])))
        size.append((int(res[0]), int(res[1])))
        T_imu_cam.append(_pose([pose["qx"], pose["qy"], pose["qz"], pose["qw"]],
                               [pose["px"], pose["py"], pose["pz"]]))
    # Basalt-VIO-Kosha may have written its tuned noise model here, not the datasheet values.
    noise = {
        "gyro_noise": float(v["gyro_noise_std"][0]), "gyro_walk": float(v["gyro_bias_std"][0]),
        "accel_noise": float(v["accel_noise_std"][0]), "accel_walk": float(v["accel_bias_std"][0]),
    }
    return PinholeRig(K, size, T_imu_cam, noise, path)


def load_rig(path: str) -> PinholeRig:
    """Read a LaMAria pinhole calibration JSON or a Basalt calibration JSON."""
    with open(path) as f:
        calib = json.load(f)
    if isinstance(calib, dict) and "T_imu_cam" in calib.get("value0", {}):
        rig = _load_basalt(calib, path)
    else:
        rig = _load_lamaria(calib, path)
    for cam in range(rig.num_cams):
        fx, fy, cx, cy = rig.K[cam]
        w, h = rig.size[cam]
        if not (fx > 0 and fy > 0 and 0 < cx < w and 0 < cy < h):
            raise ValueError(f"{path}: implausible intrinsics of camera {cam}: {rig.K[cam]} for {w} x {h}")
        R = rig.T_imu_cam[cam][:3, :3]
        if abs(np.linalg.det(R) - 1.0) > 1e-6:
            raise ValueError(f"{path}: the rotation of camera {cam} is not a rotation")
    return rig


def imu_noise(rig: PinholeRig, model: str, scale: float = 1.0) -> Dict[str, float]:
    """The four noise values: "openvins", "kosha" or "datasheet"
    (the values of the calibration file), multiplied by `scale`."""
    if model == "datasheet":
        missing = [k for k in IMU_KEY_ALIASES if k not in rig.imu_noise]
        if missing:
            raise ValueError(f"{rig.source} has no IMU noise values ({missing}); use --imu-noise openvins")
        values = dict(rig.imu_noise)
    elif model in IMU_NOISE_MODELS:
        values = dict(IMU_NOISE_MODELS[model])
    else:
        raise ValueError(f"unknown IMU noise model {model!r}")
    return {k: float(scale) * values[k] for k in IMU_KEY_ALIASES}
