"""Stereo rig calibration for the LaMAria ASL folders.

Reads the same files as Basalt-VIO-Kosha:

  * the LaMAria "pinhole calibration" JSON that ships with the undistorted
    images (``cam0`` / ``cam1`` with ``params`` [fx, fy, cx, cy],
    ``resolution`` and ``T_b_s``; the body frame is the right IMU, so
    ``T_b_s`` of a camera is ``T_imu_cam``), or
  * a Basalt calibration JSON (``value0.T_imu_cam`` ...), e.g. the
    ``basalt_calib.json`` a Basalt-VIO-Kosha run writes.

Only pinhole cameras are supported: the LaMAria ASL images are already
undistorted. The IMU noise values of the file are read as well.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np


def _quat_to_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = (qx * qx + qy * qy + qz * qz + qw * qw) ** 0.5
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ]
    )


def _pose(q_xyzw, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = _quat_to_matrix(*[float(v) for v in q_xyzw])
    T[:3, 3] = [float(v) for v in t]
    return T


@dataclass
class Rig:
    """Pinhole cameras with their poses in the IMU (body) frame."""

    K: List[np.ndarray]  # per camera: [fx, fy, cx, cy]
    size: List[Tuple[int, int]]  # per camera: (width, height)
    T_imu_cam: List[np.ndarray]  # per camera: 4x4

    @property
    def num_cams(self) -> int:
        return len(self.K)

    @property
    def T_cam0_cam1(self) -> np.ndarray:
        return np.linalg.inv(self.T_imu_cam[0]) @ self.T_imu_cam[1]

    def focal(self, cam: int) -> float:
        return float(0.5 * (self.K[cam][0] + self.K[cam][1]))

    def project(self, cam: int, points: np.ndarray):
        """Points (N,3) in the camera frame -> pixels (N,2), valid (N,)."""
        fx, fy, cx, cy = self.K[cam]
        p = np.asarray(points, dtype=np.float64)
        valid = p[:, 2] > 1e-9
        z = np.where(valid, p[:, 2], 1.0)
        px = np.stack([fx * p[:, 0] / z + cx, fy * p[:, 1] / z + cy], axis=1)
        return px, valid

    def unproject(self, cam: int, px: np.ndarray):
        """Pixels (N,2) -> rays (N,3) with z = 1, valid (N,)."""
        fx, fy, cx, cy = self.K[cam]
        px = np.asarray(px, dtype=np.float64)
        rays = np.stack(
            [(px[:, 0] - cx) / fx, (px[:, 1] - cy) / fy, np.ones(len(px))], axis=1
        )
        return rays, np.ones(len(px), dtype=bool)

    def normalized(self, cam: int, px: np.ndarray) -> np.ndarray:
        """Pixels (N,2) -> normalized image coordinates (N,2)."""
        return self.unproject(cam, px)[0][:, :2]


def _camera_entry(calib: Dict[str, Any], labels) -> Dict[str, Any]:
    for label in labels:
        if label in calib:
            return calib[label]
    raise KeyError(f"none of the camera labels {labels} found in the calibration")


def _from_basalt(value0: Dict[str, Any]) -> Rig:
    K, size, T = [], [], []
    for cam, (pose, intr) in enumerate(zip(value0["T_imu_cam"], value0["intrinsics"])):
        if str(intr.get("camera_type", "")).lower() != "pinhole":
            raise ValueError(
                f"cam{cam}: camera model {intr.get('camera_type')!r} is not supported; "
                "pinhole (undistorted) images are needed"
            )
        i = intr["intrinsics"]
        K.append(np.array([i["fx"], i["fy"], i["cx"], i["cy"]], dtype=np.float64))
        T.append(_pose([pose["qx"], pose["qy"], pose["qz"], pose["qw"]],
                       [pose["px"], pose["py"], pose["pz"]]))
    for res in value0.get("resolution", []):
        size.append((int(res[0]), int(res[1])))
    if len(size) != len(K):
        raise ValueError("the Basalt calibration has no image resolution")
    return Rig(K, size, T)


def _from_lamaria(calib: Dict[str, Any], path: str) -> Rig:
    imu = calib.get("imu0", {}).get("T_b_s")
    if imu:
        T_b_imu = _pose(imu["qvec"], imu["tvec"])
        if not np.allclose(T_b_imu, np.eye(4), atol=1e-9):
            raise ValueError(
                f"{path}: imu0.T_b_s is not the identity, so the camera extrinsics "
                "are not T_imu_cam; this layout is not supported"
            )
    cams = [
        _camera_entry(calib, ("cam0", "camera-slam-left")),
        _camera_entry(calib, ("cam1", "camera-slam-right")),
    ]
    K, size, T = [], [], []
    for cam in cams:
        model = str(cam.get("model", "PINHOLE")).upper()
        if model != "PINHOLE":
            raise ValueError(
                f"camera model {model} is not supported; use the LaMAria pinhole "
                "calibration together with the ASL folder (undistorted images)"
            )
        K.append(np.array([float(v) for v in cam["params"][:4]], dtype=np.float64))
        res = cam["resolution"]
        size.append((int(res["width"]), int(res["height"])))
        # quaternion order xyzw (the identity is written [0, 0, 0, 1])
        T.append(_pose(cam["T_b_s"]["qvec"], cam["T_b_s"]["tvec"]))
    return Rig(K, size, T)


def load_rig(path: str) -> Rig:
    with open(path) as f:
        calib = json.load(f)
    if isinstance(calib, dict) and "T_imu_cam" in calib.get("value0", {}):
        rig = _from_basalt(calib["value0"])
    else:
        rig = _from_lamaria(calib, path)
    if rig.num_cams < 2:
        raise ValueError(f"{path}: two cameras are needed")
    return rig


# Continuous-time IMU noise. "tuned" is the model Basalt ships for consumer
# IMUs, which Basalt-VIO-Kosha uses from version 3 on: the densities in the
# LaMAria file are datasheet values of a sensor at rest (accelerometer noise
# 20 times smaller), with which the estimator trusts the IMU far more than the
# image measurements.
TUNED_IMU_NOISE = {
    "accelerometer_noise_density": 1.6e-2,  # m/s^2/sqrt(Hz)
    "accelerometer_random_walk": 1.0e-3,  # m/s^3/sqrt(Hz)
    "gyroscope_noise_density": 2.82e-4,  # rad/s/sqrt(Hz)
    "gyroscope_random_walk": 1.0e-4,  # rad/s^2/sqrt(Hz)
}

_IMU_KEYS = {
    "accelerometer_noise_density": ("acc_noise_density", "accelerometer_noise_density"),
    "accelerometer_random_walk": ("acc_bias_random_walk_sigma", "accelerometer_random_walk"),
    "gyroscope_noise_density": ("gyro_noise_density", "gyroscope_noise_density"),
    "gyroscope_random_walk": ("gyro_bias_random_walk_sigma", "gyroscope_random_walk"),
    "update_rate": ("imu_rate", "update_rate"),
}


def _find_key(node: Any, keys) -> Any:
    """Depth-first search for a number stored under one of `keys`."""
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


def load_imu_noise(path: str, model: str = "tuned") -> Dict[str, float]:
    """IMU noise densities, random walks and rate for ImuParams.yaml.

    model "tuned": TUNED_IMU_NOISE; "datasheet": the values of the calibration
    file. A Basalt calibration stores discrete-free densities under
    ``accel_noise_std`` ... as well; those are used for "datasheet" then.
    """
    if model not in ("tuned", "datasheet"):
        raise ValueError(f"unknown IMU noise model {model!r}")
    with open(path) as f:
        calib = json.load(f)
    noise = dict(TUNED_IMU_NOISE)
    noise["update_rate"] = 1000.0  # Aria right IMU
    rate = _find_key(calib, _IMU_KEYS["update_rate"] + ("imu_update_rate",))
    if rate is not None:
        noise["update_rate"] = rate
    if model == "datasheet":
        value0 = calib.get("value0", {}) if isinstance(calib, dict) else {}
        basalt = {
            "accelerometer_noise_density": "accel_noise_std",
            "accelerometer_random_walk": "accel_bias_std",
            "gyroscope_noise_density": "gyro_noise_std",
            "gyroscope_random_walk": "gyro_bias_std",
        }
        for key in TUNED_IMU_NOISE:
            value = _find_key(calib, _IMU_KEYS[key])
            if value is None and basalt[key] in value0:
                value = float(np.mean(value0[basalt[key]]))
            if value is None:
                print(f"WARNING: {path} has no {key}; using {noise[key]:g}")
            else:
                noise[key] = value
    return noise
