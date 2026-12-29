"""Calibration of the camera rig and the IMU.

The LaMAria ASL folders hold images undistorted to the pinhole model and a
"pinhole calibration" JSON (see lamaria.py):

    {"cam0": {"model": "PINHOLE", "params": [fx, fy, cx, cy],
              "resolution": {"width": W, "height": H},
              "T_b_s": {"qvec": [qx, qy, qz, qw], "tvec": [x, y, z]}},
     "cam1": {...},
     "imu0": {"acc_noise_density": ..., "gyro_noise_density": ..., ...}}

The body frame is the right IMU, so ``T_b_s`` of a camera is ``T_imu_cam``.
The Basalt calibration JSON that Basalt-VIO-Kosha writes from that file
(``{"value0": {"T_imu_cam": [...], "intrinsics": [...], ...}}``) is read too,
so a calibration that ran there can be used here unchanged.

:class:`CameraRig` has the interface the front end expects from a calibration
(``num_cams``, ``T_i_c``, ``intrinsics``, ``resolution``, ``project``,
``unproject``); in Basalt-VIO-Kosha the compiled back end provided it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np

from .lamaria import (
    DEFAULT_IMU_NOISE,
    IMU_KEY_ALIASES,
    TUNED_IMU_NOISE,
    _camera_entry,
    _find_key,
    _transform,
    imu_is_body,
)


@dataclass
class ImuNoise:
    """Continuous-time noise densities of the IMU."""

    accel_noise_density: float  # m/s^2/sqrt(Hz)
    gyro_noise_density: float  # rad/s/sqrt(Hz)
    accel_random_walk: float  # m/s^3/sqrt(Hz)
    gyro_random_walk: float  # rad/s^2/sqrt(Hz)
    rate_hz: float

    def scaled(self, s: float) -> "ImuNoise":
        return ImuNoise(
            s * self.accel_noise_density, s * self.gyro_noise_density,
            s * self.accel_random_walk, s * self.gyro_random_walk, self.rate_hz,
        )


def _pose(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.asarray(R, dtype=np.float64)
    T[:3, 3] = np.asarray(t, dtype=np.float64)
    return T


def _quat_to_R(qx, qy, qz, qw) -> np.ndarray:
    R, _ = _transform({"qvec": [qx, qy, qz, qw], "tvec": [0.0, 0.0, 0.0]})
    return np.asarray(R, dtype=np.float64)


class CameraRig:
    """Pinhole cameras with their poses in the IMU (body) frame."""

    def __init__(self, T_i_c: List[np.ndarray], intrinsics: List[np.ndarray],
                 resolution: List[Tuple[int, int]]):
        """intrinsics: per camera (fx, fy, cx, cy); resolution: (width, height)."""
        if not (len(T_i_c) == len(intrinsics) == len(resolution)) or not T_i_c:
            raise ValueError("one pose, intrinsics and resolution per camera are needed")
        self._T_i_c = [np.asarray(T, dtype=np.float64).reshape(4, 4) for T in T_i_c]
        self._K = [np.asarray(k, dtype=np.float64).reshape(4) for k in intrinsics]
        self._res = [(int(r[0]), int(r[1])) for r in resolution]
        self.num_cams = len(self._T_i_c)

    # ---- the interface of the front end (frontend.py, stereo.py) -------------

    def T_i_c(self, cam: int) -> np.ndarray:
        return self._T_i_c[cam].copy()

    def intrinsics(self, cam: int) -> np.ndarray:
        """(fx, fy, cx, cy)."""
        return self._K[cam].copy()

    def resolution(self, cam: int) -> np.ndarray:
        """(width, height)."""
        return np.asarray(self._res[cam], dtype=np.int64)

    def project(self, cam: int, points: np.ndarray):
        """Points (N,3) in the camera frame -> pixels (N,2), valid (N,)."""
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        fx, fy, cx, cy = self._K[cam]
        valid = p[:, 2] > 1e-9
        z = np.where(valid, p[:, 2], 1.0)
        px = np.stack([fx * p[:, 0] / z + cx, fy * p[:, 1] / z + cy], axis=1)
        return px, valid

    def unproject(self, cam: int, px: np.ndarray):
        """Pixels (N,2) -> unit bearings (N,3) in the camera frame, valid (N,)."""
        px = np.asarray(px, dtype=np.float64).reshape(-1, 2)
        fx, fy, cx, cy = self._K[cam]
        b = np.stack([(px[:, 0] - cx) / fx, (px[:, 1] - cy) / fy, np.ones(len(px))], axis=1)
        b /= np.linalg.norm(b, axis=1, keepdims=True)
        return b, np.isfinite(b).all(axis=1)

    # ---- helpers ---------------------------------------------------------------

    def K(self, cam: int) -> np.ndarray:
        fx, fy, cx, cy = self._K[cam]
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])

    def T_c0_c1(self) -> np.ndarray:
        return np.linalg.inv(self._T_i_c[0]) @ self._T_i_c[1]

    def baseline(self) -> float:
        return float(np.linalg.norm(self.T_c0_c1()[:3, 3])) if self.num_cams > 1 else 0.0

    def describe(self) -> str:
        parts = []
        for c in range(self.num_cams):
            fx, fy, cx, cy = self._K[c]
            w, h = self._res[c]
            fov = 2.0 * np.degrees(np.arctan(0.5 * w / fx))
            parts.append(f"cam{c} {w}x{h} px, focal {fx:.1f} px ({fov:.0f} deg wide)")
        if self.num_cams > 1:
            R = self.T_c0_c1()[:3, :3]
            angle = np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))
            parts.append(f"baseline {100 * self.baseline():.1f} cm, "
                         f"cameras {angle:.0f} deg apart")
        return "; ".join(parts)


def _imu_noise(found: Dict[str, float], model: str, scale: float) -> ImuNoise:
    noise = dict(found)
    if model == "tuned":
        noise.update(TUNED_IMU_NOISE)
    elif model != "datasheet":
        raise ValueError(f"unknown imu_noise {model!r}")
    return ImuNoise(
        accel_noise_density=noise["accelerometer_noise_density"],
        gyro_noise_density=noise["gyroscope_noise_density"],
        accel_random_walk=noise["accelerometer_random_walk"],
        gyro_random_walk=noise["gyroscope_random_walk"],
        rate_hz=noise["update_rate"],
    ).scaled(float(scale))


def load_calibration(path: str, imu_noise: str = "tuned",
                     imu_noise_scale: float = 1.0) -> Tuple[CameraRig, ImuNoise]:
    """Read a LaMAria pinhole calibration or a Basalt calibration JSON.

    imu_noise: "tuned" uses the noise model Basalt-VIO-Kosha runs with (see
    lamaria.TUNED_IMU_NOISE: the datasheet densities of the LaMAria file make
    the IMU far more certain than the image measurements); "datasheet" uses the
    values of the file. imu_noise_scale multiplies all four values.
    """
    with open(path) as f:
        calib: Dict[str, Any] = json.load(f)

    value0 = calib.get("value0") if isinstance(calib, dict) else None
    if isinstance(value0, dict) and "T_imu_cam" in value0:  # Basalt format
        T_i_c, K, res = [], [], []
        for pose, intr, size in zip(value0["T_imu_cam"], value0["intrinsics"],
                                    value0["resolution"]):
            if str(intr.get("camera_type", "")).lower() != "pinhole":
                raise ValueError(
                    f"{path}: camera model {intr.get('camera_type')!r} is not supported; "
                    "DSO needs pinhole images (the LaMAria ASL folders are undistorted)")
            R = _quat_to_R(pose["qx"], pose["qy"], pose["qz"], pose["qw"])
            T_i_c.append(_pose(R, [pose["px"], pose["py"], pose["pz"]]))
            i = intr["intrinsics"]
            K.append(np.array([i["fx"], i["fy"], i["cx"], i["cy"]], dtype=np.float64))
            res.append((int(size[0]), int(size[1])))
        found = {
            "accelerometer_noise_density": float(value0["accel_noise_std"][0]),
            "gyroscope_noise_density": float(value0["gyro_noise_std"][0]),
            "accelerometer_random_walk": float(value0["accel_bias_std"][0]),
            "gyroscope_random_walk": float(value0["gyro_bias_std"][0]),
            "update_rate": float(value0.get("imu_update_rate", 1000.0)),
        }
        # a Basalt file already holds the noise model it was written with
        noise = _imu_noise(found, "datasheet", imu_noise_scale)
        return CameraRig(T_i_c, K, res), noise

    if not imu_is_body(calib):
        raise ValueError(
            f"{path}: imu0.T_b_s is not the identity, so the camera extrinsics "
            "are not T_imu_cam; this layout is not supported")
    cams = [_camera_entry(calib, ("cam0", "camera-slam-left"))]
    try:
        cams.append(_camera_entry(calib, ("cam1", "camera-slam-right")))
    except KeyError:
        pass  # single camera

    T_i_c, K, res = [], [], []
    for cam in cams:
        model = str(cam.get("model", "PINHOLE")).upper()
        if model != "PINHOLE":
            raise ValueError(
                f"{path}: camera model {model} is not supported; use the LaMAria "
                "pinhole calibration together with the ASL folder (undistorted images)")
        R, t = _transform(cam["T_b_s"])
        T_i_c.append(_pose(R, t))
        K.append(np.asarray([float(v) for v in cam["params"][:4]]))
        res.append((int(cam["resolution"]["width"]), int(cam["resolution"]["height"])))

    found, missing = {}, []
    for key, default in DEFAULT_IMU_NOISE.items():
        value = _find_key(calib, IMU_KEY_ALIASES[key])
        if value is None:
            missing.append(key)
            value = default
        found[key] = value
    if missing and imu_noise == "datasheet":
        print(f"WARNING: {path} has no {missing}; using generic defaults "
              f"{ {k: DEFAULT_IMU_NOISE[k] for k in missing} }")
    return CameraRig(T_i_c, K, res), _imu_noise(found, imu_noise, imu_noise_scale)
