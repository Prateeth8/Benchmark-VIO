"""LaMAria calibration -> AirSLAM camera file.

The ASL folders of LaMAria hold images undistorted to the pinhole model and a
"pinhole calibration" JSON (see kosha_vio/lamaria.py of Basalt-VIO-Kosha):

    {"cam0": {"model": "PINHOLE", "params": [fx, fy, cx, cy],
              "resolution": {"width": W, "height": H},
              "T_b_s": {"qvec": [qx, qy, qz, qw], "tvec": [x, y, z]}},
     "cam1": {...},
     "imu0": {"acc_noise_density": ..., "gyro_noise_density": ...,
              "acc_bias_random_walk_sigma": ...,
              "gyro_bias_random_walk_sigma": ..., "imu_rate": 1000}}

The body frame is the right IMU, so ``T_b_s`` of a camera is ``T_imu_cam``,
which is what AirSLAM calls Tbc (T_type 0).

The two cameras of the glasses point about 75 degrees apart. AirSLAM expects a
rectified pair, which would cut away most of both images here, so the camera
file selects ``stereo_model: 1`` (core/include/camera.h): cam0 is used as it
is, and a cam0-cam1 match gives a depth by triangulation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

# Key names used by the LaMAria calibration files, followed by the Kalibr names.
IMU_KEY_ALIASES = {
    "accelerometer_noise_density": ("acc_noise_density", "accelerometer_noise_density"),
    "accelerometer_random_walk": ("acc_bias_random_walk_sigma", "accelerometer_random_walk"),
    "gyroscope_noise_density": ("gyro_noise_density", "gyroscope_noise_density"),
    "gyroscope_random_walk": ("gyro_bias_random_walk_sigma", "gyroscope_random_walk"),
    "update_rate": ("imu_rate", "update_rate"),
}

# Used only when the calibration file has no IMU noise entry.
DEFAULT_IMU_NOISE = {
    "accelerometer_noise_density": 1.0e-2,  # m/s^2/sqrt(Hz)
    "accelerometer_random_walk": 1.0e-3,  # m/s^3/sqrt(Hz)
    "gyroscope_noise_density": 1.0e-3,  # rad/s/sqrt(Hz)
    "gyroscope_random_walk": 1.0e-4,  # rad/s^2/sqrt(Hz)
    "update_rate": 1000.0,  # Hz (Aria right IMU)
}

# The noise model Basalt-VIO-Kosha uses from version 3 on ("tuned"): the
# densities of the LaMAria file are datasheet values of a sensor at rest and
# make an estimator trust the IMU far more than the images.
TUNED_IMU_NOISE = {
    "accelerometer_noise_density": 1.6e-2,
    "accelerometer_random_walk": 1.0e-3,
    "gyroscope_noise_density": 2.82e-4,
    "gyroscope_random_walk": 1.0e-4,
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


def _camera_entry(calib: Dict[str, Any], labels) -> Dict[str, Any]:
    for label in labels:
        if label in calib:
            return calib[label]
    raise KeyError(f"none of the camera labels {labels} found in calibration")


def transform_matrix(entry: Dict[str, Any]) -> np.ndarray:
    """T_b_s entry -> 4x4 matrix (quaternion order xyzw: the identity is
    written [0, 0, 0, 1] in the LaMAria files)."""
    qx, qy, qz, qw = [float(v) for v in entry["qvec"]]
    n = (qx * qx + qy * qy + qz * qz + qw * qw) ** 0.5
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    T = np.eye(4)
    T[:3, :3] = [
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ]
    T[:3, 3] = [float(v) for v in entry["tvec"]]
    return T


class LamariaCalibration:
    """Cameras (cam0 = left, cam1 = right) and IMU noise of one sequence."""

    def __init__(self, path: str):
        with open(path) as f:
            calib = json.load(f)
        self.path = str(path)

        imu_pose = calib.get("imu0", {}).get("T_b_s")
        if imu_pose and not np.allclose(transform_matrix(imu_pose), np.eye(4), atol=1e-9):
            raise ValueError(
                f"{path}: imu0.T_b_s is not the identity, so the camera "
                "extrinsics are not T_imu_cam; this layout is not supported"
            )

        cams = [
            _camera_entry(calib, ("cam0", "camera-slam-left")),
            _camera_entry(calib, ("cam1", "camera-slam-right")),
        ]
        self.intrinsics: List[List[float]] = []  # fx, fy, cx, cy
        self.resolution: List[List[int]] = []  # width, height
        self.T_imu_cam: List[np.ndarray] = []
        for cam in cams:
            model = str(cam.get("model", "PINHOLE")).upper()
            if model != "PINHOLE":
                raise ValueError(
                    f"camera model {model} is not supported; use the LaMAria "
                    "pinhole calibration together with the ASL folder "
                    "(undistorted images)"
                )
            self.intrinsics.append([float(v) for v in cam["params"][:4]])
            res = cam["resolution"]
            self.resolution.append([int(res["width"]), int(res["height"])])
            self.T_imu_cam.append(transform_matrix(cam["T_b_s"]))

        self.noise: Dict[str, float] = {}
        self.missing_noise: List[str] = []
        for key, default in DEFAULT_IMU_NOISE.items():
            value = _find_key(calib, IMU_KEY_ALIASES[key])
            if value is None:
                self.missing_noise.append(key)
                value = default
            self.noise[key] = value

    @property
    def baseline(self) -> float:
        T_0_1 = np.linalg.inv(self.T_imu_cam[0]) @ self.T_imu_cam[1]
        return float(np.linalg.norm(T_0_1[:3, 3]))

    @property
    def axis_angle_deg(self) -> float:
        """Angle between the optical axes of the two cameras."""
        T_0_1 = np.linalg.inv(self.T_imu_cam[0]) @ self.T_imu_cam[1]
        return float(np.degrees(np.arccos(np.clip(T_0_1[2, 2], -1.0, 1.0))))

    def imu_noise(self, model: str = "tuned", scale: float = 1.0) -> Dict[str, float]:
        if model not in ("datasheet", "tuned"):
            raise ValueError(f"unknown imu noise model {model!r}")
        noise = dict(self.noise)
        if model == "tuned":
            noise.update(TUNED_IMU_NOISE)
        for key in TUNED_IMU_NOISE:
            noise[key] *= float(scale)
        return noise


def _matrix_rows(T: np.ndarray) -> str:
    return "\n".join(
        "  - [" + ", ".join(f"{v:.12g}" for v in row) + "]" for row in np.asarray(T)
    )


def write_camera_yaml(
    calib: LamariaCalibration,
    out_path: str,
    use_imu: bool = True,
    imu_noise: str = "tuned",
    imu_noise_scale: float = 1.0,
    depth_lower: float = 0.3,
    depth_upper: float = 8.0,
    stereo_epipolar_threshold: float = 0.005,
    g_value: float = 9.81,
) -> None:
    """Write the AirSLAM camera file of a LaMAria calibration.

    depth_lower / depth_upper [m]: stereo points outside this range are used
    as points without depth. At 8 m the two rays of a point meet at about one
    degree (baseline 0.14 m), beyond that the depth is not reliable.
    """
    noise = calib.imu_noise(imu_noise, imu_noise_scale)
    width, height = calib.resolution[0]
    lines = [
        f"# Written by lamaria/calibration.py from {calib.path}",
        f"# cameras {calib.baseline:.4f} m and {calib.axis_angle_deg:.1f} deg apart; "
        f"cam1 images are {calib.resolution[1][0]} x {calib.resolution[1][1]}",
        "",
        f"image_height: {height}",
        f"image_width: {width}",
        f"use_imu: {1 if use_imu else 0}",
        "",
        f"depth_lower_thr: {depth_lower:g}",
        f"depth_upper_thr: {depth_upper:g}",
        "max_y_diff: 2             # rectified pairs only",
        "",
        "distortion_type: 0        # the images are undistorted pinhole images",
        "stereo_model: 1           # general pair: cam1 is not rectified to cam0, depth by triangulation",
        f"stereo_epipolar_threshold: {stereo_epipolar_threshold:g}   # |b0' E b1| of a stereo match, unit bearings",
    ]
    for c in (0, 1):
        fx, fy, cx, cy = calib.intrinsics[c]
        lines += [
            f"cam{c}:",
            f"  intrinsics: [{fx:.10g}, {fy:.10g}, {cx:.10g}, {cy:.10g}]   # fx, fy, cx, cy",
            "  distortion_coeffs: [0, 0, 0, 0, 0]",
            "  T_type: 0               # T is Tbc: camera in the body (IMU) frame",
            "  T:",
            _matrix_rows(calib.T_imu_cam[c]),
        ]
    lines += [
        "",
        f"# IMU, noise model: {imu_noise}" + (f" x {imu_noise_scale:g}" if imu_noise_scale != 1.0 else ""),
        f"rate_hz: {noise['update_rate']:g}",
        f"gyroscope_noise_density: {noise['gyroscope_noise_density']:.6e}     # [ rad / s / sqrt(Hz) ]",
        f"gyroscope_random_walk: {noise['gyroscope_random_walk']:.6e}       # [ rad / s^2 / sqrt(Hz) ]",
        f"accelerometer_noise_density: {noise['accelerometer_noise_density']:.6e}  # [ m / s^2 / sqrt(Hz) ]",
        f"accelerometer_random_walk: {noise['accelerometer_random_walk']:.6e}    # [ m / s^3 / sqrt(Hz) ]",
        f"g_value: {g_value:g}",
        "",
    ]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text("\n".join(lines))
