"""Calibration for PL-VIO from the files Basalt-VIO-Kosha uses.

Reads

  * the LaMAria "pinhole calibration" JSON that ships with the undistorted ASL
    images (``cam0`` with ``params`` [fx, fy, cx, cy], ``resolution`` and
    ``T_b_s``; the body frame is the right IMU, so ``T_b_s`` of a camera is
    ``T_imu_cam``; quaternion order xyzw), or
  * a Basalt calibration JSON (``value0.T_imu_cam`` ...), e.g. the
    ``basalt_calib.json`` a Basalt-VIO-Kosha run writes,

and writes the YAML configuration PL-VIO's estimator reads (camera intrinsics,
``imu^R_cam`` / ``imu^T_cam``, IMU noise).

PL-VIO is monocular: only cam0 is used.

IMU noise
---------
The calibration files hold continuous-time densities (per sqrt(Hz)). PL-VIO
(like VINS-Mono) adds its noise parameters once per IMU sample, so they are
standard deviations of one sample:

    acc_n = accelerometer_noise_density * sqrt(rate)
    acc_w = accelerometer_random_walk   * sqrt(rate)      (same for the gyro)

``rate`` is the measured sample rate of the IMU file.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

# Key names of the LaMAria calibration files, followed by the Kalibr names.
IMU_KEY_ALIASES = {
    "accelerometer_noise_density": ("acc_noise_density", "accelerometer_noise_density"),
    "accelerometer_random_walk": ("acc_bias_random_walk_sigma", "accelerometer_random_walk"),
    "gyroscope_noise_density": ("gyro_noise_density", "gyroscope_noise_density"),
    "gyroscope_random_walk": ("gyro_bias_random_walk_sigma", "gyroscope_random_walk"),
}

# Continuous-time model Basalt-VIO-Kosha uses by default ("tuned": the noise
# model Basalt ships for consumer IMUs; kosha_vio/lamaria.py explains why the
# datasheet densities of the LaMAria file are not used).
KOSHA_TUNED_DENSITIES = {
    "accelerometer_noise_density": 1.6e-2,  # m/s^2/sqrt(Hz)
    "accelerometer_random_walk": 1.0e-3,  # m/s^3/sqrt(Hz)
    "gyroscope_noise_density": 2.82e-4,  # rad/s/sqrt(Hz)
    "gyroscope_random_walk": 1.0e-4,  # rad/s^2/sqrt(Hz)
}

# Per-sample values PL-VIO ships for EuRoC (config/euroc/euroc_config_fix_extrinsic.yaml).
PLVIO_EUROC_NOISE = {"acc_n": 0.08, "gyr_n": 0.004, "acc_w": 0.00004, "gyr_w": 2.0e-6}

GRAVITY = 9.81  # m/s^2, as in Basalt-VIO-Kosha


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
class Calibration:
    """cam0 (pinhole) and its pose in the IMU (body) frame."""

    K: np.ndarray  # [fx, fy, cx, cy]
    size: Tuple[int, int]  # (width, height)
    T_imu_cam: np.ndarray  # 4x4
    # continuous-time densities of the file, if it has them
    file_densities: Dict[str, float] = field(default_factory=dict)

    @property
    def focal(self) -> float:
        return float(0.5 * (self.K[0] + self.K[1]))

    @property
    def camera_matrix(self) -> np.ndarray:
        fx, fy, cx, cy = self.K
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])

    def normalized(self, px: np.ndarray) -> np.ndarray:
        """Pixels (N,2) -> normalized image coordinates (N,2)."""
        px = np.asarray(px, dtype=np.float64).reshape(-1, 2)
        fx, fy, cx, cy = self.K
        return np.stack([(px[:, 0] - cx) / fx, (px[:, 1] - cy) / fy], axis=1)


def _from_basalt(value0: Dict[str, Any]) -> Calibration:
    intr = value0["intrinsics"][0]
    if str(intr.get("camera_type", "")).lower() != "pinhole":
        raise ValueError(
            f"cam0: camera model {intr.get('camera_type')!r} is not supported; the "
            "front end expects pinhole (undistorted) images"
        )
    i = intr["intrinsics"]
    pose = value0["T_imu_cam"][0]
    res = value0.get("resolution", [])
    if not res:
        raise ValueError("the Basalt calibration has no image resolution")
    densities = {}
    names = {
        "accelerometer_noise_density": "accel_noise_std",
        "accelerometer_random_walk": "accel_bias_std",
        "gyroscope_noise_density": "gyro_noise_std",
        "gyroscope_random_walk": "gyro_bias_std",
    }
    for key, name in names.items():
        if name in value0:
            densities[key] = float(np.mean(value0[name]))
    return Calibration(
        K=np.array([i["fx"], i["fy"], i["cx"], i["cy"]], dtype=np.float64),
        size=(int(res[0][0]), int(res[0][1])),
        T_imu_cam=_pose([pose["qx"], pose["qy"], pose["qz"], pose["qw"]],
                        [pose["px"], pose["py"], pose["pz"]]),
        file_densities=densities,
    )


def _from_lamaria(calib: Dict[str, Any], path: str) -> Calibration:
    imu = calib.get("imu0", {}).get("T_b_s")
    if imu:
        T_b_imu = _pose(imu["qvec"], imu["tvec"])
        if not np.allclose(T_b_imu, np.eye(4), atol=1e-9):
            raise ValueError(
                f"{path}: imu0.T_b_s is not the identity, so the camera extrinsics "
                "are not T_imu_cam; this layout is not supported"
            )
    cam = None
    for label in ("cam0", "camera-slam-left"):
        if label in calib:
            cam = calib[label]
            break
    if cam is None:
        raise KeyError(f"{path}: no cam0 / camera-slam-left entry")
    model = str(cam.get("model", "PINHOLE")).upper()
    if model != "PINHOLE":
        raise ValueError(
            f"camera model {model} is not supported; use the LaMAria pinhole "
            "calibration together with the ASL folder (undistorted images)"
        )
    res = cam["resolution"]
    densities = {}
    for key, aliases in IMU_KEY_ALIASES.items():
        value = _find_key(calib, aliases)
        if value is not None:
            densities[key] = value
    return Calibration(
        K=np.array([float(v) for v in cam["params"][:4]], dtype=np.float64),
        size=(int(res["width"]), int(res["height"])),
        # quaternion order xyzw (the identity is written [0, 0, 0, 1])
        T_imu_cam=_pose(cam["T_b_s"]["qvec"], cam["T_b_s"]["tvec"]),
        file_densities=densities,
    )


def load_calibration(path: str) -> Calibration:
    with open(path) as f:
        calib = json.load(f)
    if isinstance(calib, dict) and "T_imu_cam" in calib.get("value0", {}):
        return _from_basalt(calib["value0"])
    return _from_lamaria(calib, path)


def imu_rate_hz(imu_t_ns: np.ndarray) -> float:
    """Sample rate of the IMU file (median interval)."""
    dt = np.diff(np.asarray(imu_t_ns, dtype=np.int64))
    dt = dt[dt > 0]
    if len(dt) == 0:
        raise ValueError("the IMU file has fewer than two samples")
    return float(1e9 / np.median(dt))


def imu_noise(calib: Calibration, mode: str, rate_hz: float, scale: float = 1.0) -> Dict[str, float]:
    """PL-VIO's four noise parameters (standard deviations per IMU sample).

    mode "kosha":     the continuous model Basalt-VIO-Kosha uses ("tuned"),
                      converted with sqrt(rate)
         "datasheet": the densities of the calibration file, converted
         "plvio":     the values PL-VIO ships for EuRoC, unconverted
    `scale` multiplies all four.
    """
    if mode == "plvio":
        out = dict(PLVIO_EUROC_NOISE)
    elif mode in ("kosha", "datasheet"):
        if mode == "kosha":
            d = KOSHA_TUNED_DENSITIES
        else:
            missing = [k for k in KOSHA_TUNED_DENSITIES if k not in calib.file_densities]
            if missing:
                raise ValueError(f"the calibration file has no {missing}; use --imu-noise kosha")
            d = calib.file_densities
        s = math.sqrt(rate_hz)
        out = {
            "acc_n": d["accelerometer_noise_density"] * s,
            "gyr_n": d["gyroscope_noise_density"] * s,
            "acc_w": d["accelerometer_random_walk"] * s,
            "gyr_w": d["gyroscope_random_walk"] * s,
        }
    else:
        raise ValueError(f"unknown IMU noise mode {mode!r}")
    return {k: float(v) * float(scale) for k, v in out.items()}


def _matrix_yaml(name: str, M: np.ndarray) -> str:
    M = np.asarray(M, dtype=np.float64)
    rows, cols = (M.shape[0], 1) if M.ndim == 1 else M.shape
    data = ", ".join(f"{v:.17g}" for v in M.reshape(-1))
    return (f"{name}: !!opencv-matrix\n   rows: {rows}\n   cols: {cols}\n   dt: d\n"
            f"   data: [{data}]\n")


def write_plvio_config(
    path: str,
    calib: Calibration,
    noise: Dict[str, float],
    overrides: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Write the YAML file PL-VIO's readParameters() reads. Returns the scalar
    estimator settings that were written (after `overrides`)."""
    settings: Dict[str, float] = {
        # estimator (values of PL-VIO's EuRoC configuration)
        "max_solver_time": 0.04,
        "max_num_iterations": 8,
        "keyframe_parallax": 10.0,
        "acc_n": noise["acc_n"],
        "gyr_n": noise["gyr_n"],
        "acc_w": noise["acc_w"],
        "gyr_w": noise["gyr_w"],
        "g_norm": GRAVITY,
        # 0: trust the calibrated camera pose and keep it fixed
        "estimate_extrinsic": 0,
        "loop_closure": 0,
    }
    for key, value in (overrides or {}).items():
        if key not in settings:
            raise ValueError(f"unknown PL-VIO setting {key!r}; known: {sorted(settings)}")
        settings[key] = value

    def num(v: float) -> str:
        return f"{float(v):.10g}"

    fx, fy, cx, cy = [float(v) for v in calib.K]
    lines = [
        "%YAML:1.0",
        "",
        "# Written by kosha/run_plvio.py from the sequence calibration. Do not edit:",
        "# it is rewritten for every run.",
        "",
        'imu_topic: "/imu0"',
        'image_topic: "/cam0/image_raw"',
        "# result file of the ROS node; the offline runner writes plvio_frames.csv instead",
        'output_path: "plvio_node_result.txt"',
        "",
        "# cam0: pinhole, images are already undistorted",
        "model_type: PINHOLE",
        "camera_name: cam0",
        f"image_width: {int(calib.size[0])}",
        f"image_height: {int(calib.size[1])}",
        "distortion_parameters:",
        "   k1: 0.0",
        "   k2: 0.0",
        "   p1: 0.0",
        "   p2: 0.0",
        "projection_parameters:",
        f"   fx: {fx:.10g}",
        f"   fy: {fy:.10g}",
        f"   cx: {cx:.10g}",
        f"   cy: {cy:.10g}",
        "",
        f"estimate_extrinsic: {int(settings['estimate_extrinsic'])}",
        'ex_calib_result_path: "ex_calib_result.yaml"',
        "# rotation and translation from the camera frame to the IMU frame (T_imu_cam0)",
    ]
    text = "\n".join(lines) + "\n"
    text += _matrix_yaml("extrinsicRotation", calib.T_imu_cam[:3, :3])
    text += _matrix_yaml("extrinsicTranslation", calib.T_imu_cam[:3, 3])
    text += "\n".join([
        "",
        "# tracker settings of the ROS nodes; unused (the front end runs in Python)",
        "max_cnt: 150",
        "min_dist: 30",
        "freq: 10",
        "F_threshold: 1.0",
        "show_track: 0",
        "equalize: 1",
        "fisheye: 0",
        "",
        f"max_solver_time: {num(settings['max_solver_time'])}",
        f"max_num_iterations: {int(settings['max_num_iterations'])}",
        f"keyframe_parallax: {num(settings['keyframe_parallax'])}",
        "",
        "# IMU noise: standard deviations per IMU sample",
        f"acc_n: {num(settings['acc_n'])}",
        f"gyr_n: {num(settings['gyr_n'])}",
        f"acc_w: {num(settings['acc_w'])}",
        f"gyr_w: {num(settings['gyr_w'])}",
        f"g_norm: {num(settings['g_norm'])}",
        "",
        f"loop_closure: {int(settings['loop_closure'])}",
        "",
    ])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return settings
