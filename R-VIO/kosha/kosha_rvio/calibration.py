"""LaMAria calibration -> R-VIO settings file.

The ASL folders of LaMAria contain images undistorted to the PINHOLE model and
ship with a "pinhole calibration" JSON (same reading as Basalt-VIO-Kosha,
kosha_vio/lamaria.py):

    {"cam0": {"model": "PINHOLE", "params": [fx, fy, cx, cy],
              "resolution": {"width": W, "height": H},
              "T_b_s": {"qvec": [qx, qy, qz, qw], "tvec": [x, y, z]}},
     "cam1": {...},
     "imu0": {"acc_noise_density": ..., "gyro_noise_density": ...,
              "acc_bias_random_walk_sigma": ...,
              "gyro_bias_random_walk_sigma": ..., "imu_rate": 1000}}

The body frame is the right IMU, so ``T_b_s`` of cam0 is ``T_imu_cam0``, which
is what R-VIO calls ``Camera.T_BC0``. R-VIO is monocular: only cam0 is used.
The images are undistorted, so the distortion coefficients are zero.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

# Key names used by the LaMAria calibration files, followed by the Kalibr names.
IMU_KEY_ALIASES = {
    "accelerometer_noise_density": ("acc_noise_density", "accelerometer_noise_density"),
    "accelerometer_random_walk": ("acc_bias_random_walk_sigma", "accelerometer_random_walk"),
    "gyroscope_noise_density": ("gyro_noise_density", "gyroscope_noise_density"),
    "gyroscope_random_walk": ("gyro_bias_random_walk_sigma", "gyroscope_random_walk"),
    "update_rate": ("imu_rate", "update_rate"),
}

# Used only when the calibration file has no IMU noise entry. Generic consumer
# MEMS values (continuous time).
DEFAULT_IMU_NOISE = {
    "accelerometer_noise_density": 1.0e-2,  # m/s^2/sqrt(Hz)
    "accelerometer_random_walk": 1.0e-3,  # m/s^3/sqrt(Hz)
    "gyroscope_noise_density": 1.0e-3,  # rad/s/sqrt(Hz)
    "gyroscope_random_walk": 1.0e-4,  # rad/s^2/sqrt(Hz)
    "update_rate": 1000.0,  # Hz (Aria right IMU)
}

# The noise model Basalt-VIO-Kosha settled on for LaMAria (its "tuned" model,
# the values Basalt ships for consumer IMUs). The LaMAria file holds datasheet
# densities, which describe a perfect sensor at rest: the accelerometer noise
# is 20 times smaller than here, so an estimator trusts the IMU far more than
# the 1 px visual measurements.
TUNED_IMU_NOISE = {
    "accelerometer_noise_density": 1.6e-2,
    "accelerometer_random_walk": 1.0e-3,
    "gyroscope_noise_density": 2.82e-4,
    "gyroscope_random_walk": 1.0e-4,
}


@dataclass
class Calibration:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    T_imu_cam: np.ndarray  # (4,4)
    imu_noise: Dict[str, float]  # keys of DEFAULT_IMU_NOISE
    imu_noise_source: str

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    def normalize(self, px: np.ndarray) -> np.ndarray:
        """Pixel positions (N,2) -> normalized image coordinates (N,2)."""
        px = np.asarray(px, dtype=np.float64).reshape(-1, 2)
        return np.stack([(px[:, 0] - self.cx) / self.fx, (px[:, 1] - self.cy) / self.fy], axis=1)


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


def _transform(entry: Dict[str, Any]) -> np.ndarray:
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


def load_lamaria_calibration(
    path: str, imu_noise: str = "tuned", imu_noise_scale: float = 1.0
) -> Calibration:
    """imu_noise: "datasheet" uses the densities of the file; "tuned" uses
    TUNED_IMU_NOISE. imu_noise_scale multiplies all four values after that."""
    if imu_noise not in ("datasheet", "tuned"):
        raise ValueError(f"unknown imu_noise {imu_noise!r}")
    with open(path) as f:
        calib = json.load(f)

    imu_entry = calib.get("imu0", {}).get("T_b_s")
    if imu_entry and not np.allclose(_transform(imu_entry), np.eye(4), atol=1e-9):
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
        raise KeyError(f"{path}: no cam0 entry")

    model = str(cam.get("model", "PINHOLE")).upper()
    if model != "PINHOLE":
        raise ValueError(
            f"{path}: camera model {model}; use the LaMAria pinhole calibration "
            "together with the ASL folder (undistorted images)"
        )
    fx, fy, cx, cy = [float(v) for v in cam["params"][:4]]
    res = cam["resolution"]

    noise, missing = {}, []
    for key, default in DEFAULT_IMU_NOISE.items():
        value = _find_key(calib, IMU_KEY_ALIASES[key])
        if value is None:
            missing.append(key)
            value = default
        noise[key] = value
    source = "datasheet values of the calibration file"
    if imu_noise == "tuned":
        noise.update(TUNED_IMU_NOISE)
        source = "tuned model of Basalt-VIO-Kosha"
    elif missing:
        print(f"WARNING: {path} has no {missing}; using generic defaults")
        source += f" (generic defaults for {', '.join(missing)})"
    for key in TUNED_IMU_NOISE:
        noise[key] *= float(imu_noise_scale)
    if imu_noise_scale != 1.0:
        source += f", scaled by {imu_noise_scale:g}"

    return Calibration(
        fx=fx, fy=fy, cx=cx, cy=cy,
        width=int(res["width"]), height=int(res["height"]),
        T_imu_cam=_transform(cam["T_b_s"]),
        imu_noise=noise,
        imu_noise_source=source,
    )


@dataclass
class RvioSettings:
    """The tunable part of the R-VIO settings file. The defaults are the ones
    of config/rvio_euroc.yaml unless a comment says otherwise."""

    camera_fps: float = 20.0
    imu_rate: float = 1000.0
    gravity: float = 9.81
    small_angle: float = 0.001745329
    time_offset_s: float = 0.0  # t_imu = t_cam + offset
    # Standard deviation of a feature position [px]. DISK keypoints sit on
    # the pixel grid of its score map (no sub-pixel refinement).
    sigma_px: float = 1.0
    # Features followed per image. R-VIO's value for its KLT front end is 200;
    # one track per 40 px cell of a LaMAria image gives up to 285.
    max_features: int = 300
    max_tracking_length: int = 15
    min_tracking_length: int = 3
    # Moving detection of the initialization [rad, m] per image interval
    init_threshold_angle: float = 0.005
    init_threshold_displacement: float = 0.01
    enable_alignment: int = 1
    # Initial standard deviations of the velocity [m/s] and of the gravity
    # direction (unit vector). 0: as in the original code, which assumes that
    # the device stands still when the filter starts.
    init_velocity_sigma: float = 0.0
    init_gravity_sigma: float = 0.0


def write_rvio_settings(calib: Calibration, settings: RvioSettings, path: str) -> None:
    """Write the YAML file read by R-VIO (cv::FileStorage)."""
    n = calib.imu_noise
    sigma = settings.sigma_px / min(calib.fx, calib.fy)
    T = calib.T_imu_cam
    rows = ",\n           ".join(", ".join(f"{v:.12g}" for v in T[r]) for r in range(4))
    text = f"""%YAML:1.0

# Written by kosha/run_rvio.py from the LaMAria calibration.
# Layout and names as in config/rvio_euroc.yaml.

#--------------------------------------------------------------------------------------------
# IMU Parameters.
#--------------------------------------------------------------------------------------------

# IMU data rate
IMU.dps: {settings.imu_rate:.6g}

# IMU sensor noise ({calib.imu_noise_source})
IMU.sigma_g: {n["gyroscope_noise_density"]:.8e}
IMU.sigma_wg: {n["gyroscope_random_walk"]:.8e}
IMU.sigma_a: {n["accelerometer_noise_density"]:.8e}
IMU.sigma_wa: {n["accelerometer_random_walk"]:.8e}

# Gravity
IMU.nG: {settings.gravity:.6g}

# Threshold of small angle [rad] (<.1deg)
IMU.nSmallAngle: {settings.small_angle:.10g}

#--------------------------------------------------------------------------------------------
# Camera Parameters (cam0, images undistorted to the pinhole model).
#--------------------------------------------------------------------------------------------

# Camera frame rate
Camera.fps: {settings.camera_fps:.6g}

# Is RGB or not
Camera.RGB: 0

# Is fisheye or not
Camera.Fisheye: 0

# Camera image resolution
Camera.width: {calib.width}
Camera.height: {calib.height}

# Camera intrinsics
Camera.fx: {calib.fx:.10g}
Camera.fy: {calib.fy:.10g}
Camera.cx: {calib.cx:.10g}
Camera.cy: {calib.cy:.10g}

Camera.k1: 0.0
Camera.k2: 0.0
Camera.p1: 0.0
Camera.p2: 0.0

# Camera image noise (1/f): {settings.sigma_px:g} px
Camera.sigma_px: {sigma:.10g}
Camera.sigma_py: {sigma:.10g}

# Camera extrinsics [B:IMU,C0:cam0]
Camera.T_BC0: !!opencv-matrix
    rows: 4
    cols: 4
    dt: d
    data: [{rows}]

# Timeshift of camera to IMU [s] (t_imu=t_cam+shift)
Camera.nTimeOffset: {settings.time_offset_s:.9g}

#--------------------------------------------------------------------------------------------
# Tracker Parameters.
#--------------------------------------------------------------------------------------------

# Number of features per image
Tracker.nFeatures: {int(settings.max_features)}

# Max. tracking length
Tracker.nMaxTrackingLength: {int(settings.max_tracking_length)}

# Min. tracking length
Tracker.nMinTrackingLength: {int(settings.min_tracking_length)}

# Only read by the original front end (KLT + 2-point RANSAC of the ROS node);
# the features of rvio_offline come from the tracks file.
Tracker.nMinDist: 15
Tracker.nQualLvl: 0.01
Tracker.nBlockSizeX: 150
Tracker.nBlockSizeY: 120
Tracker.EnableEqualizer: 1
Tracker.UseSampson: 1
Tracker.nInlierThrd: 1e-5

#--------------------------------------------------------------------------------------------
# Initialization Parameters.
#--------------------------------------------------------------------------------------------

# Thresholds for moving detection [rad,m]
INI.nThresholdAngle: {settings.init_threshold_angle:.6g}
INI.nThresholdDispl: {settings.init_threshold_displacement:.6g}

# Use gravity alignment or not
INI.EnableAlignment: {int(settings.enable_alignment)}

# Record the outputs or not
INI.RecordOutputs: 1

# Initial standard deviation of the velocity [m/s] and of the gravity
# direction (additions; 0 = original behaviour, a start at rest)
INI.nSigmaVel: {settings.init_velocity_sigma:.6g}
INI.nSigmaGravity: {settings.init_gravity_sigma:.6g}

#--------------------------------------------------------------------------------------------
# Display Parameters (ROS node only).
#--------------------------------------------------------------------------------------------

# Size of point
Landmark.nScale: 0.03

# Publishing rate
Landmark.nPubRate: 5
"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
