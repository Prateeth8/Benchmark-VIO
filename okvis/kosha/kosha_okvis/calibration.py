"""Stereo rig and IMU calibration for the LaMAria ASL folders, and the OKVIS
configuration file written from it.

Reads the same files as Basalt-VIO-Kosha:

  * the LaMAria "pinhole calibration" JSON that ships with the undistorted
    images (``cam0`` / ``cam1`` with ``params`` [fx, fy, cx, cy],
    ``resolution`` and ``T_b_s``; the body frame is the right IMU, so
    ``T_b_s`` of a camera is ``T_imu_cam``; ``imu0`` with the noise
    densities), or
  * a Basalt calibration JSON (``value0.T_imu_cam`` ...), e.g. the
    ``basalt_calib.json`` a Basalt-VIO-Kosha run writes.

The LaMAria ASL images are undistorted, so the cameras are pinhole cameras
without distortion. OKVIS gets them as its pinhole model with radial-tangential
distortion and all coefficients zero.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
                "use the pinhole (undistorted) images"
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
    return rig


# --------------------------------------------------------------------- IMU --

# Key names of the LaMAria calibration files, followed by the Kalibr names.
_IMU_KEYS = {
    "accelerometer_noise_density": ("acc_noise_density", "accelerometer_noise_density"),
    "accelerometer_random_walk": ("acc_bias_random_walk_sigma", "accelerometer_random_walk"),
    "gyroscope_noise_density": ("gyro_noise_density", "gyroscope_noise_density"),
    "gyroscope_random_walk": ("gyro_bias_random_walk_sigma", "gyroscope_random_walk"),
    "update_rate": ("imu_rate", "update_rate"),
}
_NOISE_KEYS = (
    "accelerometer_noise_density",
    "accelerometer_random_walk",
    "gyroscope_noise_density",
    "gyroscope_random_walk",
)

# Continuous-time noise models (white noise density, bias random walk).
IMU_NOISE_MODELS = {
    # The model Basalt-VIO-Kosha uses by default ("tuned"): what Basalt ships
    # for consumer IMUs. The densities of the LaMAria file describe a perfect
    # sensor at rest (accelerometer noise 20 times smaller), which makes an
    # estimator trust the IMU far more than the visual measurements.
    "tuned": {
        "accelerometer_noise_density": 1.6e-2,  # m/s^2/sqrt(Hz)
        "accelerometer_random_walk": 1.0e-3,  # m/s^3/sqrt(Hz)
        "gyroscope_noise_density": 2.82e-4,  # rad/s/sqrt(Hz)
        "gyroscope_random_walk": 1.0e-4,  # rad/s^2/sqrt(Hz)
    },
    # The values of the configuration files OKVIS ships (EuRoC, VI-Sensor).
    "okvis": {
        "accelerometer_noise_density": 8.0e-3,
        "accelerometer_random_walk": 4.0e-5,
        "gyroscope_noise_density": 12.0e-4,
        "gyroscope_random_walk": 4.0e-6,
    },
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


def load_imu_noise(path: str, model: str = "tuned", scale: float = 1.0) -> Dict[str, float]:
    """IMU noise for the estimator.

    model: "tuned" / "okvis" (see IMU_NOISE_MODELS) or "datasheet" (the
        densities of the calibration file). The update rate always comes from
        the file (1000 Hz if it has none).
    scale multiplies the four noise values.
    """
    if model not in ("tuned", "okvis", "datasheet"):
        raise ValueError(f"unknown IMU noise model {model!r}")
    with open(path) as f:
        calib = json.load(f)

    if isinstance(calib, dict) and "T_imu_cam" in calib.get("value0", {}):
        v = calib["value0"]
        file_values = {
            "accelerometer_noise_density": float(v["accel_noise_std"][0]),
            "accelerometer_random_walk": float(v["accel_bias_std"][0]),
            "gyroscope_noise_density": float(v["gyro_noise_std"][0]),
            "gyroscope_random_walk": float(v["gyro_bias_std"][0]),
            "update_rate": float(v.get("imu_update_rate", 1000.0)),
        }
    else:
        file_values = {k: _find_key(calib, keys) for k, keys in _IMU_KEYS.items()}

    noise = {"update_rate": file_values.get("update_rate") or 1000.0}
    if model == "datasheet":
        missing = [k for k in _NOISE_KEYS if file_values.get(k) is None]
        if missing:
            raise ValueError(f"{path} has no {missing}; use --imu-noise tuned or okvis")
        noise.update({k: file_values[k] for k in _NOISE_KEYS})
    else:
        noise.update(IMU_NOISE_MODELS[model])
    for k in _NOISE_KEYS:
        noise[k] = float(noise[k]) * float(scale)
    return noise


# ------------------------------------------------------------ OKVIS config --

def _real(value: float) -> str:
    """A number OpenCV's YAML reader takes as a real (OKVIS checks isReal())."""
    text = repr(float(value))
    return text if ("." in text or "e" in text) else text + ".0"


def _matrix(T: np.ndarray, indent: str) -> str:
    rows = [", ".join(_real(v) for v in row) for row in np.asarray(T, dtype=np.float64)]
    return "[" + (",\n" + indent + " ").join(rows) + "]"


def write_okvis_config(
    path: str,
    rig: Rig,
    imu_noise: Dict[str, float],
    camera_rate_hz: float,
    num_keyframes: int = 5,
    num_imu_frames: int = 3,
    min_iterations: int = 3,
    max_iterations: int = 10,
    gyro_saturation: float = 8.7,
    accel_saturation: float = 39.0,
    sigma_bg: float = 0.03,
    sigma_ba: float = 0.1,
    gravity: float = 9.81,
) -> None:
    """Write the YAML configuration okvis::VioParametersReader loads.

    Cameras: T_SC = T_imu_cam (the OKVIS sensor frame S is the IMU), pinhole
    with zero radial-tangential distortion.
    gyro_saturation / accel_saturation: beyond these OKVIS multiplies the noise
    of a sample by 100. The defaults are the measuring range assumed for the
    1 kHz IMU of the Aria glasses (500 deg/s, 4 g).
    sigma_bg / sigma_ba: prior of the biases at the first frame (OKVIS values).
    """
    lines = ["%YAML:1.0", "# written by kosha/run_okvis.py from the LaMAria calibration", "cameras:"]
    for cam in range(rig.num_cams):
        fx, fy, cx, cy = [float(v) for v in rig.K[cam]]
        width, height = rig.size[cam]
        lines += [
            "     - {T_SC:",
            "        " + _matrix(rig.T_imu_cam[cam], "        ") + ",",
            f"        image_dimension: [{int(width)}, {int(height)}],",
            "        distortion_coefficients: [0.0, 0.0, 0.0, 0.0],",
            "        distortion_type: radialtangential,",
            f"        focal_length: [{_real(fx)}, {_real(fy)}],",
            f"        principal_point: [{_real(cx)}, {_real(cy)}]}}",
            "",
        ]
    imu_rate = int(round(imu_noise["update_rate"]))
    lines += [
        "camera_params:",
        f"    camera_rate: {max(1, int(round(camera_rate_hz)))}",
        "    sigma_absolute_translation: 0.0",
        "    sigma_absolute_orientation: 0.0",
        "    sigma_c_relative_translation: 0.0",
        "    sigma_c_relative_orientation: 0.0",
        "    timestamp_tolerance: 0.005",
        "",
        "imu_params:",
        f"    a_max: {_real(accel_saturation)} # acceleration saturation [m/s^2]",
        f"    g_max: {_real(gyro_saturation)} # gyro saturation [rad/s]",
        f"    sigma_g_c: {_real(imu_noise['gyroscope_noise_density'])} # gyro noise density [rad/s/sqrt(Hz)]",
        f"    sigma_a_c: {_real(imu_noise['accelerometer_noise_density'])} # accelerometer noise density [m/s^2/sqrt(Hz)]",
        f"    sigma_bg: {_real(sigma_bg)} # gyro bias prior [rad/s]",
        f"    sigma_ba: {_real(sigma_ba)} # accelerometer bias prior [m/s^2]",
        f"    sigma_gw_c: {_real(imu_noise['gyroscope_random_walk'])} # gyro drift noise density [rad/s^2/sqrt(Hz)]",
        f"    sigma_aw_c: {_real(imu_noise['accelerometer_random_walk'])} # accelerometer drift noise density [m/s^3/sqrt(Hz)]",
        "    tau: 3600.0 # reversion time constant, currently not in use [s]",
        f"    g: {_real(gravity)} # Earth's acceleration due to gravity [m/s^2]",
        "    a0: [ 0.0, 0.0, 0.0 ] # Accelerometer bias [m/s^2]",
        f"    imu_rate: {imu_rate}",
        "    # tranform Body-Sensor (IMU)",
        "    T_BS:",
        "        " + _matrix(np.eye(4), "        "),
        "",
        f"numKeyframes: {int(num_keyframes)} # number of keyframes in optimisation window",
        f"numImuFrames: {int(num_imu_frames)} # number of frames linked by most recent nonlinear IMU error terms",
        "",
        "ceres_options:",
        f"    minIterations: {int(min_iterations)}",
        f"    maxIterations: {int(max_iterations)}",
        "    timeLimit: -1.0   # the runner processes every frame completely (blocking mode)",
        "",
        "# BRISK detection: unused, the keypoints come from the external front end",
        "detection_options:",
        "    threshold: 40.0",
        "    octaves: 0",
        "    maxNoKeypoints: 400",
        "",
        "imageDelay: 0.0",
        "displayImages: false",
        "useDriver: false",
        "",
        "publishing_options:",
        f"    publish_rate: {imu_rate}",
        "    publishLandmarks: false",
        "    landmarkQualityThreshold: 1.0e-2",
        "    maximumLandmarkQuality: 0.05",
        "    maxPathLength: 20",
        "    publishImuPropagatedState: false   # one optimised state per frame",
        "    T_Wc_W:",
        "        " + _matrix(np.eye(4), "        "),
        "    trackedBodyFrame: B",
        "    velocitiesFrame: Wc",
        "",
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines))
