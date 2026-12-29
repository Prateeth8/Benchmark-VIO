"""LaMAria calibration -> OpenVINS configuration.

The ASL folders of LaMAria contain images undistorted to the PINHOLE model and
ship with a "pinhole calibration" JSON (the layout Basalt-VIO-Kosha reads):

    {"cam0": {"model": "PINHOLE", "params": [fx, fy, cx, cy],
              "resolution": {"width": W, "height": H},
              "T_b_s": {"qvec": [qx, qy, qz, qw], "tvec": [x, y, z]}},
     "cam1": {...},
     "imu0": {"acc_noise_density": ..., "gyro_noise_density": ...,
              "acc_bias_random_walk_sigma": ...,
              "gyro_bias_random_walk_sigma": ..., "imu_rate": 1000}}

The body frame is the right IMU, so ``T_b_s`` of a camera is ``T_imu_cam``,
which is what OpenVINS calls T_imu_cam (R_CtoI, p_CinI) in its Kalibr-style
camera file. A Basalt calibration JSON (``value0.T_imu_cam``, as written by
Basalt-VIO-Kosha into its run folders) is accepted as well.

OpenVINS reads three YAML files: the estimator configuration and, referenced
from it, the IMU file and the camera file. ``write_openvins_config`` writes
all three into one folder.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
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

# Used only when the calibration file has no IMU noise entry (continuous time).
DEFAULT_IMU_NOISE = {
    "accelerometer_noise_density": 1.0e-2,  # m/s^2/sqrt(Hz)
    "accelerometer_random_walk": 1.0e-3,  # m/s^3/sqrt(Hz)
    "gyroscope_noise_density": 1.0e-3,  # rad/s/sqrt(Hz)
    "gyroscope_random_walk": 1.0e-4,  # rad/s^2/sqrt(Hz)
    "update_rate": 1000.0,  # Hz (Aria right IMU)
}

# The noise model Basalt-VIO-Kosha uses from its version 3 on. The LaMAria
# file holds datasheet densities, which describe a perfect sensor at rest: the
# accelerometer noise is 20 times smaller than here, so an estimator trusts
# the IMU far more than the 1 px visual measurements; the bias random walks
# are 2.4 and 6.4 times larger, so the biases absorb whatever does not fit.
TUNED_IMU_NOISE = {
    "accelerometer_noise_density": 1.6e-2,
    "accelerometer_random_walk": 1.0e-3,
    "gyroscope_noise_density": 2.82e-4,
    "gyroscope_random_walk": 1.0e-4,
}


@dataclass
class PinholeCamera:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    T_imu_cam: np.ndarray  # 4x4: camera frame -> IMU frame

    @property
    def focal(self) -> float:
        return 0.5 * (self.fx + self.fy)

    def normalize(self, px: np.ndarray) -> np.ndarray:
        """(N,2) pixels -> (N,2) normalized image coordinates (z = 1)."""
        px = np.asarray(px, dtype=np.float64).reshape(-1, 2)
        return np.stack([(px[:, 0] - self.cx) / self.fx, (px[:, 1] - self.cy) / self.fy], axis=1)

    def bearings(self, px: np.ndarray) -> np.ndarray:
        """(N,2) pixels -> (N,3) unit vectors in the camera frame."""
        n = self.normalize(px)
        b = np.concatenate([n, np.ones((len(n), 1))], axis=1)
        return b / np.linalg.norm(b, axis=1, keepdims=True)


@dataclass
class RigCalibration:
    cameras: List[PinholeCamera]
    imu_noise: Dict[str, float]  # continuous-time densities + update_rate
    source: str = ""
    notes: List[str] = field(default_factory=list)

    def T_cam0_cam1(self) -> np.ndarray:
        return np.linalg.inv(self.cameras[0].T_imu_cam) @ self.cameras[1].T_imu_cam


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


def _pose_matrix(q_xyzw: Sequence[float], t: Sequence[float]) -> np.ndarray:
    """Quaternion (x, y, z, w: the identity is [0, 0, 0, 1] in the LaMAria
    files) and translation -> 4x4."""
    qx, qy, qz, qw = [float(v) for v in q_xyzw]
    n = (qx * qx + qy * qy + qz * qz + qw * qw) ** 0.5
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    T = np.eye(4)
    T[:3, :3] = [
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ]
    T[:3, 3] = [float(v) for v in t]
    return T


def _camera_entry(calib: Dict[str, Any], labels) -> Dict[str, Any]:
    for label in labels:
        if label in calib:
            return calib[label]
    raise KeyError(f"none of the camera labels {labels} found in the calibration")


def _load_lamaria(calib: Dict[str, Any], path: str) -> RigCalibration:
    imu_pose = calib.get("imu0", {}).get("T_b_s")
    if imu_pose:
        T = _pose_matrix(imu_pose["qvec"], imu_pose["tvec"])
        if np.abs(T - np.eye(4)).max() > 1e-9:
            raise ValueError(
                f"{path}: imu0.T_b_s is not the identity, so the camera extrinsics "
                "are not T_imu_cam; this layout is not supported"
            )
    cams = []
    for labels in (("cam0", "camera-slam-left"), ("cam1", "camera-slam-right")):
        cam = _camera_entry(calib, labels)
        model = str(cam.get("model", "PINHOLE")).upper()
        if model != "PINHOLE":
            raise ValueError(
                f"{path}: camera model {model} is not supported; use the LaMAria pinhole "
                "calibration together with the ASL folder (undistorted images)"
            )
        fx, fy, cx, cy = [float(v) for v in cam["params"][:4]]
        res = cam["resolution"]
        cams.append(PinholeCamera(
            fx, fy, cx, cy, int(res["width"]), int(res["height"]),
            _pose_matrix(cam["T_b_s"]["qvec"], cam["T_b_s"]["tvec"]),
        ))

    noise, notes = {}, []
    for key, default in DEFAULT_IMU_NOISE.items():
        value = _find_key(calib, IMU_KEY_ALIASES[key])
        if value is None:
            notes.append(f"no {key} in the calibration file; generic default {default:g} used")
            value = default
        noise[key] = value
    return RigCalibration(cams, noise, source=path, notes=notes)


def _load_basalt(calib: Dict[str, Any], path: str) -> RigCalibration:
    v = calib["value0"]
    cams = []
    for pose, intr, res in zip(v["T_imu_cam"], v["intrinsics"], v["resolution"]):
        if intr["camera_type"] != "pinhole":
            raise ValueError(f"{path}: camera type {intr['camera_type']} is not supported (pinhole only)")
        k = intr["intrinsics"]
        cams.append(PinholeCamera(
            float(k["fx"]), float(k["fy"]), float(k["cx"]), float(k["cy"]), int(res[0]), int(res[1]),
            _pose_matrix([pose["qx"], pose["qy"], pose["qz"], pose["qw"]],
                         [pose["px"], pose["py"], pose["pz"]]),
        ))
    noise = {
        "accelerometer_noise_density": float(v["accel_noise_std"][0]),
        "accelerometer_random_walk": float(v["accel_bias_std"][0]),
        "gyroscope_noise_density": float(v["gyro_noise_std"][0]),
        "gyroscope_random_walk": float(v["gyro_bias_std"][0]),
        "update_rate": float(v.get("imu_update_rate", 1000.0)),
    }
    return RigCalibration(cams, noise, source=path)


def load_calibration(path: str, imu_noise: str = "tuned", imu_noise_scale: float = 1.0) -> RigCalibration:
    """Read a LaMAria pinhole calibration (or a Basalt calibration).

    imu_noise: "datasheet" keeps the densities of the file; "tuned" replaces
        them with TUNED_IMU_NOISE. imu_noise_scale multiplies all four.
    """
    if imu_noise not in ("datasheet", "tuned"):
        raise ValueError(f"unknown imu_noise {imu_noise!r}")
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict) and "T_imu_cam" in data.get("value0", {}):
        rig = _load_basalt(data, path)
    else:
        rig = _load_lamaria(data, path)
    if len(rig.cameras) < 1:
        raise ValueError(f"{path}: no camera found")
    if imu_noise == "tuned":
        rig.imu_noise.update(TUNED_IMU_NOISE)
    for key in TUNED_IMU_NOISE:
        rig.imu_noise[key] *= float(imu_noise_scale)
    return rig


# --------------------------------------------------------------------------
# OpenVINS configuration
# --------------------------------------------------------------------------

# Estimator settings (keys of open_vins/config/*/estimator_config.yaml, in the
# order of that file). Where a value differs from OpenVINS' EuRoC file the
# reason is given. Every entry can be overridden with --ov-set KEY=VALUE.
ESTIMATOR_DEFAULTS: Dict[str, Any] = {
    "verbosity": "INFO",
    "use_fej": True,
    "integration": "rk4",
    "use_stereo": True,
    "max_cameras": 2,
    # Aria ships a factory calibration and the images are already undistorted
    # (the distortion coefficients are exactly zero), so the camera calibration
    # is kept fixed; the time offset is cheap to estimate and stays on.
    "calib_cam_extrinsics": False,
    "calib_cam_intrinsics": False,
    "calib_cam_timeoffset": True,
    "calib_imu_intrinsics": False,
    "calib_imu_g_sensitivity": False,
    "max_clones": 11,
    "max_slam": 50,
    "max_slam_in_update": 25,
    "max_msckf_in_update": 40,
    "dt_slam_delay": 2,
    "gravity_mag": 9.81,
    "feat_rep_msckf": "GLOBAL_3D",
    "feat_rep_slam": "ANCHORED_MSCKF_INVERSE_DEPTH",
    "feat_rep_aruco": "ANCHORED_MSCKF_INVERSE_DEPTH",
    # A head-worn device may stand still at the start: with zero-velocity
    # updates the filter can initialize while standing instead of waiting for
    # the first movement. Disparity based, and only until the first movement.
    "try_zupt": True,
    "zupt_chi2_multipler": 0,
    "zupt_max_velocity": 0.1,
    "zupt_noise_multiplier": 10,
    "zupt_max_disparity": 0.5,
    "zupt_only_at_beginning": True,
    "init_window_time": 2.0,
    "init_imu_thresh": 1.0,
    # the images have about half the focal length of EuRoC (241 px vs 458 px)
    "init_max_disparity": 4.0,
    "init_max_features": 50,
    # sequences that start in motion need the dynamic initializer
    "init_dyn_use": True,
    "init_dyn_mle_opt_calib": False,
    "init_dyn_mle_max_iter": 50,
    "init_dyn_mle_max_time": 0.5,  # offline: no need to stop after 50 ms
    "init_dyn_mle_max_threads": 6,
    "init_dyn_num_pose": 6,
    "init_dyn_min_deg": 10.0,
    "init_dyn_inflation_ori": 10,
    "init_dyn_inflation_vel": 100,
    "init_dyn_inflation_bg": 10,
    "init_dyn_inflation_ba": 100,
    "init_dyn_min_rec_cond": 1e-12,
    "init_dyn_bias_g": [0.0, 0.0, 0.0],
    "init_dyn_bias_a": [0.0, 0.0, 0.0],
    "record_timing_information": False,
    "record_timing_filepath": "/tmp/traj_timing.txt",
    "save_total_state": False,
    "filepath_est": "/tmp/ov_estimate.txt",
    "filepath_std": "/tmp/ov_estimate_std.txt",
    "filepath_gt": "/tmp/ov_groundtruth.txt",
    # The tracker settings below are read by OpenVINS but have no effect: the
    # feature tracks come from the Kosha front end.
    "use_klt": True,
    "num_pts": 400,
    "fast_threshold": 20,
    "grid_x": 5,
    "grid_y": 5,
    "min_px_dist": 10,
    "knn_ratio": 0.70,
    # only used by the ROS node, which drops images arriving faster than this;
    # the cameras run at 20 Hz and every frame has tracks
    "track_frequency": 31.0,
    "downsample_cameras": False,
    "num_opencv_threads": 4,
    "histogram_method": "NONE",
    "use_aruco": False,
    "num_aruco": 1024,
    "downsize_aruco": True,
    "up_msckf_sigma_px": 1,
    "up_msckf_chi2_multipler": 1,
    "up_slam_sigma_px": 1,
    "up_slam_chi2_multipler": 1,
    "up_aruco_sigma_px": 1,
    "up_aruco_chi2_multipler": 1,
    "use_mask": False,
    "relative_config_imu": "kalibr_imu_chain.yaml",
    "relative_config_imucam": "kalibr_imucam_chain.yaml",
}


def _yaml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return '"' + v + '"'
    if isinstance(v, (list, tuple)):
        return "[ " + ", ".join(_yaml_value(x) for x in v) + " ]"
    if isinstance(v, int):
        return str(v)
    return repr(float(v))


def parse_override(text: str, defaults: Dict[str, Any]) -> tuple:
    """``KEY=VALUE`` -> (key, value) with the type of the default entry."""
    if "=" not in text:
        raise ValueError(f"--ov-set expects KEY=VALUE, got {text!r}")
    key, raw = text.split("=", 1)
    key, raw = key.strip(), raw.strip()
    if key not in defaults:
        raise ValueError(f"--ov-set: unknown estimator setting {key!r}")
    old = defaults[key]
    if isinstance(old, bool):
        if raw.lower() not in ("true", "false", "1", "0"):
            raise ValueError(f"--ov-set {key}: expected true or false")
        return key, raw.lower() in ("true", "1")
    if isinstance(old, int):
        try:
            return key, int(raw)
        except ValueError:
            return key, float(raw)
    if isinstance(old, float):
        return key, float(raw)
    if isinstance(old, list):
        return key, [float(x) for x in raw.strip("[]").split(",")]
    return key, raw


def _matrix_rows(M: np.ndarray, indent: str = "    ") -> str:
    return "\n".join(
        indent + "- [" + ", ".join(repr(float(x)) for x in row) + "]" for row in np.asarray(M)
    )


def write_openvins_config(
    rig: RigCalibration,
    out_dir: str,
    overrides: Optional[Dict[str, Any]] = None,
    num_cameras: int = 2,
) -> Dict[str, Any]:
    """Write estimator_config.yaml, kalibr_imu_chain.yaml and
    kalibr_imucam_chain.yaml into `out_dir`. Returns the estimator settings."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    num_cameras = min(num_cameras, len(rig.cameras))

    settings = dict(ESTIMATOR_DEFAULTS)
    settings["max_cameras"] = num_cameras
    settings["use_stereo"] = num_cameras > 1
    settings.update(overrides or {})

    lines = ["%YAML:1.0 # written by kosha_ovmaplab/calibration.py from " + Path(rig.source).name, ""]
    lines += [f"{k}: {_yaml_value(v)}" for k, v in settings.items()]
    (out / "estimator_config.yaml").write_text("\n".join(lines) + "\n")

    n = rig.imu_noise
    eye3 = np.eye(3)
    imu = [
        "%YAML:1.0",
        "",
        "imu0:",
        "  T_i_b:",
        _matrix_rows(np.eye(4)),
        f"  accelerometer_noise_density: {n['accelerometer_noise_density']!r}  # [ m / s^2 / sqrt(Hz) ]",
        f"  accelerometer_random_walk: {n['accelerometer_random_walk']!r}  # [ m / s^3 / sqrt(Hz) ]",
        f"  gyroscope_noise_density: {n['gyroscope_noise_density']!r}  # [ rad / s / sqrt(Hz) ]",
        f"  gyroscope_random_walk: {n['gyroscope_random_walk']!r}  # [ rad / s^2 / sqrt(Hz) ]",
        "  rostopic: /imu0",
        "  time_offset: 0.0",
        f"  update_rate: {float(n['update_rate'])!r}",
        '  model: "kalibr"',
        "  Tw:",
        _matrix_rows(eye3),
        "  R_IMUtoGYRO:",
        _matrix_rows(eye3),
        "  Ta:",
        _matrix_rows(eye3),
        "  R_IMUtoACC:",
        _matrix_rows(eye3),
        "  Tg:",
        _matrix_rows(np.zeros((3, 3))),
    ]
    (out / "kalibr_imu_chain.yaml").write_text("\n".join(imu) + "\n")

    cam_lines = ["%YAML:1.0", ""]
    for i, cam in enumerate(rig.cameras[:num_cameras]):
        others = [j for j in range(num_cameras) if j != i]
        cam_lines += [
            f"cam{i}:",
            "  T_imu_cam: # rotation from camera to IMU R_CtoI, position of camera in IMU p_CinI",
            _matrix_rows(cam.T_imu_cam),
            f"  cam_overlaps: [{', '.join(str(j) for j in others)}]",
            "  camera_model: pinhole",
            "  distortion_coeffs: [0.0, 0.0, 0.0, 0.0] # the images are undistorted",
            "  distortion_model: radtan",
            f"  intrinsics: [{cam.fx!r}, {cam.fy!r}, {cam.cx!r}, {cam.cy!r}] # fu, fv, cu, cv",
            f"  resolution: [{cam.width}, {cam.height}]",
            f"  rostopic: /cam{i}/image_raw",
        ]
        if i == 0:
            cam_lines.append("  timeshift_cam_imu: 0.0")
    (out / "kalibr_imucam_chain.yaml").write_text("\n".join(cam_lines) + "\n")
    return settings
