"""LaMAria benchmark helpers.

The ASL folders of LaMAria contain images undistorted to the PINHOLE model and
ship with a "pinhole calibration" JSON:

    {"cam0": {"model": "PINHOLE", "params": [fx, fy, cx, cy],
              "resolution": {"width": W, "height": H},
              "T_b_s": {"qvec": [qx, qy, qz, qw], "tvec": [x, y, z]}},
     "cam1": {...},
     "imu0": {"acc_noise_density": ..., "gyro_noise_density": ...,
              "acc_bias_random_walk_sigma": ...,
              "gyro_bias_random_walk_sigma": ..., "imu_rate": 1000}}

The body frame is the right IMU, so ``T_b_s`` of a camera is ``T_imu_cam``.
This module converts that file to the calibration JSON Basalt reads.

Copy of kosha_vio/lamaria.py of Basalt-VIO-Kosha, so that the MSCKF runs on
the calibration that pipeline uses. The benchmark keeps the Basalt layout as
its calibration file (calib.json of a run); the MSCKF reads the extrinsics,
the pinhole intrinsics and, if asked to, the IMU noise from it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

# Key names used by the LaMAria calibration files, followed by the Kalibr names.
IMU_KEY_ALIASES = {
    "accelerometer_noise_density": ("acc_noise_density", "accelerometer_noise_density"),
    "accelerometer_random_walk": ("acc_bias_random_walk_sigma", "accelerometer_random_walk"),
    "gyroscope_noise_density": ("gyro_noise_density", "gyroscope_noise_density"),
    "gyroscope_random_walk": ("gyro_bias_random_walk_sigma", "gyroscope_random_walk"),
    "update_rate": ("imu_rate", "update_rate"),
}

# Used only when the calibration file has no IMU noise entry. Generic consumer
# MEMS values (continuous time); tune for the Aria IMU if this fallback is hit.
DEFAULT_IMU_NOISE = {
    "accelerometer_noise_density": 1.0e-2,  # m/s^2/sqrt(Hz)
    "accelerometer_random_walk": 1.0e-3,  # m/s^3/sqrt(Hz)
    "gyroscope_noise_density": 1.0e-3,  # rad/s/sqrt(Hz)
    "gyroscope_random_walk": 1.0e-4,  # rad/s^2/sqrt(Hz)
    "update_rate": 1000.0,  # Hz (Aria right IMU)
}


# Noise model Basalt ships for the consumer IMUs it was tuned on (its EuRoC
# and TUM-VI calibration files). The LaMAria file holds datasheet densities,
# which describe a perfect sensor at rest: the accelerometer noise is 20 times
# smaller than here, so the back end trusts the IMU far more than the 1 px
# visual measurements and cannot correct it; the bias random walks are 2.4 and
# 6.4 times larger, so the biases are free to absorb whatever does not fit
# (in the version 1 runs the accelerometer bias moved by 0.03-0.11 m/s^2 and
# the gyroscope bias by up to 0.36 deg/s within ten seconds).
TUNED_IMU_NOISE = {
    "accelerometer_noise_density": 1.6e-2,
    "accelerometer_random_walk": 1.0e-3,
    "gyroscope_noise_density": 2.82e-4,
    "gyroscope_random_walk": 1.0e-4,
}


def is_basalt_calibration(path: str) -> bool:
    with open(path) as f:
        data = json.load(f)
    return isinstance(data, dict) and "T_imu_cam" in data.get("value0", {})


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


def _transform(entry: Dict[str, Any]):
    """T_b_s entry -> (R 3x3, t 3) as nested lists (quaternion order xyzw:
    the identity is written [0, 0, 0, 1] in the LaMAria files)."""
    qx, qy, qz, qw = [float(v) for v in entry["qvec"]]
    n = (qx * qx + qy * qy + qz * qz + qw * qw) ** 0.5
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    R = [
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ]
    return R, [float(v) for v in entry["tvec"]]


def imu_is_body(calib: Dict[str, Any], tol: float = 1e-9) -> bool:
    """True if the IMU frame is the body frame (imu0.T_b_s is the identity or
    absent), which is what the conversion assumes."""
    entry = calib.get("imu0", {}).get("T_b_s")
    if not entry:
        return True
    R, t = _transform(entry)
    off = max(abs(R[i][j] - (1.0 if i == j else 0.0)) for i in range(3) for j in range(3))
    return off < tol and max(abs(v) for v in t) < tol


def convert_calibration(
    lamaria_json: str,
    basalt_json: str,
    imu_noise_scale: float = 1.0,
    imu_noise: str = "tuned",
) -> Dict[str, Any]:
    """Write a Basalt calibration from a LaMAria pinhole calibration.

    imu_noise: "datasheet" uses the densities of the file; "tuned" uses the
        noise model Basalt ships for consumer IMUs (see TUNED_IMU_NOISE).
    imu_noise_scale multiplies all four values after that.
    """
    if imu_noise not in ("datasheet", "tuned"):
        raise ValueError(f"unknown imu_noise {imu_noise!r}")
    with open(lamaria_json) as f:
        calib = json.load(f)

    if not imu_is_body(calib):
        raise ValueError(
            f"{lamaria_json}: imu0.T_b_s is not the identity, so the camera "
            "extrinsics are not T_imu_cam; this layout is not supported"
        )

    cams = [
        _camera_entry(calib, ("cam0", "camera-slam-left")),
        _camera_entry(calib, ("cam1", "camera-slam-right")),
    ]

    T_imu_cam, intrinsics, resolution = [], [], []
    for cam in cams:
        model = str(cam.get("model", "PINHOLE")).upper()
        if model != "PINHOLE":
            raise ValueError(
                f"camera model {model} is not supported by Basalt; use the "
                "LaMAria pinhole calibration together with the ASL folder "
                "(undistorted images)"
            )
        fx, fy, cx, cy = [float(v) for v in cam["params"][:4]]
        qx, qy, qz, qw = [float(v) for v in cam["T_b_s"]["qvec"]]
        px, py, pz = [float(v) for v in cam["T_b_s"]["tvec"]]

        T_imu_cam.append(
            {"px": px, "py": py, "pz": pz, "qx": qx, "qy": qy, "qz": qz, "qw": qw}
        )
        intrinsics.append(
            {
                "camera_type": "pinhole",
                "intrinsics": {"fx": fx, "fy": fy, "cx": cx, "cy": cy},
            }
        )
        res = cam["resolution"]
        resolution.append([int(res["width"]), int(res["height"])])

    noise, missing = {}, []
    for key, default in DEFAULT_IMU_NOISE.items():
        value = _find_key(calib, IMU_KEY_ALIASES[key])
        if value is None:
            missing.append(key)
            value = default
        noise[key] = value
    if missing:
        print(
            f"WARNING: {lamaria_json} has no {missing}; using generic defaults "
            f"{ {k: DEFAULT_IMU_NOISE[k] for k in missing} }"
        )

    if imu_noise == "tuned":
        noise.update(TUNED_IMU_NOISE)

    s = float(imu_noise_scale)
    out = {
        "value0": {
            "T_imu_cam": T_imu_cam,
            "intrinsics": intrinsics,
            "resolution": resolution,
            # accelerometer: bias (3) + scale/misalignment (6); gyro: 3 + 9
            "calib_accel_bias": [0.0] * 9,
            "calib_gyro_bias": [0.0] * 12,
            "imu_update_rate": noise["update_rate"],
            "accel_noise_std": [s * noise["accelerometer_noise_density"]] * 3,
            "gyro_noise_std": [s * noise["gyroscope_noise_density"]] * 3,
            "accel_bias_std": [s * noise["accelerometer_random_walk"]] * 3,
            "gyro_bias_std": [s * noise["gyroscope_random_walk"]] * 3,
            "cam_time_offset_ns": 0,
            "vignette": [],
        }
    }

    Path(basalt_json).parent.mkdir(parents=True, exist_ok=True)
    with open(basalt_json, "w") as f:
        json.dump(out, f, indent=4)
    return out
