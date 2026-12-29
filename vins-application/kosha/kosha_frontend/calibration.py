"""LaMAria calibration, as Basalt-VIO-Kosha reads it (kosha_vio/lamaria.py).

The ASL folders of LaMAria contain images undistorted to the PINHOLE model and
ship with a "pinhole calibration" JSON::

    {"cam0": {"model": "PINHOLE", "params": [fx, fy, cx, cy],
              "resolution": {"width": W, "height": H},
              "T_b_s": {"qvec": [qx, qy, qz, qw], "tvec": [x, y, z]}},
     "cam1": {...},
     "imu0": {"acc_noise_density": ..., "gyro_noise_density": ...,
              "acc_bias_random_walk_sigma": ...,
              "gyro_bias_random_walk_sigma": ..., "imu_rate": 1000}}

The body frame is the right IMU, so ``T_b_s`` of a camera is ``T_imu_cam``
(a point in the camera frame mapped into the IMU frame).

This module turns that file into a :class:`Calibration`, which

* is the calibration object the front end needs (``num_cams``, ``T_i_c``,
  ``intrinsics``, ``unproject``; in Basalt-VIO-Kosha the compiled back end
  played that role), and
* is written to ``calib.txt`` / ``calibration.json`` of a prepared input
  folder, from which every estimator's own configuration is generated
  (kosha_frontend/systems/).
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

# Used only when the calibration file has no IMU noise entry. Generic consumer
# MEMS values (continuous time).
DEFAULT_IMU_NOISE = {
    "accelerometer_noise_density": 1.0e-2,  # m/s^2/sqrt(Hz)
    "accelerometer_random_walk": 1.0e-3,  # m/s^3/sqrt(Hz)
    "gyroscope_noise_density": 1.0e-3,  # rad/s/sqrt(Hz)
    "gyroscope_random_walk": 1.0e-4,  # rad/s^2/sqrt(Hz)
    "update_rate": 1000.0,  # Hz (Aria right IMU)
}

# Noise model Basalt ships for the consumer IMUs it was tuned on. The LaMAria
# file holds datasheet densities, which describe a perfect sensor at rest: the
# accelerometer noise is 20 times smaller than here, so an estimator trusts
# the IMU far more than the 1 px visual measurements (found in the version 1
# runs of Basalt-VIO-Kosha; "tuned" is its default since version 3).
TUNED_IMU_NOISE = {
    "accelerometer_noise_density": 1.6e-2,
    "accelerometer_random_walk": 1.0e-3,
    "gyroscope_noise_density": 2.82e-4,
    "gyroscope_random_walk": 1.0e-4,
}

GRAVITY = 9.81  # m/s^2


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


def quat_to_matrix(q_xyzw: Sequence[float]) -> np.ndarray:
    """Rotation matrix of a quaternion in xyzw order (the identity is written
    [0, 0, 0, 1] in the LaMAria files)."""
    qx, qy, qz, qw = [float(v) for v in q_xyzw]
    n = (qx * qx + qy * qy + qz * qz + qw * qw) ** 0.5
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """Quaternion xyzw (w >= 0) of a rotation matrix."""
    R = np.asarray(R, dtype=np.float64)
    t = np.trace(R)
    if t > 0:
        s = 2.0 * np.sqrt(1.0 + t)
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(max(1.0 + R[i, i] - R[j, j] - R[k, k], 1e-12))
        q = [0.0, 0.0, 0.0, (R[k, j] - R[j, k]) / s]
        q[i] = 0.25 * s
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
    q = np.asarray(q)
    q = q / np.linalg.norm(q)
    return -q if q[3] < 0 else q


@dataclass
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    T_imu_cam: np.ndarray  # 4x4, camera frame -> IMU frame

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])


@dataclass
class Calibration:
    cameras: List[Camera]
    # continuous-time densities: accelerometer / gyroscope white noise and
    # bias random walks, in the units of DEFAULT_IMU_NOISE
    acc_noise: float
    gyr_noise: float
    acc_walk: float
    gyr_walk: float
    imu_rate: float
    gravity: float = GRAVITY
    # t_imu = t_cam + cam_time_offset_s (0: the two clocks agree)
    cam_time_offset_s: float = 0.0
    image_rate: float = 0.0  # filled by prepare_sequence.py from the timestamps
    info: Dict[str, str] = field(default_factory=dict)

    # ---- interface used by the front end (pybasalt's in Basalt-VIO-Kosha) --

    @property
    def num_cams(self) -> int:
        return len(self.cameras)

    def T_i_c(self, cam: int) -> np.ndarray:
        return self.cameras[cam].T_imu_cam

    def intrinsics(self, cam: int) -> np.ndarray:
        c = self.cameras[cam]
        return np.array([c.fx, c.fy, c.cx, c.cy])

    def unproject(self, cam: int, px: np.ndarray):
        """Pixels (N,2) -> bearing vectors (N,3) with z = 1, and validity."""
        c = self.cameras[cam]
        px = np.asarray(px, dtype=np.float64).reshape(-1, 2)
        b = np.ones((len(px), 3))
        b[:, 0] = (px[:, 0] - c.cx) / c.fx
        b[:, 1] = (px[:, 1] - c.cy) / c.fy
        return b, np.isfinite(b).all(axis=1)

    # ---- derived quantities ------------------------------------------------

    def T_cam_imu(self, cam: int) -> np.ndarray:
        return np.linalg.inv(self.cameras[cam].T_imu_cam)

    def T_c0_c1(self) -> np.ndarray:
        """Camera-1 frame -> camera-0 frame."""
        return self.T_cam_imu(0) @ self.cameras[1].T_imu_cam

    def baseline(self) -> float:
        return float(np.linalg.norm(self.T_c0_c1()[:3, 3])) if self.num_cams > 1 else 0.0

    # ---- files -------------------------------------------------------------

    def to_json(self) -> Dict[str, Any]:
        return {
            "cameras": [
                {"fx": c.fx, "fy": c.fy, "cx": c.cx, "cy": c.cy, "width": c.width,
                 "height": c.height, "T_imu_cam": np.asarray(c.T_imu_cam).tolist()}
                for c in self.cameras
            ],
            "imu": {"acc_noise": self.acc_noise, "gyr_noise": self.gyr_noise,
                    "acc_walk": self.acc_walk, "gyr_walk": self.gyr_walk,
                    "rate": self.imu_rate, "gravity": self.gravity},
            "cam_time_offset_s": self.cam_time_offset_s,
            "image_rate": self.image_rate,
            "info": self.info,
        }

    @staticmethod
    def from_json(data: Dict[str, Any]) -> "Calibration":
        imu = data["imu"]
        return Calibration(
            cameras=[
                Camera(c["fx"], c["fy"], c["cx"], c["cy"], int(c["width"]), int(c["height"]),
                       np.asarray(c["T_imu_cam"], dtype=np.float64))
                for c in data["cameras"]
            ],
            acc_noise=imu["acc_noise"], gyr_noise=imu["gyr_noise"],
            acc_walk=imu["acc_walk"], gyr_walk=imu["gyr_walk"],
            imu_rate=imu["rate"], gravity=imu.get("gravity", GRAVITY),
            cam_time_offset_s=data.get("cam_time_offset_s", 0.0),
            image_rate=data.get("image_rate", 0.0),
            info=dict(data.get("info", {})),
        )

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_json(), f, indent=2)

    @staticmethod
    def load(path) -> "Calibration":
        with open(path) as f:
            return Calibration.from_json(json.load(f))

    def save_text(self, path) -> None:
        """``calib.txt``: one ``key value...`` line each, for the C++ runners
        (native/common/kosha_io.hpp reads it without a JSON library)."""
        lines = [f"num_cams {self.num_cams}"]
        for i, c in enumerate(self.cameras):
            lines.append(f"cam{i}_intrinsics {c.fx!r} {c.fy!r} {c.cx!r} {c.cy!r}")
            lines.append(f"cam{i}_resolution {c.width} {c.height}")
            flat = " ".join(repr(float(v)) for v in np.asarray(c.T_imu_cam).reshape(-1))
            lines.append(f"cam{i}_T_imu_cam {flat}")
        lines += [
            f"imu_noise {self.acc_noise!r} {self.gyr_noise!r} {self.acc_walk!r} {self.gyr_walk!r}",
            f"imu_rate {self.imu_rate!r}",
            f"gravity {self.gravity!r}",
            f"cam_time_offset_s {self.cam_time_offset_s!r}",
            f"image_rate {self.image_rate!r}",
        ]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text("\n".join(lines) + "\n")


def _camera_entry(calib: Dict[str, Any], labels) -> Optional[Dict[str, Any]]:
    for label in labels:
        if label in calib:
            return calib[label]
    return None


def imu_is_body(calib: Dict[str, Any], tol: float = 1e-9) -> bool:
    """True if the IMU frame is the body frame (imu0.T_b_s is the identity or
    absent), which is what the conversion assumes."""
    entry = calib.get("imu0", {}).get("T_b_s")
    if not entry:
        return True
    R = quat_to_matrix(entry["qvec"])
    t = np.asarray(entry["tvec"], dtype=np.float64)
    return bool(np.abs(R - np.eye(3)).max() < tol and np.abs(t).max() < tol)


def load_lamaria_calibration(
    path: str,
    imu_noise: str = "tuned",
    imu_noise_scale: float = 1.0,
    num_cams: int = 2,
) -> Calibration:
    """Read a LaMAria pinhole calibration.

    imu_noise: "datasheet" uses the densities of the file; "tuned" uses the
        noise model Basalt ships for consumer IMUs (see TUNED_IMU_NOISE), the
        default of Basalt-VIO-Kosha.
    imu_noise_scale multiplies all four values after that.
    """
    if imu_noise not in ("datasheet", "tuned"):
        raise ValueError(f"unknown imu_noise {imu_noise!r}")
    with open(path) as f:
        calib = json.load(f)
    if not imu_is_body(calib):
        raise ValueError(
            f"{path}: imu0.T_b_s is not the identity, so the camera extrinsics "
            "are not T_imu_cam; this layout is not supported"
        )

    labels = [("cam0", "camera-slam-left"), ("cam1", "camera-slam-right")]
    cameras = []
    for names in labels[:num_cams]:
        cam = _camera_entry(calib, names)
        if cam is None:
            if not cameras:
                raise KeyError(f"none of the camera labels {names} found in {path}")
            break  # one-camera calibration
        model = str(cam.get("model", "PINHOLE")).upper()
        if model != "PINHOLE":
            raise ValueError(
                f"camera model {model} is not supported; use the LaMAria pinhole "
                "calibration together with the ASL folder (undistorted images)"
            )
        fx, fy, cx, cy = [float(v) for v in cam["params"][:4]]
        T = np.eye(4)
        T[:3, :3] = quat_to_matrix(cam["T_b_s"]["qvec"])
        T[:3, 3] = [float(v) for v in cam["T_b_s"]["tvec"]]
        res = cam["resolution"]
        cameras.append(Camera(fx, fy, cx, cy, int(res["width"]), int(res["height"]), T))

    noise, missing = {}, []
    for key, default in DEFAULT_IMU_NOISE.items():
        value = _find_key(calib, IMU_KEY_ALIASES[key])
        if value is None:
            missing.append(key)
            value = default
        noise[key] = value
    if missing:
        print(f"WARNING: {path} has no {missing}; using generic defaults "
              f"{ {k: DEFAULT_IMU_NOISE[k] for k in missing} }")
    if imu_noise == "tuned":
        noise.update(TUNED_IMU_NOISE)

    s = float(imu_noise_scale)
    return Calibration(
        cameras=cameras,
        acc_noise=s * noise["accelerometer_noise_density"],
        gyr_noise=s * noise["gyroscope_noise_density"],
        acc_walk=s * noise["accelerometer_random_walk"],
        gyr_walk=s * noise["gyroscope_random_walk"],
        imu_rate=noise["update_rate"],
        info={"source": str(path), "imu_noise": imu_noise, "imu_noise_scale": f"{s:g}"},
    )
