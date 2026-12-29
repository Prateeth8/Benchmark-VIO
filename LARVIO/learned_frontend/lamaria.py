"""LaMAria calibration -> LARVIO configuration.

The ASL folders of LaMAria contain images undistorted to the PINHOLE model and
ship with a "pinhole calibration" JSON (kosha_vio/lamaria.py of
Basalt-VIO-Kosha reads the same file):

    {"cam0": {"model": "PINHOLE", "params": [fx, fy, cx, cy],
              "resolution": {"width": W, "height": H},
              "T_b_s": {"qvec": [qx, qy, qz, qw], "tvec": [x, y, z]}},
     "cam1": {...},
     "imu0": {"acc_noise_density": ..., "gyro_noise_density": ...,
              "acc_bias_random_walk_sigma": ...,
              "gyro_bias_random_walk_sigma": ..., "imu_rate": 1000}}

The body frame is the right IMU, so ``T_b_s`` of cam0 is ``T_imu_cam0`` (a
point in the camera frame -> the IMU frame). LARVIO's ``T_cam_imu`` is the
inverse (IMU frame -> camera frame, as in config/euroc.yaml, which holds the
inverse of EuRoC's ``T_BS``).

LARVIO uses cam0 only.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

# LaMAria key -> LARVIO key. The values are continuous-time densities, which
# is what LARVIO expects (it multiplies the variances by the IMU interval).
IMU_NOISE_KEYS = {
    "noise_gyro": "gyro_noise_density",
    "noise_acc": "acc_noise_density",
    "noise_gyro_bias": "gyro_bias_random_walk_sigma",
    "noise_acc_bias": "acc_bias_random_walk_sigma",
}


@dataclass
class LamariaCalibration:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    T_imu_cam: np.ndarray  # 4x4, camera frame -> IMU frame
    imu_rate: float
    imu_noise: Dict[str, float]  # LARVIO keys, values of the calibration file

    @property
    def T_cam_imu(self) -> np.ndarray:
        """IMU frame -> camera frame (LARVIO's ``T_cam_imu``)."""
        R, t = self.T_imu_cam[:3, :3], self.T_imu_cam[:3, 3]
        T = np.eye(4)
        T[:3, :3] = R.T
        T[:3, 3] = -R.T @ t
        return T


def quat_to_matrix(qvec) -> np.ndarray:
    """Quaternion in the order x, y, z, w (the identity is written
    [0, 0, 0, 1] in the LaMAria files) -> rotation matrix."""
    qx, qy, qz, qw = [float(v) for v in qvec]
    n = (qx * qx + qy * qy + qz * qz + qw * qw) ** 0.5
    if n < 1e-12:
        raise ValueError("zero quaternion in the calibration")
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ]
    )


def _transform(entry) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = quat_to_matrix(entry["qvec"])
    T[:3, 3] = [float(v) for v in entry["tvec"]]
    return T


def load_calibration(path: str) -> LamariaCalibration:
    with open(path) as f:
        calib = json.load(f)

    imu = calib.get("imu0", {})
    if imu.get("T_b_s"):
        T_b_imu = _transform(imu["T_b_s"])
        if np.abs(T_b_imu - np.eye(4)).max() > 1e-9:
            raise ValueError(
                f"{path}: imu0.T_b_s is not the identity, so the camera "
                "extrinsics are not T_imu_cam; this layout is not supported"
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

    noise = {}
    for larvio_key, lamaria_key in IMU_NOISE_KEYS.items():
        if lamaria_key in imu:
            noise[larvio_key] = float(imu[lamaria_key])

    return LamariaCalibration(
        fx=fx, fy=fy, cx=cx, cy=cy,
        width=int(res["width"]), height=int(res["height"]),
        T_imu_cam=_transform(cam["T_b_s"]),
        imu_rate=float(imu.get("imu_rate", 1000.0)),
        imu_noise=noise,
    )


def _num(value: float) -> str:
    """A number OpenCV's YAML reader takes as a real."""
    text = repr(float(value))
    return text if any(c in text for c in ".e") else text + ".0"


def set_scalar(text: str, key: str, value: str) -> str:
    """Replace the value of a top-level ``key: value`` line (the comment after
    the value is kept). Raises KeyError if the key is not there."""
    pattern = re.compile(rf"^({re.escape(key)}:[ \t]*)([^#\n]*?)([ \t]*(#.*)?)$", re.M)
    if len(pattern.findall(text)) != 1:
        raise KeyError(key)
    return pattern.sub(lambda m: m.group(1) + value + m.group(3), text)


def write_larvio_config(
    base_yaml: str,
    calib: LamariaCalibration,
    out_yaml: str,
    output_dir: str,
    img_rate: float,
    imu_noise: str = "larvio",
    overrides: Optional[Iterable[str]] = None,
) -> List[str]:
    """Write the configuration LARVIO reads for one run.

    base_yaml: filter parameters (config/lamaria_base.yaml).
    imu_noise: "larvio" keeps the noise model of the base file (LARVIO's own
        tuning); "datasheet" uses the densities of the calibration file.
    overrides: ``KEY=VALUE`` strings applied last.
    Returns a description of every value that differs from the base file.
    """
    if imu_noise not in ("larvio", "datasheet"):
        raise ValueError(f"unknown imu_noise {imu_noise!r}")
    body = Path(base_yaml).read_text()
    lines = body.splitlines()
    if not lines or not lines[0].startswith("%YAML"):
        raise ValueError(f"{base_yaml}: the first line must be %YAML:1.0")
    body = "\n".join(lines[1:]).strip("\n") + "\n"

    out = str(output_dir)
    if not out.endswith("/"):
        out += "/"  # LARVIO appends its file names to this string
    T = calib.T_cam_imu
    rows = [", ".join(_num(v) for v in T[r]) for r in range(4)]
    block = f"""%YAML:1.0

# Written by run_larvio.py: the sequence's calibration followed by the filter
# parameters of {Path(base_yaml).name}.

# output directory
output_dir: "{out}"

# camera intrinsics (LaMAria ASL images are undistorted pinhole images)
camera_model: "pinhole"
distortion_model: "radtan"
resolution_width: {calib.width}
resolution_height: {calib.height}
intrinsics:
   fx: {_num(calib.fx)}
   fy: {_num(calib.fy)}
   cx: {_num(calib.cx)}
   cy: {_num(calib.cy)}
distortion_coeffs:
   k1: 0.0
   k2: 0.0
   p1: 0.0
   p2: 0.0

# imu-camera extrinsic (IMU frame -> camera frame) and time offset
T_cam_imu: !!opencv-matrix
   rows: 4
   cols: 4
   dt: d
   data:
    [{rows[0]},
     {rows[1]},
     {rows[2]},
     {rows[3]}]
td: 0.0

# measurement rate
imu_rate: {_num(calib.imu_rate)}
img_rate: {_num(img_rate)}

"""
    text = block + body

    changes: List[str] = []
    if imu_noise == "datasheet":
        missing = [k for k in IMU_NOISE_KEYS if k not in calib.imu_noise]
        if missing:
            raise ValueError(f"the calibration file has no IMU noise for {missing}")
        for key in IMU_NOISE_KEYS:
            text = set_scalar(text, key, _num(calib.imu_noise[key]))
            changes.append(f"{key} = {_num(calib.imu_noise[key])} (calibration file)")

    for item in overrides or []:
        key, sep, raw = item.partition("=")
        key, raw = key.strip(), raw.strip()
        if not sep or not key or not raw or not re.fullmatch(r"[-+.\w]+", raw):
            raise SystemExit(f"--set {item!r}: expected KEY=VALUE with a number as value")
        try:
            text = set_scalar(text, key, raw)
        except KeyError:
            raise SystemExit(f"--set: no parameter {key!r} in {base_yaml}")
        changes.append(f"{key} = {raw} (--set)")

    Path(out_yaml).parent.mkdir(parents=True, exist_ok=True)
    Path(out_yaml).write_text(text)
    return changes
