"""OpenVINS configuration of a run: estimator_config.yaml, kalibr_imu_chain.yaml
and kalibr_imucam_chain.yaml in one folder, the layout of open_vins/config/*.

The estimator settings are the ones OpenVINS ships for a hand-held stereo rig
with a consumer IMU at 20 Hz images (config/tum_vi/estimator_config.yaml),
with the entries of `LAMARIA_SETTINGS` changed and the reason for each. The
two calibration files are written from the sequence's calibration.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict

import numpy as np

OPENVINS = Path(__file__).resolve().parent.parent.parent
TEMPLATE = OPENVINS / "config" / "tum_vi" / "estimator_config.yaml"

# key -> (value, reason). Everything else stays as OpenVINS ships it.
LAMARIA_SETTINGS = {
    "use_stereo": ("false", "the two Aria cameras point 75 deg apart and their images differ in size (758 x 572, "
                            "757 x 569): no stereo KLT between them; both are tracked on their own (binocular)"),
    "use_mask": ("false", "the masks of the TUM-VI fisheye images do not apply"),
    "gravity_mag": ("9.81", "the template has the value of the TUM-VI site"),
}


# Kosha recordings: a rectified stereo pair at 30 Hz
KOSHA_SETTINGS = {
    "use_stereo": ("true", "the two videos are a rectified stereo pair: stereo tracks, as the template"),
    "use_mask": ("false", "the masks of the TUM-VI fisheye images do not apply"),
    "gravity_mag": ("9.81", "the template has the value of the TUM-VI site"),
    "track_frequency": ("31.0", "every image of the 30 Hz video is used (the template has 21 for 20 Hz images)"),
}


def _number(value: float) -> str:
    text = repr(float(value))
    mantissa, sep, exponent = text.partition("e")
    if "." not in mantissa:
        mantissa += ".0"
    return mantissa + sep + exponent


def set_keys(text: str, values: Dict[str, str]) -> str:
    """Replace the value of top-level `key: value` lines, keeping the comments."""
    for key, value in values.items():
        pattern = re.compile(rf"^({re.escape(key)}:[ \t]*)([^#\n]*?)([ \t]*(#.*)?)$", re.M)
        if len(pattern.findall(text)) != 1:
            raise KeyError(f"estimator config: expected exactly one line for the key {key!r}")
        text = pattern.sub(lambda m: m.group(1) + value + m.group(3), text)
    return text


def _matrix(T: np.ndarray, indent: str = "    ") -> str:
    return "".join(indent + "- [" + ", ".join(_number(v) for v in row) + "]\n" for row in T)


def write_openvins_config(folder: Path, rig, noise: Dict[str, float], num_cameras: int, imu_rate: float,
                          timing_path: Path, overrides: Dict[str, str], init: str = "openvins",
                          template: Path = TEMPLATE, settings: Dict[str, tuple] = None,
                          timeshift_cam_imu: float = 0.0) -> Path:
    """Write the three files into `folder`; returns the path of estimator_config.yaml.

    rig: calibration.PinholeRig (undistorted pinhole cameras, T_imu_cam).
    overrides: estimator keys set after `settings` (the user's --ov-set).
    settings: LAMARIA_SETTINGS (default) or KOSHA_SETTINGS.
    timeshift_cam_imu: start value of the camera-IMU time offset [s], t_imu = t_cam + offset.
    """
    folder.mkdir(parents=True, exist_ok=True)
    settings = LAMARIA_SETTINGS if settings is None else settings
    values = {key: value for key, (value, _) in settings.items()}
    values["max_cameras"] = str(int(num_cameras))
    values["record_timing_information"] = "true"
    values["record_timing_filepath"] = f'"{timing_path}"'
    if init == "openvins":
        # OpenVINS's own initializer, with its dynamic method (the static one needs a jerk after a rest)
        values["init_dyn_use"] = "true"
        values["init_window_time"] = "2.0"
    values.update(overrides)
    if init == "standstill" and "init_max_features" not in overrides:
        # the tracker is created with init_max_features and only OpenVINS's own initializer raises that to
        # num_pts afterwards: with the standstill start it must have num_pts from the beginning
        num_pts = values.get("num_pts") or re.search(r"^num_pts:[ \t]*(\d+)", template.read_text(), re.M).group(1)
        values["init_max_features"] = str(num_pts)
    text = set_keys(template.read_text(), values)
    text += (f"\n# Written by kosha/run_openvins.py from {template}.\n# Changed for this data:\n"
             + "".join(f"#   {key}: {value}  ({reason})\n" for key, (value, reason) in settings.items())
             + f"#   max_cameras, record_timing_*: this run; overrides: {overrides or 'none'}\n")
    (folder / "estimator_config.yaml").write_text(text)

    identity3 = _matrix(np.eye(3))
    (folder / "kalibr_imu_chain.yaml").write_text(
        "%YAML:1.0\n\nimu0:\n  T_i_b:\n" + _matrix(np.eye(4))
        + f"  accelerometer_noise_density: {_number(noise['accel_noise'])}\n"
        + f"  accelerometer_random_walk: {_number(noise['accel_walk'])}\n"
        + f"  gyroscope_noise_density: {_number(noise['gyro_noise'])}\n"
        + f"  gyroscope_random_walk: {_number(noise['gyro_walk'])}\n"
        + "  rostopic: /imu0\n  time_offset: 0.0\n"
        + f"  update_rate: {_number(imu_rate)}\n"
        + '  model: "kalibr"\n'
        + "  Tw:\n" + identity3 + "  R_IMUtoGYRO:\n" + identity3 + "  Ta:\n" + identity3
        + "  R_IMUtoACC:\n" + identity3 + "  Tg:\n" + _matrix(np.zeros((3, 3))))

    out = ["%YAML:1.0\n\n"]
    for cam in range(num_cameras):
        if hasattr(rig, "cameras"):  # cameras.CameraRig: a distorted camera (Monado: kb4 = equidistant)
            c = rig.cameras[cam]
            (fx, fy, cx, cy), dist, w, h = c.params[:4], c.params[4:8], c.width, c.height
            model = "equidistant" if c.model == "FISHEYE_EQUIDISTANT" else "radtan"
        else:  # calibration.PinholeRig: undistorted images
            (fx, fy, cx, cy), dist, (w, h), model = rig.K[cam], (0.0, 0.0, 0.0, 0.0), rig.size[cam], "radtan"
        overlaps = ", ".join(str(c) for c in range(num_cameras) if c != cam)
        out.append(
            f"cam{cam}:\n  T_imu_cam:\n" + _matrix(rig.T_imu_cam[cam])
            + f"  cam_overlaps: [{overlaps}]\n"
            + "  camera_model: pinhole\n"
            + "  distortion_coeffs: [" + ", ".join(_number(v) for v in dist) + "]\n"
            + f"  distortion_model: {model}\n"
            + f"  intrinsics: [{_number(fx)}, {_number(fy)}, {_number(cx)}, {_number(cy)}]\n"
            + f"  resolution: [{int(w)}, {int(h)}]\n"
            + f"  rostopic: /cam{cam}/image_raw\n"
            + f"  timeshift_cam_imu: {_number(timeshift_cam_imu)}\n")
    (folder / "kalibr_imucam_chain.yaml").write_text("".join(out))
    return folder / "estimator_config.yaml"


def copy_openvins_config(folder: Path, name: str, num_cameras: int, timing_path: Path, overrides: Dict[str, str],
                         init: str = "openvins") -> Path:
    """The configuration OpenVINS ships for a dataset (config/<name>: estimator and Kalibr files), unchanged
    except for the timing file of the run, the number of cameras and the user's overrides."""
    source = OPENVINS / "config" / name
    folder.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if path.is_file() and path.name != "estimator_config.yaml":
            (folder / path.name).write_bytes(path.read_bytes())
    template = (source / "estimator_config.yaml").read_text()
    values = {"max_cameras": str(int(num_cameras)), "record_timing_information": "true",
              "record_timing_filepath": f'"{timing_path}"'}
    values.update(overrides)
    if init == "standstill" and "init_max_features" not in overrides:
        values["init_max_features"] = values.get("num_pts") or re.search(r"^num_pts:[ \t]*(\d+)", template, re.M).group(1)
    text = set_keys(template, values)
    text += f"\n# Written by kosha/run_openvins.py from {source}: max_cameras, record_timing_*; overrides: {overrides or 'none'}\n"
    (folder / "estimator_config.yaml").write_text(text)
    return folder / "estimator_config.yaml"


def read_timing(path: Path) -> Dict[str, float]:
    """Mean time per image [ms] of every stage in OpenVINS's timing file
    (record_timing_information): tracking, propagation, msckf update,
    slam update, slam delayed, re-tri & marg. The file is in seconds."""
    if not path.is_file():
        return {}
    lines = path.read_text().splitlines()
    header = next((l for l in lines if l.startswith("#")), None)
    rows = [l.split(",") for l in lines if l and not l.startswith("#")]
    if header is None or not rows:
        return {}
    names = [n.strip() for n in header.lstrip("# ").split(",")]
    out = {}
    for i, name in enumerate(names):
        if i == 0 or name == "total":
            continue
        values = [float(r[i]) for r in rows if len(r) == len(names)]
        if values:
            out[name.replace(" & ", "_").replace(" ", "_")] = 1000.0 * float(np.mean(values))
    return out
