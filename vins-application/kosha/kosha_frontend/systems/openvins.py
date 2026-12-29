"""OpenVINS (https://github.com/rpng/open_vins): MSCKF with SLAM features, here
with the two cameras and the IMU.

``write_config`` writes into the run folder the three files OpenVINS reads
with its ``ov_core::YamlParser`` (OpenCV ``FileStorage``):

* ``estimator_config.yaml``: every entry that ``VioManagerOptions``,
  ``StateOptions``, ``InertialInitializerOptions`` and
  ``FeatureInitializerOptions`` request as required;
* ``kalibr_imu_chain.yaml``: IMU noise densities and an identity IMU model;
* ``kalibr_imucam_chain.yaml``: intrinsics, extrinsics and time offset of the
  cameras.

Conventions, checked against the sources of the pinned commit:

* ``T_imu_cam`` (``VioManagerOptions::print_and_load_state``) is read into a
  matrix called ``T_CtoI`` and stored as ``q_ItoC = rot_2_quat(R^T)``,
  ``p_IinC = -R^T t``. It therefore maps a point of the camera frame into the
  IMU frame, ``p_imu = R p_cam + t``: ``calib.cameras[i].T_imu_cam`` unchanged.
  (Kalibr itself writes ``T_cam_imu``, the inverse; OpenVINS accepts either
  key and inverts ``T_cam_imu``. Only ``T_imu_cam`` is written here.)
* ``timeshift_cam_imu`` becomes ``calib_camimu_dt`` and is used as
  ``t_imu = t_cam + calib_camimu_dt`` (comment in UpdaterZeroVelocity, and
  ``timestamp_imu_inC = t_imu - dt`` in the ROS node): the sign of
  ``calib.cam_time_offset_s``.
* ``accelerometer_noise_density`` etc. are continuous-time densities in the
  Kalibr units, which are the units of the calibration.
* The cameras are ``pinhole`` with ``radtan`` distortion and four zero
  coefficients (the LaMAria images are undistorted).
* ``gravity_mag``: the world frame has z up, gravity is (0, 0, -gravity_mag).

Defaults differ from OpenVINS's EuRoC example where the data differ: nothing
that is known is calibrated online; initialization may be static (standing
still) or dynamic (already walking); a zero-velocity update is allowed only
before the first motion. See native/openvins/README.md.

Options (``--set key=value``): every entry of ``DEFAULTS`` can be set under
its name in the YAML file, and the names of ``EXTRA_OPTIONS``.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List

import numpy as np

NAME = "openvins"
TITLE = "OpenVINS"
CAMERAS = 2
USES_IMU = True
ESTIMATE_FRAME = "imu"
ALIGN = "se3"
UPSTREAM = "https://github.com/rpng/open_vins"

CONFIG_NAME = "estimator_config.yaml"
IMU_NAME = "kalibr_imu_chain.yaml"
IMUCAM_NAME = "kalibr_imucam_chain.yaml"

# Entries of estimator_config.yaml in the order they are written. The Python
# type of the default is the type of the entry (bool, int, float, str, or a
# list of three floats).
DEFAULTS = OrderedDict([
    ("verbosity", "INFO"),  # ALL, DEBUG, INFO, WARNING, ERROR, SILENT

    ("use_fej", True),
    ("integration", "rk4"),  # discrete, rk4, analytical
    # Only the image tracker reads use_stereo (--native-frontend). false: each
    # camera is tracked on its own; OpenVINS's stereo matching by KLT between
    # the two images assumes largely overlapping views, which Aria's cameras
    # (about 75 degrees apart) do not have.
    ("use_stereo", False),

    # The calibration is known: nothing of it is estimated by default.
    ("calib_cam_extrinsics", False),
    ("calib_cam_intrinsics", False),
    ("calib_cam_timeoffset", False),
    ("calib_imu_intrinsics", False),
    ("calib_imu_g_sensitivity", False),

    ("max_clones", 11),
    ("max_slam", 50),
    ("max_slam_in_update", 25),
    ("max_msckf_in_update", 40),
    ("dt_slam_delay", 2.0),

    ("feat_rep_msckf", "GLOBAL_3D"),
    ("feat_rep_slam", "ANCHORED_MSCKF_INVERSE_DEPTH"),
    ("feat_rep_aruco", "ANCHORED_MSCKF_INVERSE_DEPTH"),

    # Zero-velocity update. With try_zupt the initializer does not wait for a
    # jerk: it initializes while the device stands still and the update keeps
    # the state there until the walk starts. zupt_chi2_multipler 0: detection
    # by image disparity only.
    ("try_zupt", True),
    ("zupt_chi2_multipler", 0.0),
    ("zupt_max_velocity", 0.1),
    ("zupt_noise_multiplier", 10.0),
    ("zupt_max_disparity", 0.5),
    ("zupt_only_at_beginning", True),

    ("init_window_time", 2.0),
    ("init_imu_thresh", 0.5),
    ("init_max_disparity", 2.0),
    ("init_max_features", 100),

    ("init_dyn_use", True),
    ("init_dyn_mle_opt_calib", False),
    ("init_dyn_mle_max_iter", 50),
    ("init_dyn_mle_max_time", 0.5),
    ("init_dyn_mle_max_threads", 6),
    ("init_dyn_num_pose", 6),
    ("init_dyn_min_deg", 5.0),
    ("init_dyn_inflation_ori", 10.0),
    ("init_dyn_inflation_vel", 100.0),
    ("init_dyn_inflation_bg", 10.0),
    ("init_dyn_inflation_ba", 100.0),
    ("init_dyn_min_rec_cond", 1e-12),
    ("init_dyn_bias_g", [0.0, 0.0, 0.0]),
    ("init_dyn_bias_a", [0.0, 0.0, 0.0]),

    ("record_timing_information", False),

    # OpenVINS's own tracker (--native-frontend only)
    ("use_klt", True),
    ("num_pts", 200),
    ("fast_threshold", 20),
    ("grid_x", 5),
    ("grid_y", 5),
    ("min_px_dist", 10),
    ("knn_ratio", 0.70),
    ("downsample_cameras", False),
    ("num_opencv_threads", 4),
    ("histogram_method", "HISTOGRAM"),  # NONE, HISTOGRAM, CLAHE

    ("use_aruco", False),
    ("num_aruco", 1024),
    ("downsize_aruco", True),

    ("up_msckf_sigma_px", 1.0),
    ("up_msckf_chi2_multipler", 1.0),
    ("up_slam_sigma_px", 1.0),
    ("up_slam_chi2_multipler", 1.0),
    ("up_aruco_sigma_px", 1.0),
    ("up_aruco_chi2_multipler", 1.0),

    ("use_mask", False),
])

# Options that are not entries of the YAML file.
EXTRA_OPTIONS = OrderedDict([
    ("sigma_px", "sets up_msckf_sigma_px and up_slam_sigma_px [px]"),
    ("imu_noise_scale", "factor on the four IMU noise densities of the calibration (default 1)"),
    ("timeshift_cam_imu", "camera-IMU time offset [s], t_imu = t_cam + offset (default: calibration)"),
    ("max_frames", "stop after this number of images (default: all)"),
    ("init_max_tracks", "camera-0 tracks fed per image until initialization, 0 = all "
                        "(default: init_max_features)"),
])

# Entries written from the calibration or fixed by the adapter; they cannot
# be set with --set.
FIXED = ("max_cameras", "gravity_mag", "track_frequency", "record_timing_filepath",
         "relative_config_imu", "relative_config_imucam")

_VERBOSITY = ("ALL", "DEBUG", "INFO", "WARNING", "ERROR", "SILENT")
_CHOICES = {
    "verbosity": _VERBOSITY,
    "integration": ("discrete", "rk4", "analytical"),
    "histogram_method": ("NONE", "HISTOGRAM", "CLAHE"),
}


def _real(value: float) -> str:
    """A finite number in a form OpenCV's YAML reader takes as a real."""
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("openvins: nonfinite value in the configuration")
    text = repr(value)
    return text if ("." in text or "e" in text or "E" in text) else text + ".0"


def _parse(key: str, text: str, default):
    """The option text converted to the type of the default."""
    text = str(text).strip()
    if isinstance(default, bool):
        if text.lower() in ("1", "true", "yes", "on"):
            return True
        if text.lower() in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"openvins: option {key}={text!r} is not a boolean")
    if isinstance(default, int):
        try:
            return int(text)
        except ValueError:
            raise ValueError(f"openvins: option {key}={text!r} is not an integer") from None
    if isinstance(default, float):
        try:
            value = float(text)
        except ValueError:
            raise ValueError(f"openvins: option {key}={text!r} is not a number") from None
        if not math.isfinite(value):
            raise ValueError(f"openvins: option {key}={text!r} is not finite")
        return value
    if isinstance(default, list):
        parts = [p for p in text.replace("[", " ").replace("]", " ").replace(",", " ").split() if p]
        if len(parts) != len(default):
            raise ValueError(f"openvins: option {key}={text!r} needs {len(default)} numbers")
        return [_parse(key, p, 0.0) for p in parts]
    if key in _CHOICES and text not in _CHOICES[key]:
        raise ValueError(f"openvins: option {key}={text!r} is not one of {_CHOICES[key]}")
    if not text or any(c in text for c in "\"'\n#"):
        raise ValueError(f"openvins: option {key}={text!r} is not a plain word")
    return text


def _format(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return _real(value)
    if isinstance(value, list):
        return "[ " + ", ".join(_real(v) for v in value) + " ]"
    return f'"{value}"'


def resolve_options(options: Dict[str, str]) -> "OrderedDict":
    """YAML entries with the options applied; unknown names are an error (a
    misspelled option would otherwise silently change nothing)."""
    known = list(DEFAULTS) + list(EXTRA_OPTIONS)
    unknown = sorted(set(options) - set(known))
    if unknown:
        hint = [k for k in unknown if k in FIXED]
        extra = f" ({hint} are written from the calibration)" if hint else ""
        raise ValueError(f"openvins: unknown option(s) {unknown}{extra}; known: {', '.join(known)}")
    values = OrderedDict(DEFAULTS)
    if "sigma_px" in options:
        sigma = _parse("sigma_px", options["sigma_px"], 1.0)
        values["up_msckf_sigma_px"] = sigma
        values["up_slam_sigma_px"] = sigma
    for key, text in options.items():
        if key in DEFAULTS:
            values[key] = _parse(key, text, DEFAULTS[key])

    # What OpenVINS would stop on (std::exit in the option structs), reported here.
    if values["use_aruco"]:
        raise ValueError("openvins: use_aruco is not supported (the build has no ArUco tracker)")
    if values["use_mask"]:
        raise ValueError("openvins: use_mask is not supported (no mask files are written)")
    if values["init_max_features"] < 15:
        raise ValueError("openvins: init_max_features must be at least 15")
    if values["init_dyn_num_pose"] < 4:
        raise ValueError("openvins: init_dyn_num_pose must be at least 4")
    if not values["init_dyn_use"] and (values["init_imu_thresh"] <= 0.0 or values["init_max_disparity"] <= 0.0):
        raise ValueError("openvins: without init_dyn_use, init_imu_thresh and init_max_disparity must be positive")
    if values["init_window_time"] <= 0.0:
        raise ValueError("openvins: init_window_time must be positive")
    for key in ("up_msckf_sigma_px", "up_slam_sigma_px"):
        if values[key] <= 0.0:
            raise ValueError(f"openvins: {key} must be positive")
    if values["max_clones"] < 3 or values["max_slam"] < 0:
        raise ValueError("openvins: max_clones must be at least 3 and max_slam not negative")
    return values


def _matrix_rows(matrix: np.ndarray, indent: str) -> str:
    return "".join(f"{indent}- [{', '.join(_real(v) for v in row)}]\n" for row in np.asarray(matrix))


def imu_chain_text(calib, noise_scale: float = 1.0) -> str:
    """kalibr_imu_chain.yaml: noise densities and an ideal IMU
    model: identity scale / misalignment, no gravity sensitivity."""
    s = float(noise_scale)
    identity = _matrix_rows(np.eye(3), "    ")
    zero = _matrix_rows(np.zeros((3, 3)), "    ")
    return (
        "%YAML:1.0\n"
        "\n"
        "imu0:\n"
        "  T_i_b:\n" + _matrix_rows(np.eye(4), "    ") +
        f"  accelerometer_noise_density: {_real(s * calib.acc_noise)}  # [m/s^2/sqrt(Hz)]\n"
        f"  accelerometer_random_walk: {_real(s * calib.acc_walk)}  # [m/s^3/sqrt(Hz)]\n"
        f"  gyroscope_noise_density: {_real(s * calib.gyr_noise)}  # [rad/s/sqrt(Hz)]\n"
        f"  gyroscope_random_walk: {_real(s * calib.gyr_walk)}  # [rad/s^2/sqrt(Hz)]\n"
        "  rostopic: /imu0\n"
        "  time_offset: 0.0\n"
        f"  update_rate: {_real(calib.imu_rate)}\n"
        '  model: "kalibr"\n'
        "  Tw:\n" + identity +
        "  R_IMUtoGYRO:\n" + identity +
        "  Ta:\n" + identity +
        "  R_IMUtoACC:\n" + identity +
        "  Tg:\n" + zero
    )


def imucam_chain_text(calib, num_cams: int, time_offset_s: float) -> str:
    """kalibr_imucam_chain.yaml. T_imu_cam: camera frame -> IMU frame."""
    text = "%YAML:1.0\n"
    for i in range(num_cams):
        cam = calib.cameras[i]
        T = np.asarray(cam.T_imu_cam, dtype=np.float64)
        if T.shape != (4, 4):
            raise ValueError(f"openvins: cam{i} T_imu_cam is not a 4x4 matrix")
        overlaps = ", ".join(str(j) for j in range(num_cams) if j != i)
        text += (
            "\n"
            f"cam{i}:\n"
            "  T_imu_cam:  # camera frame -> IMU frame: R_CtoI, p_CinI\n" + _matrix_rows(T, "    ") +
            f"  cam_overlaps: [{overlaps}]\n"
            "  camera_model: pinhole\n"
            "  distortion_coeffs: [0.0, 0.0, 0.0, 0.0]\n"
            "  distortion_model: radtan\n"
            f"  intrinsics: [{_real(cam.fx)}, {_real(cam.fy)}, {_real(cam.cx)}, {_real(cam.cy)}]  # fu, fv, cu, cv\n"
            f"  resolution: [{int(cam.width)}, {int(cam.height)}]\n"
            f"  rostopic: /cam{i}/image_raw\n"
            f"  timeshift_cam_imu: {_real(time_offset_s)}  # t_imu = t_cam + timeshift_cam_imu\n"
        )
    return text


def estimator_config_text(values, calib, num_cams: int, run_dir: Path) -> str:
    lines = ["%YAML:1.0", "", "# written by kosha_frontend/systems/openvins.py", ""]
    for key, value in values.items():
        lines.append(f"{key}: {_format(value)}")
    rate = calib.image_rate if calib.image_rate and calib.image_rate > 0 else 20.0
    lines += [
        "",
        "# from the calibration, or fixed by the adapter",
        f"max_cameras: {num_cams}",
        f"gravity_mag: {_real(calib.gravity)}",
        # Only OpenVINS's ROS node uses it (to drop images); kosha_openvins feeds every image.
        f"track_frequency: {_real(rate + 1.0)}",
        f'record_timing_filepath: "{Path(run_dir) / "openvins_timing.txt"}"',
        f'relative_config_imu: "{IMU_NAME}"',
        f'relative_config_imucam: "{IMUCAM_NAME}"',
    ]
    return "\n".join(lines) + "\n"


def write_config(calib, input_dir, run_dir, options) -> List[str]:
    """Write the three configuration files into run_dir; return the extra
    command-line arguments of kosha_openvins."""
    options = {str(k): str(v) for k, v in dict(options or {}).items()}
    values = resolve_options(options)

    num_cams = min(int(calib.num_cams), CAMERAS)
    if num_cams < 1:
        raise ValueError("openvins: the calibration has no camera")

    noise_scale = _parse("imu_noise_scale", options.get("imu_noise_scale", "1"), 1.0)
    if noise_scale <= 0.0:
        raise ValueError("openvins: imu_noise_scale must be positive")
    for name in ("acc_noise", "gyr_noise", "acc_walk", "gyr_walk"):
        if not getattr(calib, name) > 0.0:
            raise ValueError(f"openvins: the calibration has no positive {name}")
    time_offset = _parse("timeshift_cam_imu",
                         options.get("timeshift_cam_imu", repr(float(calib.cam_time_offset_s))), 0.0)

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if any(c in str(run_dir) for c in "\"\n"):
        raise ValueError("openvins: the run folder name cannot be written to a YAML string")
    config_path = run_dir / CONFIG_NAME
    config_path.write_text(estimator_config_text(values, calib, num_cams, run_dir))
    (run_dir / IMU_NAME).write_text(imu_chain_text(calib, noise_scale))
    (run_dir / IMUCAM_NAME).write_text(imucam_chain_text(calib, num_cams, time_offset))

    args = ["--config", str(config_path)]
    if "max_frames" in options:
        max_frames = _parse("max_frames", options["max_frames"], 0)
        if max_frames < 0:
            raise ValueError("openvins: max_frames must not be negative")
        args += ["--max-frames", str(max_frames)]
    if "init_max_tracks" in options:
        init_max_tracks = _parse("init_max_tracks", options["init_max_tracks"], 0)
        if init_max_tracks < 0:
            raise ValueError("openvins: init_max_tracks must not be negative")
        args += ["--init-max-tracks", str(init_max_tracks)]
    return args
