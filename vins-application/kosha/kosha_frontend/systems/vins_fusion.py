"""VINS-Fusion (https://github.com/HKUST-Aerial-Robotics/VINS-Fusion): sliding
window optimization, here with two cameras and the IMU.

``write_config`` writes into the run folder

* ``vins_fusion.yaml``: every entry that ``readParameters``
  (vins_estimator/src/estimator/parameters.cpp) reads, plus the optional
  entry ``focal_length`` that the kosha patch adds;
* ``vins_fusion_cam0.yaml`` / ``vins_fusion_cam1.yaml``: the camodocal camera
  files named by ``cam0_calib`` / ``cam1_calib`` (PINHOLE, zero distortion:
  the LaMAria images are undistorted).

Conventions, checked against the estimator sources:

* ``body_T_cam0`` is read into ``RIC[0]``, ``TIC[0]`` and used as
  ``p_imu = RIC p_cam + TIC`` (``pts_imu_i = qic * pts_camera_i + tic`` in the
  projection factors), so it is ``calib.cameras[0].T_imu_cam`` unchanged.
* ``td``: ``curTime = image time + td`` is compared with the IMU time stamps
  (Estimator::processMeasurements), so ``td`` is ``calib.cam_time_offset_s``
  (t_imu = t_cam + offset) with the same sign.
* ``acc_n``, ``gyr_n``, ``acc_w``, ``gyr_w``: IntegrationBase puts their
  squares on the diagonal of the noise of ONE IMU sample and maps it with
  Jacobians that contain the sample interval dt. The covariance of the
  preintegrated velocity therefore grows by about ``acc_n^2 * dt`` per second,
  against ``density^2`` per second for a continuous-time density. The entries
  are thus discrete-time standard deviations: ``density * sqrt(imu_rate)``
  (the same holds for the two bias walks). ``write_config`` converts the
  densities of the calibration that way and offers multipliers; with
  ``imu_noise_convert=0`` the densities are written as they are.
* ``g_norm`` is the z component of the gravity vector ``G`` that the IMU
  factor subtracts; the world frame has z up.
* The estimator works in normalized image coordinates and turns pixel
  quantities into them with one constant, FOCAL_LENGTH = 460 (weight of a
  reprojection residual 460 / 1.5, back-end outlier threshold 3 / 460,
  ``keyframe_parallax`` / 460), whatever the focal length of the camera is.
  ``focal_length=camera`` uses the focal length of camera 0 instead, so that
  these three quantities are in pixels of the actual images.

Options (``--set key=value``): see ``OPTIONS`` and native/vins_fusion/README.md.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List

import numpy as np

NAME = "vins_fusion"
TITLE = "VINS-Fusion"
CAMERAS = 2
USES_IMU = True
ESTIMATE_FRAME = "imu"
ALIGN = "se3"
UPSTREAM = "https://github.com/HKUST-Aerial-Robotics/VINS-Fusion"

CONFIG_NAME = "vins_fusion.yaml"
CAMERA_NAMES = ("vins_fusion_cam0.yaml", "vins_fusion_cam1.yaml")

UPSTREAM_FOCAL_LENGTH = 460.0

# name -> (default, meaning). Values arrive as strings; "" means "from the
# calibration".
OPTIONS = OrderedDict([
    # --- sensors
    ("cameras", ("2", "2: both cameras (stereo + IMU); 1: camera 0 + IMU")),
    # --- IMU noise
    ("imu_noise_convert", ("1", "1: write density * sqrt(imu_rate), the per-sample values the code "
                                "expects; 0: write the densities of the calibration unchanged")),
    ("imu_noise_scale", ("1", "multiplier on all four noise entries")),
    ("acc_n_scale", ("1", "multiplier on acc_n")),
    ("gyr_n_scale", ("1", "multiplier on gyr_n")),
    ("acc_w_scale", ("1", "multiplier on acc_w")),
    ("gyr_w_scale", ("1", "multiplier on gyr_w")),
    ("acc_n", ("", "acc_n itself (no conversion, no multiplier)")),
    ("gyr_n", ("", "gyr_n itself")),
    ("acc_w", ("", "acc_w itself")),
    ("gyr_w", ("", "gyr_w itself")),
    ("g_norm", ("", "gravity magnitude [m/s^2]; default: the calibration's")),
    # --- time offset and extrinsics
    ("td", ("", "t_imu - t_image [s]; default: the calibration's")),
    ("estimate_td", ("0", "1: estimate td online")),
    ("estimate_extrinsic", ("0", "1: refine body_T_cam around the calibration")),
    # --- optimization
    ("max_solver_time", ("0.5", "time limit of one Ceres solve [s] (0.04 in the real-time "
                                "configurations of upstream)")),
    ("max_num_iterations", ("12", "iteration limit of one Ceres solve (8 upstream)")),
    ("keyframe_parallax", ("10.0", "keyframe threshold [pixel at focal_length]")),
    ("focal_length", ("460", "the estimator's FOCAL_LENGTH constant [pixel]; 'camera': fx of camera 0")),
    # --- runner, track mode
    ("max_tracks", ("0", "admit at most this many camera-0 tracks per image (0: all)")),
    ("reject_feedback", ("1", "1: a track the back end rejected as outlier is not fed again")),
    ("imu_lead_s", ("0.5", "IMU data before the first image that is used to find gravity [s]")),
    ("max_frames", ("0", "stop after this many images (0: all)")),
    # --- original front end (--native-frontend only)
    ("max_cnt", ("150", "FeatureTracker: number of features")),
    ("min_dist", ("30", "FeatureTracker: minimum distance between features [pixel]")),
    ("F_threshold", ("1.0", "FeatureTracker: RANSAC threshold [pixel] (unused by upstream's code)")),
    ("flow_back", ("1", "FeatureTracker: forward-backward optical flow check")),
])

RUNNER_OPTIONS = ("max_tracks", "reject_feedback", "imu_lead_s", "max_frames")


def _number(options: Dict[str, str], key: str) -> float:
    try:
        value = float(options[key])
    except ValueError:
        raise ValueError(f"vins_fusion: option {key}={options[key]!r} is not a number") from None
    if not math.isfinite(value):
        raise ValueError(f"vins_fusion: option {key}={options[key]!r} is not finite")
    return value


def _integer(options: Dict[str, str], key: str) -> int:
    value = _number(options, key)
    if value != int(value):
        raise ValueError(f"vins_fusion: option {key}={options[key]!r} is not an integer")
    return int(value)


def _real(value: float) -> str:
    """A number that OpenCV's YAML reader takes as a real (it needs a '.' or
    an exponent) and that keeps every digit."""
    text = repr(float(value))
    if text in ("inf", "-inf", "nan"):
        raise ValueError("vins_fusion: nonfinite value in the configuration")
    return text if ("." in text or "e" in text) else text + ".0"


def _matrix(name: str, T: np.ndarray) -> str:
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"{name}: expected a 4x4 matrix")
    rows = [", ".join(_real(v) for v in row) for row in T]
    return (f"{name}: !!opencv-matrix\n   rows: 4\n   cols: 4\n   dt: d\n"
            f"   data: [{rows[0]},\n          {rows[1]},\n          {rows[2]},\n          {rows[3]}]\n")


def resolve_options(options: Dict[str, str]) -> Dict[str, str]:
    """Defaults filled in; unknown names are an error (a misspelled option
    would otherwise silently change nothing)."""
    unknown = sorted(set(options) - set(OPTIONS))
    if unknown:
        raise ValueError(f"vins_fusion: unknown option(s) {unknown}; known: {', '.join(OPTIONS)}")
    resolved = {key: default for key, (default, _) in OPTIONS.items()}
    resolved.update({key: str(value).strip() for key, value in options.items()})
    return resolved


def imu_noise(calib, options: Dict[str, str]) -> Dict[str, float]:
    """acc_n, gyr_n, acc_w, gyr_w as written to the configuration."""
    opt = resolve_options(options)
    convert = _integer(opt, "imu_noise_convert")
    if convert not in (0, 1):
        raise ValueError("vins_fusion: imu_noise_convert must be 0 or 1")
    if convert and not calib.imu_rate > 0:
        raise ValueError("vins_fusion: the calibration has no IMU rate; set imu_noise_convert=0 or acc_n, ...")
    factor = math.sqrt(calib.imu_rate) if convert else 1.0
    common = _number(opt, "imu_noise_scale")
    densities = {"acc_n": calib.acc_noise, "gyr_n": calib.gyr_noise,
                 "acc_w": calib.acc_walk, "gyr_w": calib.gyr_walk}
    out = {}
    for key, density in densities.items():
        if opt[key] != "":
            out[key] = _number(opt, key)
        else:
            out[key] = density * factor * common * _number(opt, key + "_scale")
        if not out[key] > 0:
            raise ValueError(f"vins_fusion: {key} must be positive, got {out[key]}")
    return out


def camera_yaml(cam, name: str) -> str:
    """A camodocal PINHOLE camera file (PinholeCamera::Parameters::readFromYamlFile)."""
    return (
        "%YAML:1.0\n---\n"
        "model_type: PINHOLE\n"
        f"camera_name: {name}\n"
        f"image_width: {int(cam.width)}\n"
        f"image_height: {int(cam.height)}\n"
        "distortion_parameters:\n"
        "   k1: 0.0\n   k2: 0.0\n   p1: 0.0\n   p2: 0.0\n"
        "projection_parameters:\n"
        f"   fx: {_real(cam.fx)}\n   fy: {_real(cam.fy)}\n   cx: {_real(cam.cx)}\n   cy: {_real(cam.cy)}\n"
    )


def config_yaml(calib, run_dir, options: Dict[str, str]) -> str:
    opt = resolve_options(options)
    num_cams = _integer(opt, "cameras")
    if num_cams not in (1, 2):
        raise ValueError("vins_fusion: cameras must be 1 or 2")
    if calib.num_cams < num_cams:
        raise ValueError(f"vins_fusion: cameras={num_cams}, but the calibration has {calib.num_cams}")
    noise = imu_noise(calib, options)
    cam0 = calib.cameras[0]

    if opt["focal_length"].lower() == "camera":
        focal_length = float(cam0.fx)
    else:
        focal_length = _number(opt, "focal_length")
    if not focal_length > 0:
        raise ValueError("vins_fusion: focal_length must be positive")
    g_norm = _number(opt, "g_norm") if opt["g_norm"] != "" else float(calib.gravity)
    td = _number(opt, "td") if opt["td"] != "" else float(calib.cam_time_offset_s)
    estimate_td = _integer(opt, "estimate_td")
    estimate_extrinsic = _integer(opt, "estimate_extrinsic")
    if estimate_td not in (0, 1) or estimate_extrinsic not in (0, 1):
        raise ValueError("vins_fusion: estimate_td and estimate_extrinsic must be 0 or 1")
    solver_time = _number(opt, "max_solver_time")
    iterations = _integer(opt, "max_num_iterations")
    parallax = _number(opt, "keyframe_parallax")
    if not (solver_time > 0 and iterations > 0 and parallax >= 0):
        raise ValueError("vins_fusion: max_solver_time, max_num_iterations must be positive, keyframe_parallax >= 0")
    max_cnt, min_dist, flow_back = (_integer(opt, k) for k in ("max_cnt", "min_dist", "flow_back"))
    if max_cnt <= 0 or min_dist <= 0:
        raise ValueError("vins_fusion: max_cnt and min_dist must be positive")

    lines = [
        "%YAML:1.0",
        "",
        "# Written by kosha_frontend/systems/vins_fusion.py; read by readParameters()",
        "# of vins_estimator/src/estimator/parameters.cpp.",
        "",
        "imu: 1",
        f"num_of_cam: {num_cams}",
        "",
        "# Topic names are read and not used (no ROS).",
        'imu_topic: "/imu0"',
        'image0_topic: "/cam0/image_raw"',
        'image1_topic: "/cam1/image_raw"',
        f'output_path: "{Path(run_dir).as_posix()}"',
        "",
        f'cam0_calib: "{CAMERA_NAMES[0]}"',
        f'cam1_calib: "{CAMERA_NAMES[1]}"',
        f"image_width: {int(cam0.width)}",
        f"image_height: {int(cam0.height)}",
        "",
        "# body_T_cam: a point in the camera frame mapped into the IMU frame.",
        f"estimate_extrinsic: {estimate_extrinsic}",
        "",
    ]
    text = "\n".join(lines) + "\n"
    text += _matrix("body_T_cam0", cam0.T_imu_cam) + "\n"
    # body_T_cam1 is read only with num_of_cam: 2; with one camera it is left out.
    if num_cams == 2:
        text += _matrix("body_T_cam1", calib.cameras[1].T_imu_cam) + "\n"
    lines = [
        "# The runner sets this to 0 in any case: every image is processed.",
        "multiple_thread: 0",
        "",
        "# FeatureTracker (used with --native-frontend only).",
        f"max_cnt: {max_cnt}",
        f"min_dist: {min_dist}",
        "freq: 0",
        f"F_threshold: {_real(_number(opt, 'F_threshold'))}",
        "show_track: 0",
        f"flow_back: {flow_back}",
        "masking: 0",
        "",
        "# Optimization.",
        f"max_solver_time: {_real(solver_time)}",
        f"max_num_iterations: {iterations}",
        f"keyframe_parallax: {_real(parallax)}",
        "# kosha patch: the FOCAL_LENGTH constant of the estimator (460 upstream).",
        f"focal_length: {_real(focal_length)}",
        "",
        "# IMU noise: standard deviations of one sample (see the module text).",
        f"acc_n: {_real(noise['acc_n'])}",
        f"gyr_n: {_real(noise['gyr_n'])}",
        f"acc_w: {_real(noise['acc_w'])}",
        f"gyr_w: {_real(noise['gyr_w'])}",
        f"g_norm: {_real(g_norm)}",
        "",
        "# image time + td = IMU time",
        f"estimate_td: {estimate_td}",
        f"td: {_real(td)}",
    ]
    return text + "\n".join(lines) + "\n"


def write_config(calib, input_dir, run_dir, options) -> List[str]:
    """Write the estimator's configuration files into run_dir.

    calib: kosha_frontend.calibration.Calibration; input_dir, run_dir:
    pathlib.Path; options: dict of str -> str from ``--set key=value``.
    Returns the extra command-line arguments for kosha_vins_fusion."""
    options = dict(options or {})
    opt = resolve_options(options)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    for cam in calib.cameras[:2]:
        if not (cam.fx > 0 and cam.fy > 0 and cam.width > 0 and cam.height > 0):
            raise ValueError("vins_fusion: the calibration has a camera without intrinsics or size")

    text = config_yaml(calib, run_dir, options)
    num_cams = _integer(opt, "cameras")
    for i in range(num_cams):
        (run_dir / CAMERA_NAMES[i]).write_text(camera_yaml(calib.cameras[i], f"cam{i}"))
    config_path = run_dir / CONFIG_NAME
    config_path.write_text(text)

    args = ["--config", str(config_path)]
    for key in RUNNER_OPTIONS:
        if key in options:
            value = _number(opt, key)
            if value < 0:
                raise ValueError(f"vins_fusion: {key} must not be negative")
            flag = "--" + key.replace("_", "-")
            args += [flag, str(int(value)) if key != "imu_lead_s" else repr(value)]
    return args
