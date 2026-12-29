"""EnVIO (ensemble_vio, https://github.com/lastflowers/envio): configuration.

EnVIO is a ROS node that reads its parameters from the parameter server (a
Kalibr camchain yaml plus the values of a launch file). The ROS-free runner
``kosha_envio`` reads the same parameters, under the same names, from
``<run-dir>/envio_config.txt``: one ``name value...`` line each. Names that
start with ``native:`` are used only with ``--native-frontend`` and then
replace the parameter of the same name (this writer is not told which front
end will run, so the file carries both).

Conventions, taken from EnVIO's source at the pinned commit:

* ``cam0/T_cam_imu`` (row-major 4x4) maps a point of the IMU frame into the
  camera-0 frame: ``sl_iekf::LoadParameters`` stores it as ``Tlb_`` and uses
  its inverse ``Tbl_`` as the pose of the camera in the IMU frame
  (``T_gc = Xi * Tbl_``). It is the inverse of ``Calibration.T_i_c(0)``.
* ``cam1/T_cn_cnm1`` maps a point of the camera-0 frame into the camera-1
  frame (``vision_meas::T_rl_``; ``TwoViewTriangulation`` uses its inverse to
  bring the right viewing ray into the left frame).
* ``Q/velocity``, ``Q/attitude``, ``Q/ba``, ``Q/bg`` are continuous-time
  noise densities: ``sl_iekf::propagateCovariance`` adds ``G Q G^T dt`` with
  ``Q = diag(std^2)``. They are the accelerometer and gyroscope white noise
  and the two bias random walks of the calibration, unscaled.
* ``cam0/timeshift_cam_imu`` is added to the image time to get IMU time
  (``envio_node.cpp``: ``vis_meas.timestamp() + estimator.getTimeOffset()``).
* The estimate is the pose of the IMU in a gravity-aligned world frame whose
  z axis points down (``grav_ = (0, 0, 9.81)``); EnVIO's rotation matrix in
  ``Xi_`` is R_world_imu, written as a Hamilton quaternion by the runner.

Options (``--set key=value``): see ``OPTIONS`` below and
``kosha/native/envio/README.md``. A value given with ``--set`` applies to both
front ends.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np

NAME = "envio"
TITLE = "EnVIO"
CAMERAS = 2
USES_IMU = True
ESTIMATE_FRAME = "imu"
ALIGN = "se3"
UPSTREAM = "https://github.com/lastflowers/envio"

CONFIG_NAME = "envio_config.txt"
PREFIX = "/envio_node/"

# Parameters of EnVIO, with the values of launch/nesl_envio_euroc.launch
# unless a comment says otherwise. name -> (type, default for the track
# files, default for --native-frontend).
ENVIO_PARAMS = {
    # vision_meas: grid of the detector (native front end only)
    "nx": (int, 25, 25),
    "ny": (int, 15, 15),
    # accepted stereo depth [m] and parallax [px]. min_depth 0.3 as in the
    # launch files for hand-held cameras (kaistvio, mynt).
    "min_depth": (float, 0.3, 0.3),
    "max_depth": (float, 20.0, 20.0),
    "min_parallax": (float, 1.0, 1.0),
    "ransac_thr": (float, 1.0, 1.0),
    # initial standard deviations [rad, m, m/s, m/s^2, rad/s, m, 1/m].
    # P0/velocity is 0.1 in the launch files, which assume a start at rest;
    # 0.5 here because a recording of a walking person may not start at rest.
    "P0/attitude": (float, 0.0175, 0.0175),
    "P0/position": (float, 3e-2, 3e-2),
    "P0/velocity": (float, 0.5, 0.5),
    "P0/ba": (float, 0.1962, 0.1962),
    "P0/bg": (float, 1e-3, 1e-3),
    "P0/depth": (float, 1.5, 1.5),
    "P0/idepth": (float, 0.1, 0.1),
    # depth parametrization: the launch files use the depth; the code default
    # is the inverse depth, which features without stereo depth need.
    "inverse_depth": (bool, True, False),
    # photometric update
    "R_std": (float, 24.0, 24.0),
    "max_lifetime": (int, 200, 200),
    "thr_stop": (float, 1e-5, 1e-5),
    # time limit [s] of the iterated update. 0.03 in the launch file, where it
    # keeps the node real time; here the runs are offline and must not depend
    # on the speed of the machine.
    "max_itime": (float, 1e6, 1e6),
    "max_diff": (float, 20.0, 20.0),
    "N_en": (int, 50, 50),
    "use_stochastic_gradient": (bool, True, True),
    "thr_weak": (float, 1.0, 1.0),
    # number of features in the state: 150 in the launch file; 200 with the
    # track files, which offer 150 to 300 tracks per image.
    "thr_num": (int, 200, 150),
    "uniform_dist": (int, 20, 20),
    "max_iter": (int, 3, 3),
}

# Parameters of the runner and of the track back end ("/envio_node/kosha/...").
# name -> (type, default). None: the default depends on other options.
KOSHA_PARAMS = {
    "update": (str, "reprojection"),   # reprojection | photometric
    "features": (str, None),           # all | stereo
    "patch_check": (bool, None),       # EnVIO's NCC / intensity test at the tracked position
    "ncc_min": (float, 0.80),
    "px_std": (float, 1.5),            # [px] noise of a tracked position
    "chi2_gate": (float, 9.21),        # 99 % of chi-square with 2 dof; 0: off
    "gate_max_fraction": (float, 0.5),
    "mono_depth": (float, 3.0),        # [m]
    "mono_idepth_std": (float, 0.3),   # [1/m]
    "mono_min_obs": (int, 2),
    "max_rejects": (int, 2),
    "init_max_gyro": (float, 0.05),    # [rad/s]; 0: always take the mean rate as bias
    "stereo_warp": (int, None),        # native front end: 0 | 1
    "seed": (int, 1),
    "verbose": (int, 0),
}

# Options that are not parameters themselves.
EXTRA_OPTIONS = {
    "init_seconds": (float, 1.0),      # length of the initialization window
    "num_init_samples": (int, None),   # overrides init_seconds
    "imu_noise_scale": (float, 1.0),   # multiplies the four Q values
    "Q/velocity": (float, None),
    "Q/attitude": (float, None),
    "Q/ba": (float, None),
    "Q/bg": (float, None),
}

OPTIONS = sorted(set(ENVIO_PARAMS) | set(KOSHA_PARAMS) | set(EXTRA_OPTIONS))


def _convert(key: str, kind, text):
    text = str(text).strip()
    try:
        if kind is bool:
            low = text.lower()
            if low in ("1", "true", "yes", "on"):
                return True
            if low in ("0", "false", "no", "off"):
                return False
            raise ValueError(text)
        if kind is int:
            return int(text)
        if kind is float:
            value = float(text)
            if not np.isfinite(value):
                raise ValueError(text)
            return value
        return text
    except ValueError:
        raise ValueError(f"envio: option {key}={text!r} is not a valid {kind.__name__}") from None


def _fmt(value) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    if isinstance(value, (list, tuple, np.ndarray)):
        return " ".join(_fmt(v) for v in np.asarray(value).reshape(-1).tolist())
    return str(value)


def stereo_rotation_deg(calib) -> float:
    """Angle between the orientations of the two cameras."""
    R = calib.T_c0_c1()[:3, :3]
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


def build_parameters(calib, options: Dict[str, str]) -> Dict[str, object]:
    """All parameters as ``name -> value``; names with ``native:`` in front
    hold the values for --native-frontend where they differ."""
    options = dict(options or {})
    unknown = sorted(k for k in options if k not in OPTIONS)
    if unknown:
        raise ValueError(f"envio: unknown option(s) {unknown}; known: {', '.join(OPTIONS)}")
    if calib.num_cams < 2:
        raise ValueError("envio: two cameras are needed")

    params: Dict[str, object] = {}
    native: Dict[str, object] = {}

    # --- cameras (Kalibr camchain names) -----------------------------------
    c0, c1 = calib.cameras[0], calib.cameras[1]
    T_cam0_imu = calib.T_cam_imu(0)                 # IMU frame -> camera 0
    T_c1_c0 = calib.T_cam_imu(1) @ c0.T_imu_cam     # camera 0 -> camera 1
    params["cam0/intrinsics"] = [c0.fx, c0.fy, c0.cx, c0.cy]
    params["cam0/resolution"] = [int(c0.width), int(c0.height)]
    # The images are undistorted pinhole images: radtan with zero
    # coefficients. Only vision_meas (native front end) reads these three.
    params["cam0/distortion_model"] = "radtan"
    params["cam0/distortion_coeffs"] = [0.0, 0.0, 0.0, 0.0]
    params["cam0/T_cam_imu"] = T_cam0_imu.reshape(-1)
    params["cam0/timeshift_cam_imu"] = float(calib.cam_time_offset_s)
    params["cam1/intrinsics"] = [c1.fx, c1.fy, c1.cx, c1.cy]
    params["cam1/resolution"] = [int(c1.width), int(c1.height)]
    params["cam1/distortion_coeffs"] = [0.0, 0.0, 0.0, 0.0]
    params["cam1/T_cn_cnm1"] = T_c1_c0.reshape(-1)

    # --- EnVIO's own parameters --------------------------------------------
    for key, (kind, tracks_default, native_default) in ENVIO_PARAMS.items():
        if key in options:
            params[key] = _convert(key, kind, options[key])
        else:
            params[key] = tracks_default
            if native_default != tracks_default:
                native[key] = native_default

    # --- IMU ----------------------------------------------------------------
    scale = _convert("imu_noise_scale", float, options.get("imu_noise_scale", 1.0))
    if not scale > 0:
        raise ValueError("envio: imu_noise_scale must be positive")
    densities = {"Q/velocity": calib.acc_noise, "Q/attitude": calib.gyr_noise,
                 "Q/ba": calib.acc_walk, "Q/bg": calib.gyr_walk}
    for key, value in densities.items():
        if key in options:
            params[key] = _convert(key, float, options[key])
        else:
            params[key] = float(value) * scale
        if not params[key] > 0:
            raise ValueError(f"envio: {key} must be positive")

    if "num_init_samples" in options:
        num_init = _convert("num_init_samples", int, options["num_init_samples"])
    else:
        seconds = _convert("init_seconds", float, options.get("init_seconds", EXTRA_OPTIONS["init_seconds"][1]))
        if not calib.imu_rate > 0:
            raise ValueError("envio: the calibration has no IMU rate; set num_init_samples")
        num_init = int(round(seconds * calib.imu_rate))
    if num_init < 1:
        raise ValueError("envio: the initialization needs at least one IMU sample")
    params["num_init_samples"] = num_init

    # The IMU frame is the body ("vehicle") frame of the estimate.
    params["roll_imu_vehicle"] = 0.0
    params["pitch_imu_vehicle"] = 0.0
    params["yaw_imu_vehicle"] = 0.0

    # --- runner and track back end ------------------------------------------
    kosha: Dict[str, object] = {}
    for key, (kind, default) in KOSHA_PARAMS.items():
        kosha[key] = _convert(key, kind, options[key]) if key in options else default
    if kosha["update"] not in ("reprojection", "photometric"):
        raise ValueError("envio: update must be reprojection or photometric")
    photometric = kosha["update"] == "photometric"
    if kosha["features"] is None:
        # EnVIO gives every feature a stereo depth. The reprojection update
        # can also use tracks seen by camera 0 only; the photometric update
        # keeps EnVIO's requirement.
        kosha["features"] = "stereo" if photometric else "all"
    if kosha["features"] not in ("all", "stereo"):
        raise ValueError("envio: features must be all or stereo")
    if kosha["patch_check"] is None:
        kosha["patch_check"] = photometric
    if kosha["features"] == "all" and not params["inverse_depth"]:
        raise ValueError("envio: features=all needs inverse_depth=true (a feature without stereo "
                         "depth starts from a prior on its inverse depth)")
    if kosha["stereo_warp"] is None:
        # LK matching from the left to the right image at the same pixel
        # position only works for nearly parallel cameras of equal image size.
        differ = (c0.width, c0.height) != (c1.width, c1.height)
        kosha["stereo_warp"] = 1 if (stereo_rotation_deg(calib) > 5.0 or differ) else 0
    if kosha["stereo_warp"] not in (0, 1):
        raise ValueError("envio: stereo_warp must be 0 or 1")
    for key in ("px_std", "mono_depth", "mono_idepth_std"):
        if not kosha[key] > 0:
            raise ValueError(f"envio: {key} must be positive")
    if params["thr_num"] < 1 or params["max_iter"] < 1:
        raise ValueError("envio: thr_num and max_iter must be >= 1")
    for key, value in kosha.items():
        params["kosha/" + key] = value

    out = {PREFIX + k: v for k, v in params.items()}
    out.update({"native:" + PREFIX + k: v for k, v in native.items()})
    return out


def write_config(calib, input_dir, run_dir, options) -> List[str]:
    """Write the estimator's configuration files into run_dir.

    calib: kosha_frontend.calibration.Calibration; input_dir, run_dir:
    pathlib.Path; options: dict of str -> str from `--set key=value`.
    Returns the extra command-line arguments for kosha_envio."""
    params = build_parameters(calib, options)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / CONFIG_NAME
    lines = [
        "# Parameters of EnVIO for kosha_envio, written by kosha_frontend/systems/envio.py.",
        "# The names are the ROS parameter names EnVIO reads; 'native:' marks a value that",
        "# is used only with --native-frontend.",
        f"# stereo rig: {stereo_rotation_deg(calib):.1f} deg between the cameras, "
        f"baseline {calib.baseline():.4f} m",
    ]
    for key in sorted(params):
        lines.append(f"{key} {_fmt(params[key])}")
    path.write_text("\n".join(lines) + "\n")
    return ["--config", str(path)]
