"""Files OKVIS2 reads and writes: its configuration (YAML), the dataset folder
in the layout its reader expects, and its trajectory CSV.

Only numpy is used here.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .calibration import Rig

# IMU noise models (continuous time): gyroscope / accelerometer noise density
# and bias random walk.
#
#   okvis      the model of OKVIS2's own EuRoC configuration (config/euroc.yaml).
#              OKVIS2 is tuned with noise far above the datasheet values.
#   basalt     the model Basalt ships for consumer IMUs, used by Basalt-VIO-Kosha
#              from version 3 on (--imu-noise tuned there).
#   datasheet  the densities in the LaMAria calibration file. They describe a
#              perfect sensor at rest; Basalt-VIO-Kosha found them far too
#              optimistic (its versions 1 and 2).
IMU_NOISE = {
    "okvis": {"sigma_g_c": 2.0e-3, "sigma_a_c": 2.0e-2, "sigma_gw_c": 2.0e-4, "sigma_aw_c": 2.0e-2},
    "basalt": {"sigma_g_c": 2.82e-4, "sigma_a_c": 1.6e-2, "sigma_gw_c": 1.0e-4, "sigma_aw_c": 1.0e-3},
}

# Calibration file key -> OKVIS2 parameter ("datasheet" model).
_DATASHEET_KEYS = {
    "sigma_g_c": ("gyro_noise_density", "gyroscope_noise_density"),
    "sigma_a_c": ("acc_noise_density", "accelerometer_noise_density"),
    "sigma_gw_c": ("gyro_bias_random_walk_sigma", "gyroscope_random_walk"),
    "sigma_aw_c": ("acc_bias_random_walk_sigma", "accelerometer_random_walk"),
}

# Everything but the cameras. Same entries as okvis2/config/euroc.yaml; values
# that differ from it are commented.
DEFAULT_CONFIG: Dict[str, Dict[str, Any]] = {
    "camera_parameters": {
        "timestamp_tolerance": 0.005,
        "sync_cameras": [0, 1],
        "image_delay": 0.0,
        "online_calibration": {
            "do_extrinsics": False,
            "do_extrinsics_final_ba": False,  # euroc.yaml: true (only used by the final BA)
            "sigma_r": 0.01,
            "sigma_alpha": 0.1,
            "sigma_r_final_ba": 0.03,
            "sigma_alpha_final_ba": 0.3,
        },
    },
    "imu_parameters": {
        "use": True,
        "a_max": 150.0,  # saturation; generous, the Aria IMU range is not in the calibration
        "g_max": 17.0,
        "sigma_g_c": 2.0e-3,
        "sigma_a_c": 2.0e-2,
        # Bias priors. The LaMAria ASL folders hold raw IMU samples (no factory
        # rectification, see Basalt-VIO-Kosha), so the initial biases are
        # unknown: wider than euroc.yaml (0.01 rad/s, 0.1 m/s^2).
        "sigma_bg": 0.03,
        "sigma_ba": 0.2,
        "sigma_gw_c": 2.0e-4,
        "sigma_aw_c": 2.0e-2,
        "g": 9.81,
        "g0": [0.0, 0.0, 0.0],
        "a0": [0.0, 0.0, 0.0],
        "T_BS": [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    },
    "frontend_parameters": {
        # BRISK settings: used by the baseline (--frontend brisk) only, except
        # detection_threshold, which also sets the keypoint radius of OKVIS2's
        # covisibility measure.
        "detection_threshold": 38.0,
        "absolute_threshold": 150.0,
        "matching_threshold": 60.0,
        "octaves": 0,
        "max_num_keypoints": 700,
        "keyframe_overlap": 0.6,
        "use_cnn": False,
        "parallelise_detection": True,
        "num_matching_threads": 4,
    },
    "estimator_parameters": {
        "num_keyframes": 5,
        "num_loop_closure_frames": 3,
        "num_imu_frames": 3,
        "do_loop_closures": False,  # set by run_okvis2.py (--loop-closures)
        "do_final_ba": False,
        "enforce_realtime": False,
        "realtime_min_iterations": 3,
        "realtime_max_iterations": 10,
        "realtime_time_limit": 0.035,
        "realtime_num_threads": 3,
        "full_graph_iterations": 15,
        "full_graph_num_threads": 3,
        "p_dbow": 0.4,
        "drift_percentage_heuristic": 1.35,
    },
    "output_parameters": {
        "display_matches": False,
        "display_overhead": False,
    },
}


# ----------------------------------------------------------------- IMU ----


def _find_key(node: Any, keys: Sequence[str]) -> Optional[float]:
    """Depth-first search for a number stored under one of `keys`."""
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


def imu_noise(model: str, calib_path: str, scale: float = 1.0) -> Dict[str, float]:
    """The four noise parameters of OKVIS2 for a noise model (see IMU_NOISE)."""
    if model in IMU_NOISE:
        values = dict(IMU_NOISE[model])
    elif model == "datasheet":
        with open(calib_path) as f:
            calib = json.load(f)
        values = {}
        for name, keys in _DATASHEET_KEYS.items():
            value = _find_key(calib, keys)
            if value is None:
                raise ValueError(
                    f"{calib_path} has no {keys[0]}: --imu-noise datasheet needs the IMU "
                    "entries of the LaMAria calibration; use --imu-noise okvis or basalt")
            values[name] = value
    else:
        raise ValueError(f"unknown IMU noise model {model!r}")
    return {k: float(scale) * v for k, v in values.items()}


def load_imu_intrinsics(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """imu_intrinsics.json of Basalt-VIO-Kosha's check_calibration.py ->
    (gyroscope matrix 3x3, gyroscope bias, accelerometer bias). The corrected
    samples are ``gyro @ M.T - bg`` and ``accel - ba``."""
    with open(path) as f:
        d = json.load(f)
    M = np.asarray(d.get("gyro_matrix", np.eye(3)), dtype=np.float64).reshape(3, 3)
    bg = np.asarray(d.get("gyro_bias", [0, 0, 0]), dtype=np.float64).reshape(3)
    ba = np.asarray(d.get("accel_bias", [0, 0, 0]), dtype=np.float64).reshape(3)
    if not (np.isfinite(M).all() and np.isfinite(bg).all() and np.isfinite(ba).all()):
        raise ValueError(f"{path}: values are not finite")
    if np.abs(M - np.eye(3)).max() > 0.1 or np.abs(bg).max() > 0.2 or np.abs(ba).max() > 3.0:
        raise ValueError(f"{path}: implausible IMU intrinsics (matrix {M.tolist()}, gyro bias "
                         f"{bg.tolist()}, accel bias {ba.tolist()})")
    return M, bg, ba


# -------------------------------------------------------------- config ----


def apply_overrides(config: Dict[str, Dict[str, Any]], overrides: Sequence[str]) -> None:
    """--okvis-set SECTION.KEY=VALUE, e.g. estimator_parameters.num_keyframes=7.
    The value takes the type of the entry it replaces."""
    for item in overrides:
        path, sep, raw = item.partition("=")
        parts = [p.strip() for p in path.split(".")]
        if not sep or len(parts) < 2:
            raise SystemExit(f"--okvis-set {item!r}: expected SECTION.KEY=VALUE")
        node = config
        for p in parts[:-1]:
            if not isinstance(node.get(p), dict):
                raise SystemExit(f"--okvis-set {item!r}: no section {p!r}. Sections: "
                                 + ", ".join(k for k, v in node.items() if isinstance(v, dict)))
            node = node[p]
        key = parts[-1]
        if key not in node or isinstance(node[key], dict):
            raise SystemExit(f"--okvis-set {item!r}: no entry {key!r}. Entries: "
                             + ", ".join(k for k, v in node.items() if not isinstance(v, dict)))
        old = node[key]
        raw = raw.strip()
        try:
            if isinstance(old, bool):
                if raw.lower() not in ("true", "false", "0", "1"):
                    raise ValueError(raw)
                new: Any = raw.lower() in ("true", "1")
            elif isinstance(old, int):
                new = int(raw)
            elif isinstance(old, float):
                new = float(raw)
            elif isinstance(old, list):
                new = [type(old[0])(v) for v in raw.strip("[]").split(",")]
                if len(new) != len(old):
                    raise ValueError(raw)
            else:
                new = raw
        except ValueError:
            raise SystemExit(f"--okvis-set {item!r}: {key} needs a {type(old).__name__}"
                             + (f" list of {len(old)}" if isinstance(old, list) else ""))
        node[key] = new
        print(f"OKVIS2 configuration: {path.strip()} = {new} (was {old})")


def _scalar(value: Any) -> str:
    """A value in the form OKVIS2's reader accepts: it tests reals with
    isReal(), so a real must not look like an integer."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError(f"cannot write {value} to the OKVIS2 configuration")
        return repr(float(value))  # shortest exact form; always has '.' or 'e'
    return str(value)


def _emit(node: Dict[str, Any], indent: int, lines: List[str]) -> None:
    pad = " " * indent
    for key, value in node.items():
        if isinstance(value, dict):
            lines.append(f"{pad}{key}:")
            _emit(value, indent + 4, lines)
        elif isinstance(value, list):
            lines.append(f"{pad}{key}: [" + ", ".join(_scalar(v) for v in value) + "]")
        else:
            lines.append(f"{pad}{key}: {_scalar(value)}")


def write_config(path: str, rig: Rig, config: Dict[str, Dict[str, Any]]) -> None:
    """OKVIS2 configuration for a rig of pinhole cameras without distortion
    (the LaMAria ASL images are undistorted). ``T_SC`` is the pose of the
    camera in the IMU frame, which is ``T_imu_cam`` of the calibration."""
    lines = ["%YAML:1.0", "cameras:"]
    for cam in range(rig.num_cams):
        T = rig.T_imu_cam[cam]
        fx, fy, cx, cy = [float(v) for v in rig.K[cam]]
        width, height = rig.size[cam]
        rows = [", ".join(_scalar(float(v)) for v in T[r]) for r in range(3)]
        rows.append("0.0, 0.0, 0.0, 1.0")
        lines.append("     - {T_SC:")
        lines.append("        [ " + ",\n          ".join(rows) + "],")
        lines.append(f"        image_dimension: [{int(width)}, {int(height)}],")
        lines.append("        distortion_coefficients: [0.0, 0.0, 0.0, 0.0],")
        lines.append("        distortion_type: radialtangential,")
        lines.append(f"        focal_length: [{_scalar(fx)}, {_scalar(fy)}],")
        lines.append(f"        principal_point: [{_scalar(cx)}, {_scalar(cy)}],")
        lines.append("        camera_type: gray,")
        lines.append("        slam_use: okvis}")
        lines.append("")
    config = copy.deepcopy(config)
    config["camera_parameters"]["sync_cameras"] = list(range(rig.num_cams))
    for section, values in config.items():
        lines.append(f"{section}:")
        _emit(values, 4, lines)
        lines.append("")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines))


# --------------------------------------------------------------- input ----


def prepare_input(
    work_dir: str,
    image_paths: Sequence[Sequence[Path]],
    image_t_ns: np.ndarray,
    imu_t_ns: np.ndarray,
    gyro: np.ndarray,
    accel: np.ndarray,
) -> Dict[str, Any]:
    """Dataset folder for OKVIS2's reader (okvis/DatasetReader):

        cam<i>/data.csv   header line, then "timestamp [ns],file name"
        cam<i>/data       link to the folder with the images
        imu0/data.csv     header line, then "timestamp [ns],gyro xyz,accel xyz"

    Nothing is copied. The IMU file starts 0.1 s before the first image: the
    reader hands over all earlier samples before the first image, and OKVIS2
    blocks once 500 samples wait in its queue (0.5 s at the 1 kHz of Aria).
    """
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    num_cams = len(image_paths[0])
    for cam in range(num_cams):
        cam_dir = work / f"cam{cam}"
        data = cam_dir / "data"
        if data.is_symlink() or data.is_file():
            data.unlink()
        elif data.is_dir():
            shutil.rmtree(data)
        cam_dir.mkdir(parents=True, exist_ok=True)
        files = [Path(p[cam]).resolve() for p in image_paths]
        parents = {f.parent for f in files}
        if len(parents) == 1:
            os.symlink(str(parents.pop()), str(data), target_is_directory=True)
            names = [f.name for f in files]
        else:  # images spread over folders: one link per image
            data.mkdir()
            names = []
            for t, f in zip(image_t_ns, files):
                name = f"{int(t)}{f.suffix}"
                os.symlink(str(f), str(data / name))
                names.append(name)
        with open(cam_dir / "data.csv", "w") as f:
            f.write("#timestamp [ns],filename\n")
            f.writelines(f"{int(t)},{name}\n" for t, name in zip(image_t_ns, names))

    first, last = int(image_t_ns[0]), int(image_t_ns[-1])
    sel = (imu_t_ns >= first - 100_000_000) & (imu_t_ns <= last + 500_000_000)
    t_sel, g_sel, a_sel = imu_t_ns[sel], gyro[sel], accel[sel]
    (work / "imu0").mkdir(exist_ok=True)
    with open(work / "imu0" / "data.csv", "w") as f:
        f.write("#timestamp [ns],w_x [rad s^-1],w_y,w_z,a_x [m s^-2],a_y,a_z\n")
        f.writelines(
            f"{int(t)},{g[0]:.9f},{g[1]:.9f},{g[2]:.9f},{a[0]:.9f},{a[1]:.9f},{a[2]:.9f}\n"
            for t, g, a in zip(t_sel, g_sel, a_sel))

    info: Dict[str, Any] = {"frames": int(len(image_t_ns)), "imu_samples": int(len(t_sel))}
    if len(t_sel) > 1:
        info["imu_rate_hz"] = float((len(t_sel) - 1) / ((t_sel[-1] - t_sel[0]) * 1e-9))
        info["imu_before_first_image_s"] = float((first - t_sel[0]) * 1e-9)
        info["imu_after_last_image_s"] = float((t_sel[-1] - last) * 1e-9)
    return info


# -------------------------------------------------------------- output ----


def read_trajectory_csv(path: str) -> Dict[str, np.ndarray]:
    """OKVIS2 trajectory CSV (okvis/TrajectoryOutput): timestamp [ns],
    position of the IMU in the world, orientation (qx qy qz qw, world from
    IMU), velocity, gyroscope bias, accelerometer bias.

    Returns t_ns (N,), pos (N,3), quat (N,4) xyzw, vel, gyro_bias, accel_bias,
    sorted by time, one row per timestamp (the last one written)."""
    rows: Dict[int, List[float]] = {}
    with open(path) as f:
        for line in f:
            tok = [t.strip() for t in line.split(",")]
            tok = [t for t in tok if t]
            if len(tok) < 8 or not tok[0].isdigit():
                continue  # header
            try:
                values = [float(v) for v in tok[1:17]]
            except ValueError:
                continue
            if not np.isfinite(values[:7]).all():
                continue
            values += [float("nan")] * (16 - len(values))
            rows[int(tok[0])] = values
    t = np.asarray(sorted(rows), dtype=np.int64)
    data = np.asarray([rows[int(k)] for k in t], dtype=np.float64).reshape(len(t), 16)
    quat = data[:, 3:7]
    norm = np.linalg.norm(quat, axis=1, keepdims=True)
    return {
        "t_ns": t,
        "pos": data[:, 0:3],
        "quat": quat / np.where(norm > 0, norm, 1.0),
        "vel": data[:, 7:10],
        "gyro_bias": data[:, 10:13],
        "accel_bias": data[:, 13:16],
    }


def read_frames_csv(path: str) -> Dict[str, np.ndarray]:
    """okvis2_frames.csv written by okvis_app_kosha: per frame the keyframe
    flag, tracking quality (0 good, 1 marginal, 2 lost), loop closure flag and
    the number of landmarks."""
    names = ["timestamp", "state_id", "keyframe", "tracking_quality", "recognised_place", "landmarks"]
    rows = []
    p = Path(path)
    if p.is_file():
        for line in p.read_text().splitlines()[1:]:
            tok = line.split(",")
            if len(tok) == len(names) and tok[0].isdigit():
                rows.append([int(v) for v in tok])
    data = np.asarray(rows, dtype=np.int64).reshape(len(rows), len(names))
    return {name: data[:, i] for i, name in enumerate(names)}
