"""Everything Kimera-VIO reads and writes on disk for one run:

  * the parameter folder (camera, IMU, front-end, back-end YAML files),
  * the dataset folder in the layout of Kimera's EuRoC reader,
  * the command line of ``stereoVIOEuroc``,
  * the trajectory log ``traj_vio.csv``.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from .virtual_rig import VirtualRig

# Front-end entries changed from Kimera's EuRoC parameters (params/Euroc).
FRONTEND_DEFAULTS = {
    # A stereo match gives a depth of focal * baseline / disparity. With the
    # 14 cm baseline of Aria and a focal length of about 240 px, 10 m is a
    # disparity of 3.3 px; matches beyond are used as monocular measurements.
    "minPointDist": 0.3,
    "maxPointDist": 10.0,
}

# Back-end entries changed from Kimera's EuRoC parameters.
BACKEND_DEFAULTS = {
    # 1: start from the IMU (gravity direction, zero velocity), as the
    # RealSense parameters of Kimera do. 0 would read the first ground-truth
    # state (EuRoC default).
    "autoInitialize": 1,
}


def set_param(text: str, key: str, value) -> str:
    """Replace the value of ``key: value`` in an OpenCV YAML text; a comment
    after the value is kept. The key must exist exactly once."""
    pattern = re.compile(r"^(\s*" + re.escape(key) + r"\s*:[ \t]*)([^#\n]*?)([ \t]*(#.*)?)$",
                         re.MULTILINE)
    if isinstance(value, bool):
        value = int(value)
    if isinstance(value, float):
        value = repr(float(value))
    text, n = pattern.subn(lambda m: m.group(1) + str(value) + m.group(3), text)
    if n != 1:
        raise KeyError(f"parameter {key!r} found {n} times (expected once)")
    return text


def parse_overrides(items: Optional[Iterable[str]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"expected KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def _matrix_text(T: np.ndarray) -> str:
    rows = [", ".join(repr(float(v)) for v in row) for row in np.asarray(T)]
    return "[" + (",\n         ".join(rows)) + "]"


def camera_yaml(name: str, T_imu_cam: np.ndarray, K, size, rate_hz: float) -> str:
    fx, fy, cx, cy = [float(v) for v in K]
    return (
        "%YAML:1.0\n"
        "# Written by kosha/run_kimera.py: a virtual pinhole camera, see\n"
        "# kosha/kosha_kimera/virtual_rig.py.\n"
        f"camera_id: {name}\n\n"
        "# Sensor extrinsics wrt. the body-frame (the IMU).\n"
        "T_BS:\n  cols: 4\n  rows: 4\n"
        f"  data: {_matrix_text(T_imu_cam)}\n\n"
        f"rate_hz: {max(1, int(round(rate_hz)))}\n"
        f"resolution: [{int(size[0])}, {int(size[1])}]\n"
        "camera_model: pinhole\n"
        f"intrinsics: [{fx!r}, {fy!r}, {cx!r}, {cy!r}] #fu, fv, cu, cv\n"
        "distortion_model: radial-tangential\n"
        "distortion_coefficients: [0.0, 0.0, 0.0, 0.0]\n"
    )


def write_params(
    out_dir: str,
    template_dir: str,
    vr: VirtualRig,
    imu_noise: Dict[str, float],
    camera_rate_hz: float,
    parallel: bool = False,
    backend_type: int = 1,
    frontend_set: Optional[Dict[str, str]] = None,
    backend_set: Optional[Dict[str, str]] = None,
    imu_set: Optional[Dict[str, str]] = None,
) -> Dict[str, Dict[str, object]]:
    """Write Kimera's parameter folder: the EuRoC files of `template_dir`
    with the cameras, the IMU and a few entries replaced. Returns the entries
    that differ from the template."""
    out = Path(out_dir)
    template = Path(template_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("FrontendParams.yaml", "BackendParams.yaml", "ImuParams.yaml",
                 "PipelineParams.yaml", "DisplayParams.yaml", "LcdParams.yaml"):
        if not (template / name).is_file():
            raise FileNotFoundError(f"{template / name} not found (Kimera's params/Euroc folder)")

    (out / "LeftCameraParams.yaml").write_text(
        camera_yaml("left_cam", vr.T_imu_left, vr.K, vr.size, camera_rate_hz))
    (out / "RightCameraParams.yaml").write_text(
        camera_yaml("right_cam", vr.T_imu_right, vr.K, vr.size, camera_rate_hz))

    changed: Dict[str, Dict[str, object]] = {}

    def rewrite(name: str, values: Dict[str, object]) -> None:
        text = (template / name).read_text()
        for key, value in values.items():
            text = set_param(text, key, value)
        (out / name).write_text(text)
        changed[name] = dict(values)

    frontend = dict(FRONTEND_DEFAULTS)
    frontend["nominalBaseline"] = round(vr.baseline, 5)
    frontend.update(frontend_set or {})
    rewrite("FrontendParams.yaml", frontend)

    backend = dict(BACKEND_DEFAULTS)
    backend.update(backend_set or {})
    rewrite("BackendParams.yaml", backend)

    imu = {
        "rate_hz": int(round(imu_noise["update_rate"])),
        "gyroscope_noise_density": imu_noise["gyroscope_noise_density"],
        "gyroscope_random_walk": imu_noise["gyroscope_random_walk"],
        "accelerometer_noise_density": imu_noise["accelerometer_noise_density"],
        "accelerometer_random_walk": imu_noise["accelerometer_random_walk"],
    }
    imu.update(imu_set or {})
    rewrite("ImuParams.yaml", imu)

    rewrite("PipelineParams.yaml", {"frontend_type": 1, "backend_type": int(backend_type),
                                    "parallel_run": int(parallel)})
    for name in ("DisplayParams.yaml", "LcdParams.yaml"):
        shutil.copyfile(template / name, out / name)
    return changed


# ------------------------------------------------------------------ dataset --

def _link(target: Path, link: Path) -> None:
    if link.is_symlink() or link.exists():
        if link.is_symlink() and os.readlink(link) == str(target):
            return
        link.unlink()
    os.symlink(target, link)


def write_dataset(
    out_dir: str,
    image_t_ns: np.ndarray,
    image_paths: Sequence[Sequence[Path]],
    imu_t_ns: np.ndarray,
    gyro: np.ndarray,
    accel: np.ndarray,
    gt=None,
) -> str:
    """Folder Kimera's EuRoC reader accepts (``<out_dir>/mav0/...``).

    Images are not copied: ``cam0/data/<timestamp>.png`` are links to the
    original files (Kimera builds the file name from the timestamp). The IMU
    samples are written as given (with the intrinsics already applied, if
    any). Kimera insists on a ground-truth file; it is written from `gt`
    (a Trajectory of the IMU frame) or, without one, with two placeholder
    rows, and is only read by Kimera when autoInitialize is 0.
    """
    root = Path(out_dir) / "mav0"
    for cam in (0, 1):
        data = root / f"cam{cam}" / "data"
        data.mkdir(parents=True, exist_ok=True)
        wanted = {f"{int(t)}.png" for t in image_t_ns}
        for old in data.iterdir():  # links of an earlier, longer run
            if old.name not in wanted:
                old.unlink()
        lines = ["#timestamp [ns],filename"]
        for t, paths in zip(image_t_ns, image_paths):
            name = f"{int(t)}.png"
            # without a cam1 (--rig mono) Kimera still loads a right image
            _link(Path(paths[min(cam, len(paths) - 1)]).resolve(), data / name)
            lines.append(f"{int(t)},{name}")
        (root / f"cam{cam}" / "data.csv").write_text("\n".join(lines) + "\n")

    imu_dir = root / "imu0"
    imu_dir.mkdir(parents=True, exist_ok=True)
    # one second of margin around the images
    lo = int(np.searchsorted(imu_t_ns, int(image_t_ns[0]) - 1_000_000_000, side="left"))
    hi = int(np.searchsorted(imu_t_ns, int(image_t_ns[-1]) + 1_000_000_000, side="right"))
    with open(imu_dir / "data.csv", "w") as f:
        f.write("#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
                "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n")
        # Python floats: repr() gives the shortest text that reads back exactly
        stamps = imu_t_ns[lo:hi].tolist()
        for t, w, a in zip(stamps, gyro[lo:hi].tolist(), accel[lo:hi].tolist()):
            f.write(f"{int(t)},{w[0]!r},{w[1]!r},{w[2]!r},{a[0]!r},{a[1]!r},{a[2]!r}\n")

    gt_dir = root / "state_groundtruth_estimate0"
    gt_dir.mkdir(parents=True, exist_ok=True)
    (gt_dir / "sensor.yaml").write_text(
        "%YAML:1.0\n# Ground truth of the body (IMU) frame.\nT_BS:\n  cols: 4\n  rows: 4\n"
        "  data: [1.0, 0.0, 0.0, 0.0,\n         0.0, 1.0, 0.0, 0.0,\n"
        "         0.0, 0.0, 1.0, 0.0,\n         0.0, 0.0, 0.0, 1.0]\n")
    header = ("#timestamp,p_RS_R_x [m],p_RS_R_y [m],p_RS_R_z [m],q_RS_w [],q_RS_x [],q_RS_y [],"
              "q_RS_z [],v_RS_R_x [m s^-1],v_RS_R_y [m s^-1],v_RS_R_z [m s^-1],"
              "b_w_RS_S_x [rad s^-1],b_w_RS_S_y [rad s^-1],b_w_RS_S_z [rad s^-1],"
              "b_a_RS_S_x [m s^-2],b_a_RS_S_y [m s^-2],b_a_RS_S_z [m s^-2]")
    with open(gt_dir / "data.csv", "w") as f:
        f.write(header + "\n")
        if gt is not None and len(gt) >= 2:
            t = gt.t_ns.astype(np.float64) * 1e-9
            vel = np.gradient(gt.pos, t, axis=0)  # world-frame velocity
            rows = zip(gt.t_ns.tolist(), gt.pos.tolist(), gt.quat.tolist(), vel.tolist())
            for t, p, q, v in rows:  # q: xyzw
                f.write(f"{int(t)},{p[0]!r},{p[1]!r},{p[2]!r},"
                        f"{q[3]!r},{q[0]!r},{q[1]!r},{q[2]!r},{v[0]!r},{v[1]!r},{v[2]!r},"
                        "0.0,0.0,0.0,0.0,0.0,0.0\n")
        else:
            for t in (int(image_t_ns[0]), int(image_t_ns[-1]) + 1):
                f.write(f"{t},0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0\n")
    return str(Path(out_dir))


# ---------------------------------------------------------------- execution --

def kimera_command(
    binary: str,
    dataset_dir: str,
    params_dir: str,
    tracks_dir: Optional[str],
    log_dir: str,
    num_frames: int,
    flags_dir: str,
    magsac: bool = True,
    magsac_px: float = 1.5,
    extra: Optional[Sequence[str]] = None,
) -> List[str]:
    """Command line of stereoVIOEuroc. Every flag here is defined by the
    binary (an unknown flag on the command line stops gflags)."""
    cmd = [
        binary,
        "--dataset_type=0",
        f"--dataset_path={dataset_dir}",
        "--initial_k=0",
        f"--final_k={int(num_frames)}",
        f"--params_folder_path={params_dir}",
        # back-end settings of Kimera's EuRoC configuration, unchanged
        f"--flagfile={Path(flags_dir) / 'VioBackend.flags'}",
        f"--flagfile={Path(flags_dir) / 'RegularVioBackend.flags'}",
        "--use_lcd=false",
        "--visualize=false",
        "--viz_type=2",
        "--visualize_feature_tracks=false",
        "--visualize_frontend_images=false",
        "--save_frontend_images=false",
        "--deterministic_random_number_generator=true",
        "--log_output=true",
        f"--output_path={log_dir}",
        "--logtostderr=1",
        "--colorlogtostderr=0",
        "--v=0",
    ]
    if tracks_dir:
        cmd.append(f"--external_tracks_dir={tracks_dir}")
    if magsac:
        cmd += ["--mono_ransac_magsac=true", f"--mono_ransac_magsac_threshold_px={magsac_px}"]
    cmd += list(extra or [])
    return cmd


_SHOW = ("ExternalTracks", "Check failed", "FATAL", "Spin took", "Pipeline successful",
         "terminate called", "Segmentation", "what():")


def run_kimera(cmd: Sequence[str], log_path: str, timeout_s: Optional[float] = None) -> float:
    """Run Kimera, writing its output to `log_path` and showing the lines
    that matter. Returns the wall time [s]; raises if Kimera fails."""
    t0 = time.perf_counter()
    tail: List[str] = []
    with open(log_path, "w") as log:
        log.write(" ".join(cmd) + "\n\n")
        log.flush()
        proc = subprocess.Popen(list(cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace")
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            tail.append(line.rstrip())
            del tail[:-25]
            if any(s in line for s in _SHOW):
                print("  kimera | " + line.rstrip(), flush=True)
            if timeout_s is not None and time.perf_counter() - t0 > timeout_s:
                proc.kill()
                raise RuntimeError(f"Kimera did not finish within {timeout_s:.0f} s (log: {log_path})")
        code = proc.wait()
    if code != 0:
        print("\n".join("  kimera | " + l for l in tail), file=sys.stderr)
        raise RuntimeError(f"Kimera stopped with exit code {code} (log: {log_path})")
    return time.perf_counter() - t0


def read_trajectory(log_dir: str):
    """traj_vio.csv (one row per keyframe: timestamp, position, quaternion
    wxyz of the body in the world, velocity, biases) -> timestamps [ns] (N,),
    positions (N,3), quaternions xyzw (N,4), all 16 value columns (N,16)."""
    path = Path(log_dir) / "traj_vio.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: Kimera wrote no trajectory")
    t_ns, rows = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tok = line.split(",")
            if len(tok) < 8:
                continue
            try:
                values = [float(v) for v in tok[1:17]]
                stamp = int(tok[0])
            except ValueError:
                continue
            if not np.isfinite(values[:7]).all():
                continue
            values += [float("nan")] * (16 - len(values))
            t_ns.append(stamp)
            rows.append(values)
    if not t_ns:
        raise ValueError(f"{path} holds no poses")
    t = np.asarray(t_ns, dtype=np.int64)
    v = np.asarray(rows, dtype=np.float64)
    order = np.argsort(t, kind="stable")
    t, v = t[order], v[order]
    keep = np.concatenate(([True], np.diff(t) > 0))
    t, v = t[keep], v[keep]
    quat = v[:, [4, 5, 6, 3]]
    quat = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    return t, v[:, 0:3], quat, v
