#!/usr/bin/env python3
"""Run AirSLAM with the DISK + LightGlue + MAGSAC++ front end on LaMAria
sequences and compare the trajectories with the ground truth.

    python lamaria/run_airslam.py R_01_easy --max-frames 1000
    python lamaria/run_airslam.py R_01_easy R_02_easy R_03_easy

Per sequence it
  1. writes the AirSLAM camera file from <sequence>/calibration.json,
  2. runs build/airslam_vo (scripts/setup_pod.sh builds it) on the ASL folder,
  3. converts the camera poses AirSLAM writes to IMU poses and evaluates them
     against <sequence>/gt/pose_gt.txt with the evaluation of Basalt-VIO-Kosha
     (ATE, APE rotation, RTE, RRE after SE(3) alignment).

Input:  <data-root>/<tag>/{cam0,cam1,imu0,calibration.json,gt/pose_gt.txt}
Output: <output-root>/<tag>/<run-name>/
    run.log                  everything AirSLAM printed
    camera.yaml, vo_config.yaml, run_config.json     what the run used
    trajectory_v0.txt        AirSLAM: keyframe poses (cam0 in the world, TUM)
    frame_trajectory.txt     AirSLAM: poses of all frames
    stage_times.txt          AirSLAM: time per stage and counters
    estimate.txt             all frames: timestamp[ns] tx ty tz qx qy qz qw, world from IMU
    estimate_keyframes.txt   the same for the keyframes
    metrics.csv              all frames against the ground truth
    metrics_keyframes.csv    keyframes against the ground truth
    trajectory_plot.png      estimate and ground truth
and <output-root>/summary_<run-name>.csv with one row per sequence.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

AIRSLAM_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AIRSLAM_ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from lamaria.calibration import LamariaCalibration, write_camera_yaml  # noqa: E402
from lamaria.evaluation import (  # noqa: E402
    EvaluationResult,
    Trajectory,
    evaluate,
    load_trajectory,
    write_metrics_csv,
)
from lamaria.plotting import plot_trajectories  # noqa: E402
from lamaria.pose_graph import load_loops, move_frames, optimize_keyframes  # noqa: E402

FRAME_LINE = re.compile(r"^i ====== (\d+)\s*$")
FRAME_TIME_LINE = re.compile(r"^One Frame Processing Time: (\d+) ms")
# printed for every frame by AirSLAM; kept in run.log only
QUIET_LINES = ("One Frame Processing Time", "insert keyframe, id")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("tags", nargs="*", default=["R_01_easy"],
                   help="sequence folders under --data-root (default: R_01_easy)")
    g = p.add_argument_group("paths")
    g.add_argument("--data-root", default="/workspace/prateeth/lamaria/data/training")
    g.add_argument("--pipeline-version", type=int, choices=[1, 2, 3], default=3,
                   help="1: DISK + LightGlue + MAGSAC++; 2: 1 with image preprocessing, dense stereo, "
                        "a bounded local map optimization and a speed limit; 3 (default): 2 with line "
                        "segments, MixVPR loop closures and gyroscope rotation for lost frames. "
                        "Selects the default of --config and of --output-root")
    g.add_argument("--no-loop-closing", action="store_true",
                   help="do not apply the loop closures of loop_closures.csv to the trajectory")
    g.add_argument("--output-root", default=None,
                   help="default: /workspace/prateeth/lamaria/airslam-out/version<n> "
                        "(version 1: .../airslam-out/disk_lightglue)")
    g.add_argument("--run-name", default=None,
                   help="folder name of this run (default: date and time)")
    g.add_argument("--binary", default=str(AIRSLAM_ROOT / "build" / "airslam_vo"))
    g.add_argument("--config", default=None,
                   help="AirSLAM odometry config (default: configs/visual_odometry/vo_lamaria_disk.yaml "
                        "for version 1, vo_lamaria_disk_v2.yaml for version 2)")
    g.add_argument("--dataset-path", default=None, help="ASL folder (single sequence)")
    g.add_argument("--calib", default=None, help="calibration.json (single sequence)")
    g.add_argument("--gt", default=None, help="ground-truth poses (single sequence)")
    g.add_argument("--gt-format", choices=["auto", "tum", "euroc"], default="auto")

    g = p.add_argument_group("run")
    g.add_argument("--max-frames", type=int, default=0,
                   help="process only the first N stereo images (0: all)")
    g.add_argument("--device", default=None, help="device of the networks, e.g. cuda:0 (default: auto)")
    g.add_argument("--no-imu", action="store_true", help="stereo visual odometry only")
    g.add_argument("--imu-noise", choices=["tuned", "datasheet"], default="tuned",
                   help="tuned: the noise model of Basalt-VIO-Kosha (default); "
                        "datasheet: the densities of calibration.json")
    g.add_argument("--imu-noise-scale", type=float, default=1.0)
    g.add_argument("--depth-lower", type=float, default=0.3, help="nearest stereo depth [m]")
    g.add_argument("--depth-upper", type=float, default=8.0, help="farthest stereo depth [m]")
    g.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override an entry of the odometry config, e.g. "
                        "--set frontend.max_keypoints=2048 --set keyframe.min_init_stereo_feature=15")
    g.add_argument("--evaluate-only", action="store_true",
                   help="do not run AirSLAM: evaluate the run folder given by --run-name again")

    g = p.add_argument_group("evaluation")
    g.add_argument("--align", choices=["se3", "sim3"], default="se3")
    g.add_argument("--gt-sensor", choices=["auto", "cam0", "imu"], default="auto",
                   help="sensor the ground-truth poses refer to")
    g.add_argument("--gt-max-gap-ms", type=float, default=200.0)
    g.add_argument("--relative-interval-s", type=float, default=1.0)
    g.add_argument("--min-tracked", type=float, default=0.0,
                   help="fail (exit code 1) if fewer than this fraction of the processed frames "
                        "was tracked against the map; used by the smoke test")
    args = p.parse_args()
    if args.config is None:
        name = ("vo_lamaria_disk.yaml" if args.pipeline_version == 1
                else f"vo_lamaria_disk_v{args.pipeline_version}.yaml")
        args.config = str(AIRSLAM_ROOT / "configs" / "visual_odometry" / name)
    if args.output_root is None:
        folder = "disk_lightglue" if args.pipeline_version == 1 else f"version{args.pipeline_version}"
        args.output_root = f"/workspace/prateeth/lamaria/airslam-out/{folder}"
    if (args.dataset_path or args.calib or args.gt) and len(args.tags) != 1:
        p.error("--dataset-path/--calib/--gt apply to a single sequence")
    if args.evaluate_only and not args.run_name:
        p.error("--evaluate-only needs --run-name")
    return args


# ------------------------------------------------------------------ inputs --


def find_asl_root(path: Path) -> Path:
    """Folder that holds cam0/: the sequence folder itself, or one or two
    levels below it (aria/, mav0/)."""
    if (path / "cam0").is_dir():
        return path
    hits = sorted(path.glob("*/cam0")) or sorted(path.glob("*/*/cam0"))
    if not hits:
        raise FileNotFoundError(f"no cam0 folder under {path}")
    return hits[0].parent


def set_by_path(config: dict, key: str, text: str) -> None:
    node = config
    parts = key.split(".")
    for part in parts[:-1]:
        if not isinstance(node.get(part), dict):
            raise KeyError(f"--set {key}: the config has no section {part!r}")
        node = node[part]
    if parts[-1] not in node:
        print(f"note: --set {key} adds an entry that the config file does not have")
    node[parts[-1]] = yaml.safe_load(text)


def write_vo_config(base: str, out_path: Path, width: int, height: int,
                    device: Optional[str], overrides: List[str]) -> dict:
    with open(base) as f:
        config = yaml.safe_load(f)
    config["point_matcher"]["image_width"] = int(width)
    config["point_matcher"]["image_height"] = int(height)
    if device:
        config.setdefault("frontend", {})["device"] = device
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        set_by_path(config, key.strip(), value.strip())
    with open(out_path, "w") as f:
        f.write(f"# {base} with the image size of the sequence and the --set options\n")
        yaml.safe_dump(config, f, sort_keys=False)
    return config


# --------------------------------------------------------------------- run --


def run_airslam(cmd: List[str], log_path: Path, num_frames_hint: int) -> int:
    """Run AirSLAM, write all of its output to the log and show a short
    version of it: progress every 100 frames instead of two lines per frame."""
    env = dict(os.environ)
    env.setdefault("AIRSLAM_PYTHON_DIR", str(AIRSLAM_ROOT / "python"))
    if sys.prefix != sys.base_prefix:
        env.setdefault("VIRTUAL_ENV", sys.prefix)  # the embedded interpreter uses its packages
    env["LD_LIBRARY_PATH"] = "/usr/local/lib:" + env.get("LD_LIBRARY_PATH", "")
    env.setdefault("PYTHONUNBUFFERED", "1")

    print("$ " + " ".join(cmd), flush=True)
    start = time.time()
    with open(log_path, "w") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                env=env, text=True, errors="replace", bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            m = FRAME_LINE.match(line)
            if m:
                i = int(m.group(1))
                if i > 0 and i % 100 == 0:
                    dt = time.time() - start
                    total = f"/{num_frames_hint}" if num_frames_hint > 0 else ""
                    print(f"  frame {i}{total}, {dt:.0f} s", flush=True)
                continue
            if any(q in line for q in QUIET_LINES):
                continue
            print("  | " + line.rstrip(), flush=True)
        code = proc.wait()
    print(f"AirSLAM finished with exit code {code} after {time.time() - start:.0f} s "
          f"(log: {log_path})", flush=True)
    return code


def read_counters(stage_times: Path) -> Dict[str, float]:
    """The counters at the end of stage_times.txt ("count n", then "name value")."""
    out: Dict[str, float] = {}
    if not stage_times.is_file():
        return out
    in_counts = False
    for line in stage_times.read_text().splitlines():
        tok = line.split()
        if tok[:2] == ["count", "n"]:
            in_counts = True
            continue
        if in_counts and len(tok) == 2:
            try:
                out[tok[0]] = float(tok[1])
            except ValueError:
                pass
    return out


def read_stage_ms(stage_times: Path) -> Dict[str, float]:
    """Mean milliseconds per stage."""
    out: Dict[str, float] = {}
    if not stage_times.is_file():
        return out
    for line in stage_times.read_text().splitlines()[1:]:
        tok = line.split()
        if tok[:2] == ["count", "n"]:
            break
        if len(tok) == 7:
            try:
                out[tok[0]] = float(tok[2])
            except ValueError:
                pass
    return out


# ------------------------------------------------------------------ timing --


def read_keyframe_times(path: Path) -> Dict[str, np.ndarray]:
    """keyframe_times.csv of AirSLAM -> one array per column."""
    if not path.is_file():
        return {}
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    return {k: np.asarray([float(r[k]) for r in rows]) for k in rows[0]}


def read_frame_times(log_path: Path) -> np.ndarray:
    """Milliseconds the main loop waited per image ("One Frame Processing
    Time" in run.log): the pace of the whole pipeline, since the image queue
    blocks when the threads behind it are busy."""
    if not log_path.is_file():
        return np.zeros(0)
    out = []
    with open(log_path, errors="replace") as f:
        for line in f:
            m = FRAME_TIME_LINE.match(line)
            if m:
                out.append(float(m.group(1)))
    return np.asarray(out)


def _quarters(values: np.ndarray) -> List[float]:
    """Mean of each quarter of a series."""
    if len(values) < 4:
        return [float(np.mean(values))] * 4 if len(values) else [float("nan")] * 4
    return [float(np.mean(part)) for part in np.array_split(values, 4)]


def analyse_timing(out_dir: Path, row: Dict[str, object]) -> None:
    """Does the cost per keyframe grow over the run? Prints the mean of each
    quarter of the run, writes timing_report.txt and timing_plot.png."""
    kf = read_keyframe_times(out_dir / "keyframe_times.csv")
    frame_ms = read_frame_times(out_dir / "run.log")
    if not kf:
        print("no keyframe_times.csv: the timing of the optimization is not analysed")
        return
    n = len(kf["frame_id"])
    lines = [f"local map optimization over the run ({n} keyframes), mean per quarter of the run:",
             f"  {'':24s} {'q1':>9s} {'q2':>9s} {'q3':>9s} {'q4':>9s} {'q4/q1':>7s}"]
    series = [
        ("insert keyframe [ms]", "insert_ms"), ("local map opt. [ms]", "local_map_ms"),
        ("  of it: solver [ms]", "solve_ms"), ("window keyframes", "window_frames"),
        ("fixed keyframes", "fixed_frames"), ("map points", "points"),
        ("mono observations", "mono_constraints"), ("stereo observations", "stereo_constraints"),
    ]
    for label, key in series:
        q = _quarters(kf[key])
        ratio = q[3] / q[0] if q[0] > 0 else float("nan")
        lines.append(f"  {label:24s} " + " ".join(f"{v:9.1f}" for v in q) + f" {ratio:7.2f}")
        if key in ("insert_ms", "solve_ms"):
            row[f"{key}_q1"] = round(q[0], 2)
            row[f"{key}_q4"] = round(q[3], 2)
    if len(frame_ms) >= 8:
        q = _quarters(frame_ms)
        ratio = q[3] / q[0] if q[0] > 0 else float("nan")
        lines.append(f"  {'per image, whole pipeline [ms]':24s}")
        lines.append(f"  {'':24s} " + " ".join(f"{v:9.1f}" for v in q) + f" {ratio:7.2f}")
        row["frame_ms_mean"] = round(float(np.mean(frame_ms)), 2)
        row["fps"] = round(1000.0 / max(float(np.mean(frame_ms)), 1e-6), 2)
        lines.append(f"  images per second over the run: {row['fps']}")
    span = kf["time"][-1] - kf["time"][0]
    if span > 0:
        lines.append(f"  keyframes per second of data: {(n - 1) / span:.2f}; "
                     f"IMU initialized from keyframe {int(np.argmax(kf['imu_initialized'] > 0)) if (kf['imu_initialized'] > 0).any() else -1}")
    report = "\n".join(lines)
    print(report)
    (out_dir / "timing_report.txt").write_text(report + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 1, figsize=(11, 10), dpi=130, facecolor="white")
        x = np.arange(n)
        axes[0].plot(x, kf["insert_ms"], lw=0.8, color="#257de0", label="insert keyframe")
        axes[0].plot(x, kf["solve_ms"], lw=0.8, color="#f47230", label="solver of the local map optimization")
        axes[0].set_ylabel("ms per keyframe")
        axes[0].legend(frameon=False)
        axes[1].plot(x, kf["mono_constraints"] + kf["stereo_constraints"], lw=0.8, color="#257de0",
                     label="observations")
        axes[1].plot(x, kf["points"], lw=0.8, color="#f47230", label="map points")
        axes[1].set_ylabel("size of the optimization")
        twin = axes[1].twinx()
        twin.plot(x, kf["fixed_frames"], lw=0.8, color="#666666", label="fixed keyframes")
        twin.set_ylabel("fixed keyframes", color="#666666")
        axes[1].legend(frameon=False, loc="upper left")
        axes[1].set_xlabel("keyframe")
        if len(frame_ms) > 0:
            k = max(1, len(frame_ms) // 200)
            smooth = np.convolve(frame_ms, np.ones(k) / k, mode="valid")
            axes[2].plot(np.arange(len(smooth)), smooth, lw=0.8, color="#257de0")
        axes[2].set_ylabel("ms per image (whole pipeline)")
        axes[2].set_xlabel("image")
        for ax in axes:
            ax.grid(True, color="#e6e6e6", lw=0.8)
        fig.suptitle("Cost over the run", x=0.02, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(out_dir / "timing_plot.png")
        plt.close(fig)
    except Exception as exc:  # the plot is optional
        print(f"timing_plot.png was not written: {exc}")


# -------------------------------------------------------------- evaluation --


def camera_to_imu(traj: Trajectory, T_imu_cam: np.ndarray) -> Trajectory:
    """world-from-camera poses -> world-from-IMU poses."""
    T_cam_imu = np.linalg.inv(T_imu_cam)
    R = Rotation.from_quat(traj.quat).as_matrix()
    pos = traj.pos + R @ T_cam_imu[:3, 3]
    quat = Rotation.from_matrix(R @ T_cam_imu[:3, :3]).as_quat()
    return Trajectory(traj.t_ns, pos, quat)


def write_estimate(traj: Trajectory, path: Path) -> None:
    with open(path, "w") as f:
        f.write("# timestamp[ns] tx ty tz qx qy qz qw (world from IMU)\n")
        for t, p, q in zip(traj.t_ns, traj.pos, traj.quat):
            f.write(f"{int(t)} " + " ".join(f"{v:.9f}" for v in (*p, *q)) + "\n")


def load_airslam_trajectory(path: Path) -> Optional[Trajectory]:
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        traj = load_trajectory(str(path), "tum")
    except ValueError:
        return None
    keep = np.isfinite(traj.pos).all(axis=1) & np.isfinite(traj.quat).all(axis=1)
    keep &= np.concatenate(([True], np.diff(traj.t_ns) > 0))
    return Trajectory(traj.t_ns[keep], traj.pos[keep], traj.quat[keep])


def evaluate_auto(est: Trajectory, gt: Trajectory, T_imu_cam0: np.ndarray, args,
                  gt_sensor: str, max_gap_ns: int):
    def run(sensor: str) -> EvaluationResult:
        return evaluate(
            est, gt,
            T_body_sensor=T_imu_cam0 if sensor == "cam0" else None,
            align=args.align, max_gap_ns=max_gap_ns, delta_s=args.relative_interval_s,
        )

    if gt_sensor == "auto":
        # cam0 and the IMU differ by a large fixed rotation, so the wrong
        # choice shows up as a constant orientation error of that size.
        trials = {s: run(s) for s in ("cam0", "imu")}
        gt_sensor = min(trials, key=lambda s: trials[s].metrics["APE_rotation"]["median"])
        result = trials[gt_sensor]
        print("GT frame auto-detected: " + gt_sensor + " (median rotation error "
              + ", ".join(f"{s}: {r.metrics['APE_rotation']['median']:.1f} deg"
                          for s, r in trials.items()) + ")")
    else:
        result = run(gt_sensor)
    result.info["gt_sensor"] = gt_sensor
    return result, gt_sensor


def print_metrics(title: str, result: EvaluationResult, align: str) -> None:
    print(title)
    for name, s in result.metrics.items():
        print(f"  {name:13s} [{result.units[name]:3s}] rmse {s['rmse']:.4f}  "
              f"mean {s['mean']:.4f}  median {s['median']:.4f}  max {s['max']:.4f}")
    print(f"  alignment: {align}, scale {result.scale:.4f}, "
          f"{result.num_matched} GT poses evaluated")


def process_sequence(args: argparse.Namespace, tag: str, run_name: str) -> Dict[str, object]:
    seq = Path(args.data_root) / tag
    dataset_path = find_asl_root(Path(args.dataset_path) if args.dataset_path else seq)
    calib_path = Path(args.calib) if args.calib else seq / "calibration.json"
    if not calib_path.is_file() and (dataset_path / "calibration.json").is_file():
        calib_path = dataset_path / "calibration.json"
    gt_path = Path(args.gt) if args.gt else seq / "gt" / "pose_gt.txt"
    if not calib_path.is_file():
        raise FileNotFoundError(f"calibration {calib_path} does not exist")
    out_dir = Path(args.output_root) / tag / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    row: Dict[str, object] = {"sequence": tag, "run": run_name, "output": str(out_dir),
                              "pipeline_version": args.pipeline_version}
    print(f"\n=== {tag}\ndata: {dataset_path}\noutput folder: {out_dir}", flush=True)

    # --- calibration and configs -------------------------------------------
    calib = LamariaCalibration(str(calib_path))
    if calib.missing_noise:
        print(f"WARNING: {calib_path} has no {calib.missing_noise}; using generic defaults")
    noise = calib.imu_noise(args.imu_noise, args.imu_noise_scale)
    print(f"cameras: {calib.resolution[0][0]} x {calib.resolution[0][1]} and "
          f"{calib.resolution[1][0]} x {calib.resolution[1][1]}, baseline {calib.baseline:.4f} m, "
          f"{calib.axis_angle_deg:.1f} deg between the optical axes")
    print(f"IMU noise model ({args.imu_noise}, x{args.imu_noise_scale:g}): accelerometer "
          f"{noise['accelerometer_noise_density']:.2e}, gyroscope {noise['gyroscope_noise_density']:.2e}, "
          f"bias random walks {noise['accelerometer_random_walk']:.2e} / "
          f"{noise['gyroscope_random_walk']:.2e}" + (" (IMU not used)" if args.no_imu else ""))

    if not args.evaluate_only:
        camera_yaml = out_dir / "camera.yaml"
        write_camera_yaml(calib, str(camera_yaml), use_imu=not args.no_imu,
                          imu_noise=args.imu_noise, imu_noise_scale=args.imu_noise_scale,
                          depth_lower=args.depth_lower, depth_upper=args.depth_upper)
        vo_yaml = out_dir / "vo_config.yaml"
        write_vo_config(args.config, vo_yaml, calib.resolution[0][0], calib.resolution[0][1],
                        args.device, args.overrides)
        with open(out_dir / "run_config.json", "w") as f:
            json.dump({"command": " ".join(sys.argv), **{k: v for k, v in sorted(vars(args).items())}},
                      f, indent=2, default=str)

        num_images = len(list((dataset_path / "cam0" / "data").glob("*")))
        hint = min(num_images, args.max_frames) if args.max_frames > 0 else num_images
        cmd = [args.binary, "--config", str(vo_yaml), "--camera", str(camera_yaml),
               "--dataroot", str(dataset_path), "--saving_dir", str(out_dir),
               "--model_dir", str(AIRSLAM_ROOT / "output"), "--max_frames", str(args.max_frames)]
        start = time.time()
        code = run_airslam(cmd, out_dir / "run.log", hint)
        row["wall_time_s"] = round(time.time() - start, 1)
        row["exit_code"] = code
        if code != 0:
            raise RuntimeError(f"airslam_vo stopped with exit code {code}; see {out_dir / 'run.log'}")

    # --- what AirSLAM did ----------------------------------------------------
    counters = read_counters(out_dir / "stage_times.txt")
    stage_ms = read_stage_ms(out_dir / "stage_times.txt")
    tracked = counters.get("frames_tracked", 0.0)
    weak = counters.get("frames_weak", 0.0)
    lost = counters.get("frames_lost", 0.0)
    after_init = tracked + weak + lost
    tracked_fraction = (tracked + weak) / after_init if after_init > 0 else 0.0
    row.update({"frames_tracked": int(tracked + weak), "frames_lost": int(lost),
                "tracked_fraction": round(tracked_fraction, 4)})
    print(f"frames after the initialization: {int(after_init)}, tracked against the map "
          f"{int(tracked + weak)} ({100 * tracked_fraction:.1f} %), of them weakly {int(weak)}, "
          f"lost {int(lost)}")
    if counters.get("init_stereo_points"):
        print(f"stereo points at the initialization: {int(counters['init_stereo_points'])}")
    if counters.get("keyframe_candidates"):
        mean_stereo = counters.get("keyframe_candidate_stereo_points", 0.0) / counters["keyframe_candidates"]
        row["stereo_points_per_keyframe"] = round(mean_stereo, 1)
        print(f"stereo points per keyframe candidate: {mean_stereo:.1f} (mean)")
    if counters.get("dense_stereo_points") is not None and counters.get("keyframe_candidates"):
        print(f"  of them from dense stereo: "
              f"{counters['dense_stereo_points'] / counters['keyframe_candidates']:.1f} (mean)")
    if counters.get("lines_detected") is not None and counters.get("keyframe_candidates"):
        print(f"line segments per keyframe candidate: "
              f"{counters['lines_detected'] / counters['keyframe_candidates']:.1f} (mean)")
    for name in sorted(counters):
        if name.startswith("lost_pose_"):
            print(f"  lost frames with a pose from {name[len('lost_pose_'):]}: {int(counters[name])}")
    if counters.get("gyro_rotation_frames"):
        print(f"  lost frames turned with the gyroscope: {int(counters['gyro_rotation_frames'])}")
    if counters.get("speed_limit_frames"):
        row["speed_limit_frames"] = int(counters["speed_limit_frames"])
        print(f"frames whose pose was rejected by the speed limit: {int(counters['speed_limit_frames'])}")
    analyse_timing(out_dir, row)
    if stage_ms:
        normal = stage_ms.get("feature.frame_total.normal", float("nan"))
        key = stage_ms.get("feature.frame_total.keyframe", float("nan"))
        print(f"front end per frame: {normal:.0f} ms (frame), {key:.0f} ms (keyframe, with stereo)")

    frames = load_airslam_trajectory(out_dir / "frame_trajectory.txt")
    keyframes = load_airslam_trajectory(out_dir / "trajectory_v0.txt")
    if frames is None or len(frames) < 3:
        raise RuntimeError(
            "AirSLAM wrote no frame poses: the map was never initialized. Look for "
            f"'Not enough stereo points to initialize' in {out_dir / 'run.log'} and lower "
            "--set keyframe.min_init_stereo_feature=<n>")
    T_imu_cam0 = calib.T_imu_cam[0]
    frames_cam, keyframes_cam = frames, keyframes
    frames = camera_to_imu(frames, T_imu_cam0)
    write_estimate(frames, out_dir / "estimate.txt")
    row.update({"poses": len(frames), "keyframes": len(keyframes) if keyframes is not None else 0})
    duration = (frames.t_ns[-1] - frames.t_ns[0]) / 1e9
    path_length = float(np.linalg.norm(np.diff(frames.pos, axis=0), axis=1).sum())
    print(f"estimate: {len(frames)} poses over {duration:.1f} s, path length {path_length:.1f} m, "
          f"{row['keyframes']} keyframes")
    if keyframes is not None and len(keyframes) >= 3:
        keyframes = camera_to_imu(keyframes, T_imu_cam0)
        write_estimate(keyframes, out_dir / "estimate_keyframes.txt")

    # --- evaluation against ground truth --------------------------------------
    if not gt_path.is_file():
        print(f"no ground truth at {gt_path}: skipping metrics.csv and trajectory_plot.png")
    else:
        gt = load_trajectory(str(gt_path), args.gt_format)
        result, gt_sensor = evaluate_auto(frames, gt, T_imu_cam0, args, args.gt_sensor,
                                          int(args.gt_max_gap_ms * 1e6))
        write_metrics_csv(result, str(out_dir / "metrics.csv"))
        print_metrics("all frames against the ground truth:", result, args.align)
        ate, rot = result.metrics["ATE"], result.metrics["APE_rotation"]
        rte, rre = result.metrics["RTE"], result.metrics["RRE"]
        row.update({
            "ate_rmse_m": round(ate["rmse"], 4), "ate_median_m": round(ate["median"], 4),
            "ape_rot_rmse_deg": round(rot["rmse"], 4), "rte_rmse_m": round(rte["rmse"], 4),
            "rre_rmse_deg": round(rre["rmse"], 4), "gt_poses_evaluated": result.num_matched,
            "gt_sensor": gt_sensor, "alignment": args.align, "scale": round(result.scale, 5),
        })
        gt_in_span = gt.pos[(gt.t_ns >= frames.t_ns[0]) & (gt.t_ns <= frames.t_ns[-1])]
        if len(gt_in_span) > 1:
            gt_length = float(np.linalg.norm(np.diff(gt_in_span, axis=0), axis=1).sum())
            row["gt_path_length_m"] = round(gt_length, 2)
            if gt_length > 0:
                row["ate_rmse_percent_of_path"] = round(100 * ate["rmse"] / gt_length, 3)
                print(f"  ground-truth path length in this time span: {gt_length:.1f} m "
                      f"(ATE rmse = {100 * ate['rmse'] / gt_length:.2f} % of it)")

        lo, hi = max(frames.t_ns[0], gt.t_ns[0]), min(frames.t_ns[-1], gt.t_ns[-1])
        e_sel = (result.est_t_ns >= lo) & (result.est_t_ns <= hi)
        g_sel = (gt.t_ns >= lo) & (gt.t_ns <= hi)
        plot_trajectories(
            str(out_dir / "trajectory_plot.png"),
            result.est_aligned[e_sel],
            gt.pos[g_sel],
            title=(f"AirSLAM (DISK + LightGlue + MAGSAC++) vs ground truth, {tag} "
                   f"({args.align} aligned)  -  ATE rmse {ate['rmse']:.3f} m, "
                   f"median {ate['median']:.3f} m"),
        )

        # Keyframes: compared with the GT poses at their own times (the GT of
        # LaMAria has a pose for every image), so nothing is interpolated.
        if keyframes is not None and len(keyframes) >= 3:
            right = np.clip(np.searchsorted(gt.t_ns, keyframes.t_ns), 0, len(gt) - 1)
            left = np.clip(right - 1, 0, len(gt) - 1)
            index = np.where(np.abs(gt.t_ns[left] - keyframes.t_ns)
                             < np.abs(gt.t_ns[right] - keyframes.t_ns), left, right)
            same = np.abs(gt.t_ns[index] - keyframes.t_ns) <= 1_000_000
            if same.sum() >= 3:
                picked = np.unique(index[same])
                gt_kf = Trajectory(gt.t_ns[picked], gt.pos[picked], gt.quat[picked])
                try:
                    kf_result, _ = evaluate_auto(keyframes, gt_kf, T_imu_cam0, args, gt_sensor,
                                                 max_gap_ns=int(3600e9))
                    write_metrics_csv(kf_result, str(out_dir / "metrics_keyframes.csv"))
                    print_metrics("keyframes against the ground truth:", kf_result, args.align)
                    row["ate_rmse_keyframes_m"] = round(kf_result.metrics["ATE"]["rmse"], 4)
                except ValueError as exc:
                    print(f"keyframes are not evaluated: {exc}")
            else:
                print("keyframes are not evaluated: the ground truth has no poses at their times")

    # --- loop closing after the run (version 3) ---------------------------------
    loops = load_loops(str(out_dir / "loop_closures.csv"))
    if (out_dir / "loop_closures.csv").is_file():
        row["loop_closures"] = len(loops)
        if counters.get("loop_candidates") is not None:
            print(f"loop detection: {int(counters['loop_candidates'])} MixVPR candidates, "
                  f"{len(loops)} verified loop closures")
        if loops:
            drift = np.array([lp.drift for lp in loops])
            print(f"  drift at the loop closures: median {np.median(drift):.2f} m, max {drift.max():.2f} m")
    if loops and not args.no_loop_closing and keyframes_cam is not None and len(keyframes_cam) >= 3:
        try:
            start = time.time()
            kf_closed, used = optimize_keyframes(keyframes_cam, loops)
            if kf_closed is None:
                print("  no loop closure connects two keyframes of the final map: trajectory unchanged")
            else:
                closed = camera_to_imu(move_frames(frames_cam, keyframes_cam, kf_closed), T_imu_cam0)
                write_estimate(closed, out_dir / "estimate_loop_closed.txt")
                moved = np.linalg.norm(closed.pos - frames.pos, axis=1)
                print(f"  pose graph with {used} loop closures ({time.time() - start:.1f} s): "
                      f"poses moved by {np.median(moved):.2f} m (median), {moved.max():.2f} m (max)")
                row["loop_closures_used"] = used
                if gt_path.is_file():
                    gt = load_trajectory(str(gt_path), args.gt_format)
                    lc_result, _ = evaluate_auto(closed, gt, T_imu_cam0, args, str(row.get("gt_sensor", "auto")),
                                                 int(args.gt_max_gap_ms * 1e6))
                    write_metrics_csv(lc_result, str(out_dir / "metrics_loop_closed.csv"))
                    print_metrics("all frames after loop closing against the ground truth:", lc_result, args.align)
                    lc_ate = lc_result.metrics["ATE"]
                    row["ate_rmse_loop_closed_m"] = round(lc_ate["rmse"], 4)
                    row["ape_rot_rmse_loop_closed_deg"] = round(lc_result.metrics["APE_rotation"]["rmse"], 4)
                    lo, hi = max(closed.t_ns[0], gt.t_ns[0]), min(closed.t_ns[-1], gt.t_ns[-1])
                    plot_trajectories(
                        str(out_dir / "trajectory_plot_loop_closed.png"),
                        lc_result.est_aligned[(lc_result.est_t_ns >= lo) & (lc_result.est_t_ns <= hi)],
                        gt.pos[(gt.t_ns >= lo) & (gt.t_ns <= hi)],
                        title=(f"AirSLAM after loop closing vs ground truth, {tag} ({args.align} aligned)  -  "
                               f"ATE rmse {lc_ate['rmse']:.3f} m, median {lc_ate['median']:.3f} m"),
                    )
        except Exception as exc:  # the odometry result above stays valid
            print(f"  loop closing failed, the trajectory without it stays the result: {exc}")

    if tracked_fraction < args.min_tracked:
        raise RuntimeError(
            f"only {100 * tracked_fraction:.1f} % of the frames were tracked against the map "
            f"(--min-tracked {args.min_tracked:g})")
    return row


def main() -> int:
    args = parse_args()
    run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    if not args.evaluate_only and not Path(args.binary).is_file():
        print(f"{args.binary} does not exist. Build it with:  bash {AIRSLAM_ROOT}/scripts/setup_pod.sh",
              file=sys.stderr)
        return 1

    rows: List[Dict[str, object]] = []
    failed: List[str] = []
    for tag in args.tags:
        try:
            rows.append(process_sequence(args, tag, run_name))
        except Exception as exc:  # one sequence failing does not stop the others
            print(f"\nFAILED {tag}: {exc}", file=sys.stderr, flush=True)
            failed.append(tag)
            rows.append({"sequence": tag, "run": run_name, "error": str(exc)})

    columns: List[str] = []
    for row in rows:
        columns += [k for k in row if k not in columns]
    summary = Path(args.output_root) / f"summary_{run_name}.csv"
    summary.parent.mkdir(parents=True, exist_ok=True)
    with open(summary, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n=== summary ({summary})")
    print(f"{'sequence':14s} {'poses':>6s} {'tracked':>8s} {'ATE rmse':>9s} {'ATE med':>8s} "
          f"{'rot rmse':>9s} {'RTE rmse':>9s} {'RRE rmse':>9s} {'loops':>6s} {'ATE closed':>11s}")

    def cell(row, key, fmt):
        value = row.get(key)
        return format(value, fmt) if isinstance(value, (int, float)) and not (
            isinstance(value, float) and math.isnan(value)) else "-"

    for row in rows:
        if "error" in row:
            print(f"{str(row['sequence']):14s} FAILED: {row['error']}")
            continue
        print(f"{str(row['sequence']):14s} {cell(row, 'poses', 'd'):>6s} "
              f"{cell(row, 'tracked_fraction', '.3f'):>8s} {cell(row, 'ate_rmse_m', '.3f'):>8s}m "
              f"{cell(row, 'ate_median_m', '.3f'):>7s}m {cell(row, 'ape_rot_rmse_deg', '.2f'):>8s}d "
              f"{cell(row, 'rte_rmse_m', '.3f'):>8s}m {cell(row, 'rre_rmse_deg', '.2f'):>8s}d "
              f"{cell(row, 'loop_closures', 'd'):>6s} {cell(row, 'ate_rmse_loop_closed_m', '.3f'):>10s}m")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
