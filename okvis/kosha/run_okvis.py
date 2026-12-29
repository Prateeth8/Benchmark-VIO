#!/usr/bin/env python3
"""OKVIS with the Kosha front end (DISK + LightGlue + MAGSAC++) on a stereo +
IMU sequence (LaMAria ASL folder), compared with ground truth.

    python run_okvis.py R_01_easy                     one sequence
    python run_okvis.py R_01_easy --max-frames 1000   the first 1000 frames
    python run_okvis.py R_01_easy R_02_easy R_03_easy several sequences
    python run_okvis.py all                           every sequence in --data-root

    reads   <data-root>/<tag>/{cam0,cam1,imu0,calibration.json,gt/pose_gt.txt}
    writes  <output-root>/<tag>/<run-name>/   (run-name: date_time unless given)

Explicit paths instead of a tag:
    python run_okvis.py --dataset-path <dir with cam0,cam1,imu0> \
        --calib <calibration.json> --gt <pose file> --output <dir>

Options may be written with '-' or '_' (--max-frames or --max_frames).

Stages:
  1. front end (GPU): DISK keypoints, LightGlue matches, MAGSAC++ verification
     -> tracks.bin (track id -> pixel, per camera and frame). Kept under
     <output-root>/<tag>/_tracks/ and reused by later runs with the same
     front-end options.
  2. okvis_app_kosha (CPU): OKVIS on the tracks and the IMU samples.
  3. evaluation against the ground truth, as in Basalt-VIO-Kosha.

Outputs:
    estimate.txt          timestamp[ns] tx ty tz qx qy qz qw (world from IMU)
    trajectory_tum.txt    the same poses, timestamps in seconds
    states.csv            pose, velocity, gyro and accelerometer biases
    metrics.csv           ATE, APE rotation, RTE, RRE (rmse/mean/median/...)
    trajectory_plot.png   x-z, y-z, x-y and 3D: estimate vs ground truth
    frames.csv            per frame: counts of the front end
    frontend_summary.json medians of those counts, front-end speed
    okvis_config.yaml     the configuration OKVIS ran with
    okvis.log             everything OKVIS printed
    run_config.json       the options of this run
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from kosha_okvis import tracks_io
from kosha_okvis.calibration import load_imu_noise, load_rig, write_okvis_config
from kosha_okvis.dataset import EurocDataset
from kosha_okvis.evaluation import Trajectory, evaluate, load_trajectory, write_metrics_csv

HERE = Path(__file__).resolve().parent
# RunPod layout (as Basalt-VIO-Kosha)
DEFAULT_DATA_ROOT = "/workspace/prateeth/lamaria/data/training"
DEFAULT_OUTPUT_ROOT = "/workspace/prateeth/lamaria/benchmark-vio-out/okvis"
DEFAULT_BINARY = HERE.parent / "build" / "okvis_app_kosha"

FRAME_COLUMNS = ["t_ns", "detected", "matched", "tracked", "klt", "new", "track_age",
                 "cam0_tracks", "stereo"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="OKVIS with the DISK + LightGlue + MAGSAC++ front end of Basalt-VIO-Kosha")
    p.add_argument("tags", nargs="*", metavar="TAG",
                   help="sequence name(s) under --data-root, e.g. R_01_easy; 'all' runs "
                        "every sequence found there")

    g = p.add_argument_group("paths")
    g.add_argument("--data-root", default=os.environ.get("DATA_ROOT", DEFAULT_DATA_ROOT))
    g.add_argument("--output-root", default=os.environ.get("OUTPUT_ROOT", DEFAULT_OUTPUT_ROOT))
    g.add_argument("--run-name", default=None,
                   help="folder of this run under <output-root>/<tag>/ (default: date and time)")
    g.add_argument("--dataset-path", default=None, help="ASL folder (instead of a tag)")
    g.add_argument("--calib", default=None,
                   help="LaMAria pinhole calibration or Basalt calibration JSON "
                        "(default: <data-root>/<tag>/calibration.json)")
    g.add_argument("--gt", default=None,
                   help="ground-truth trajectory (default: <data-root>/<tag>/gt/pose_gt.txt)")
    g.add_argument("--output", default=None, help="result folder (instead of output-root/tag/run-name)")
    g.add_argument("--okvis-bin", default=os.environ.get("OKVIS_BIN", str(DEFAULT_BINARY)),
                   help="okvis_app_kosha built by scripts/setup_pod.sh")
    g.add_argument("--tracks", default=None,
                   help="use this tracks.bin instead of running the front end")
    g.add_argument("--tracks-dir", default=None,
                   help="where the tracks are kept (default: <output-root>/<tag>/_tracks)")

    g = p.add_argument_group("run")
    g.add_argument("--max-frames", type=int, default=0, help="0 = all frames")
    g.add_argument("--prepare-only", action="store_true", help="stop after the front end")
    g.add_argument("--recompute-tracks", action="store_true",
                   help="run the front end even if matching tracks exist")
    g.add_argument("--device", default=None, help="cuda / cuda:0 / cpu (default: auto)")
    g.add_argument("--io-workers", type=int, default=16,
                   help="threads that read images ahead (network volumes are slow file by file)")

    g = p.add_argument_group("front end (DISK + LightGlue + MAGSAC++)")
    g.add_argument("--max-detections", type=int, default=1024, help="DISK keypoints per image")
    g.add_argument("--grid-size", type=int, default=40,
                   help="new tracks start only in empty cells of this size [px]")
    g.add_argument("--magsac-px", type=float, default=1.5, help="MAGSAC++ threshold [px]")
    g.add_argument("--no-klt", action="store_true",
                   help="do not continue unmatched tracks with optical flow")
    g.add_argument("--no-stereo", action="store_true",
                   help="no cam1 observations (the tracks of cam0 only)")
    g.add_argument("--keypoint-sigma", type=float, default=1.0,
                   help="standard deviation OKVIS gives a keypoint measurement [px]")

    g = p.add_argument_group("OKVIS")
    g.add_argument("--imu-noise", choices=["tuned", "okvis", "datasheet"], default="tuned",
                   help="tuned: the model Basalt-VIO-Kosha uses; okvis: the values of the "
                        "configuration files OKVIS ships; datasheet: the calibration file")
    g.add_argument("--imu-noise-scale", type=float, default=1.0)
    g.add_argument("--num-keyframes", type=int, default=5, help="keyframes in the window")
    g.add_argument("--num-imu-frames", type=int, default=3, help="most recent frames in the window")
    g.add_argument("--max-iterations", type=int, default=10, help="optimisation iterations per frame")
    g.add_argument("--gate", action="store_true",
                   help="keep OKVIS's chi-square gate on the predicted projection when a "
                        "track is added to an existing landmark (default: the track id is trusted)")

    g = p.add_argument_group("evaluation")
    g.add_argument("--gt-format", choices=["auto", "tum", "euroc"], default="auto")
    g.add_argument("--gt-sensor", choices=["auto", "cam0", "imu"], default="auto",
                   help="sensor the GT poses refer to; auto picks the one whose "
                        "orientation agrees with the estimate")
    g.add_argument("--align", choices=["se3", "sim3"], default="se3")
    g.add_argument("--gt-max-gap-ms", type=float, default=200.0)
    g.add_argument("--relative-interval-s", type=float, default=1.0)
    return p.parse_args([_normalize(a) for a in sys.argv[1:]])


def _normalize(arg: str) -> str:
    """--max_frames and --max-frames are the same option."""
    if not arg.startswith("--") or " " in arg:
        return arg
    name, sep, value = arg.partition("=")
    return name.replace("_", "-") + sep + value


# ---------------------------------------------------------------- front end --

def _to_gray_tensor(img, device):
    """uint8 / uint16 / float image (H,W) or (H,W,3) -> (1,1,H,W) in [0,1]."""
    import cv2
    import torch

    a = np.asarray(img)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[:, :, 0]
    elif a.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if a.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        a = cv2.cvtColor(a, code)
    if a.dtype == np.uint16:
        scale = 65535.0
    elif np.issubdtype(a.dtype, np.integer):
        scale = 255.0
    else:
        scale = 1.0
    t = torch.from_numpy(a.astype(np.float32) / scale).to(device)
    return t[None, None]


def frontend_config(args):
    from kosha_okvis.frontend import FrontendConfig

    return FrontendConfig(
        max_detections=args.max_detections,
        grid_size=args.grid_size,
        magsac_px_threshold=args.magsac_px,
        klt_fallback=not args.no_klt,
        stereo=not args.no_stereo,
    )


def tracks_key(args, dataset: EurocDataset, rig) -> str:
    """Identifies the tracks of one sequence and one set of front-end options."""
    text = json.dumps(
        {
            "dataset": str(dataset.root.resolve()),
            "frontend": dataclasses.asdict(frontend_config(args)),
            "sigma": args.keypoint_sigma,
            "K": [k.tolist() for k in rig.K],
            "T": [T.round(9).tolist() for T in rig.T_imu_cam],
        },
        sort_keys=True,
    )
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def compute_tracks(args, dataset: EurocDataset, rig, num_frames: int, out_dir: Path) -> dict:
    """Stage 1. Writes tracks.bin, frames.csv and summary.json into out_dir."""
    import torch
    from tqdm import tqdm

    from kosha_okvis.frontend import LearnedFrontend

    torch.manual_seed(0)  # repeatable runs (MAGSAC++ is seeded per call)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type != "cuda":
        print("WARNING: no GPU is used; DISK and LightGlue are slow on the CPU")
    frontend = LearnedFrontend(rig, frontend_config(args), device)

    out_dir.mkdir(parents=True, exist_ok=True)
    partial = out_dir / "tracks.bin.partial"
    rows = []
    t0 = time.perf_counter()
    with tracks_io.TracksWriter(str(partial), rig.num_cams, args.keypoint_sigma) as writer:
        frames = dataset.iter_images(range(num_frames), workers=args.io_workers)
        for i, images in tqdm(frames, total=num_frames, desc="front end", unit="frame",
                              mininterval=5.0):
            if not args.no_stereo and len(images) < 2:
                raise RuntimeError("the dataset has no cam1 images; use --no-stereo")
            t_ns = int(dataset.image_t_ns[i])
            tensors = [_to_gray_tensor(img, device) for img in images[:rig.num_cams]]
            obs = frontend.process(tensors)
            ids = list(obs.ids) + [np.zeros(0, np.int64)] * (rig.num_cams - len(obs.ids))
            pts = list(obs.points) + [np.zeros((0, 2))] * (rig.num_cams - len(obs.points))
            writer.add(t_ns, ids, pts)
            rows.append([t_ns, obs.num_detected, obs.num_matched, obs.num_tracked, obs.num_klt,
                         obs.num_new, f"{obs.track_age:.1f}", len(obs.ids[0]), obs.num_stereo])
    seconds = time.perf_counter() - t0
    os.replace(partial, out_dir / "tracks.bin")

    with open(out_dir / "frames.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FRAME_COLUMNS)
        w.writerows(rows)

    def median(col: str, skip_first: bool = True) -> float:
        k = FRAME_COLUMNS.index(col)
        vals = [float(r[k]) for r in (rows[1:] if skip_first else rows)]
        vals = [v for v in vals if np.isfinite(v)]
        return float(np.median(vals)) if vals else float("nan")

    summary = {
        "frames": len(rows),
        "frontend_seconds": seconds,
        "frontend_fps": len(rows) / max(seconds, 1e-9),
        "device": str(device),
        "detected_median": median("detected", False),
        "matched_median": median("matched"),
        "tracked_median": median("tracked"),
        "klt_median": median("klt"),
        "new_median": median("new"),
        "track_age_median": median("track_age"),
        "cam0_tracks_median": median("cam0_tracks", False),
        "stereo_median": median("stereo", False),
        "tracks_total": int(frontend._next_id),
        "stage_seconds": {k: round(v, 2) for k, v in frontend.timings.items()},
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def get_tracks(args, dataset: EurocDataset, rig, num_frames: int, out_dir: Path):
    """Returns (path of tracks.bin, summary dict). Reuses stored tracks when
    they were made with the same options and hold enough frames."""
    if args.tracks:
        num_cams, frames, _ = tracks_io.read_header(args.tracks)
        if num_cams != rig.num_cams or frames < num_frames:
            raise SystemExit(f"--tracks {args.tracks}: {num_cams} cameras, {frames} frames; "
                             f"needed {rig.num_cams} cameras, {num_frames} frames")
        return Path(args.tracks), {"frames": frames, "source": str(args.tracks)}

    base = Path(args.tracks_dir) if args.tracks_dir else out_dir.parent / "_tracks"
    store = base / tracks_key(args, dataset, rig)
    path = store / "tracks.bin"
    if path.is_file() and (store / "summary.json").is_file() and not args.recompute_tracks:
        _, frames, _ = tracks_io.read_header(str(path))
        if frames >= num_frames:
            print(f"front end: reusing {path} ({frames} frames)")
            with open(store / "summary.json") as f:
                return path, json.load(f)
        print(f"front end: {path} holds {frames} frames only; computing {num_frames}")
    summary = compute_tracks(args, dataset, rig, num_frames, store)
    return path, summary


def print_frontend(summary: dict) -> None:
    if "tracked_median" not in summary:
        return
    print(f"front end: {summary['frames']} frames in {summary['frontend_seconds']:.1f} s "
          f"({summary['frontend_fps']:.1f} fps, {summary['device']})")
    print(f"tracks per frame (median): {summary['cam0_tracks_median']:.0f} in cam0 "
          f"({summary['tracked_median']:.0f} continued, of those {summary['klt_median']:.0f} "
          f"by optical flow; {summary['new_median']:.0f} new), "
          f"{summary['stereo_median']:.0f} also in cam1; "
          f"median track age {summary['track_age_median']:.0f} frames; "
          f"{summary['tracks_total']} tracks in total")


# -------------------------------------------------------------------- OKVIS --

def run_okvis(cmd, log_path: Path, env: dict) -> float:
    """Runs okvis_app_kosha; its output goes to log_path, the lines that
    matter are echoed."""
    print("running: " + " ".join(shlex.quote(c) for c in cmd))
    echo = ("okvis:", "external tracks:", "Initialized", "ERROR", "FATAL", "Exception",
            "terminate", "what():")
    warnings = 0
    t0 = time.perf_counter()
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                env=env, text=True, errors="replace")
        for line in proc.stdout:
            log.write(line)
            if any(k in line for k in echo):
                print("  " + line.rstrip())
            elif "WARNING" in line or line.startswith("W"):
                warnings += 1
        code = proc.wait()
    seconds = time.perf_counter() - t0
    if warnings:
        print(f"  ({warnings} warning lines in {log_path})")
    if code != 0:
        tail = open(log_path, errors="replace").read().splitlines()[-15:]
        print("  last lines of the log:\n    " + "\n    ".join(tail))
        raise RuntimeError(f"okvis_app_kosha stopped with exit code {code} (log: {log_path})")
    return seconds


def read_states(path: Path):
    """states.csv -> timestamps [ns] (N,), positions (N,3), quaternions xyzw
    (N,4); rows with values that are not finite are dropped."""
    t_ns, rows = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            tok = line.strip().split(",")
            if len(tok) < 8:
                continue
            vals = np.array([float(v) for v in tok[1:8]])
            if not np.isfinite(vals).all() or np.linalg.norm(vals[3:]) < 1e-6:
                continue
            t_ns.append(int(tok[0]))
            rows.append(vals)
    if not rows:
        raise RuntimeError(f"no states in {path}")
    t = np.asarray(t_ns, dtype=np.int64)
    data = np.stack(rows)
    order = np.argsort(t, kind="stable")
    t, data = t[order], data[order]
    keep = np.concatenate(([True], np.diff(t) > 0))
    quat = data[keep, 3:7]
    return t[keep], data[keep, :3], quat / np.linalg.norm(quat, axis=1, keepdims=True)


# --------------------------------------------------------------------- run --

def resolve_paths(args: argparse.Namespace, tag):
    a = argparse.Namespace(**vars(args))
    if tag is not None:
        seq = Path(args.data_root) / tag
        a.dataset_path = a.dataset_path or str(seq)
        a.calib = a.calib or str(seq / "calibration.json")
        if a.gt is None and (seq / "gt" / "pose_gt.txt").is_file():
            a.gt = str(seq / "gt" / "pose_gt.txt")
        run_name = a.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
        a.output = a.output or str(Path(args.output_root) / tag / run_name)
    if not a.dataset_path or not a.calib or not a.output:
        raise SystemExit("give a sequence name, or --dataset-path, --calib and --output")
    for name in ("dataset_path", "calib", "gt", "tracks"):
        value = getattr(a, name)
        if value and not Path(value).exists():
            raise SystemExit(f"--{name.replace('_', '-')}: {value} does not exist")
    return a


def run_sequence(args: argparse.Namespace) -> None:
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "run_config.json", "w") as f:
        json.dump({"command": " ".join(shlex.quote(a) for a in sys.argv), "options": vars(args)},
                  f, indent=2)

    rig = load_rig(args.calib)
    if args.no_stereo:
        rig.K, rig.size, rig.T_imu_cam = rig.K[:1], rig.size[:1], rig.T_imu_cam[:1]
    dataset = EurocDataset(args.dataset_path)
    num_frames = len(dataset) if args.max_frames <= 0 else min(args.max_frames, len(dataset))
    span_s = (dataset.image_t_ns[-1] - dataset.image_t_ns[0]) * 1e-9
    fps = (len(dataset) - 1) / span_s if span_s > 0 else 10.0
    print(f"sequence {dataset.root}: {len(dataset)} frames, {fps:.1f} fps, "
          f"{len(dataset.imu_t_ns)} IMU samples; using {num_frames} frames")
    line = f"cam0 {rig.size[0][0]}x{rig.size[0][1]} px, focal {rig.focal(0):.1f} px"
    if rig.num_cams > 1:
        T01 = rig.T_cam0_cam1
        angle = np.degrees(np.arccos(np.clip((np.trace(T01[:3, :3]) - 1) / 2, -1, 1)))
        line += (f"; cam1 at {100 * np.linalg.norm(T01[:3, 3]):.1f} cm, "
                 f"{angle:.0f} deg from cam0")
    print(line)

    # --- 1. front end ----------------------------------------------------------
    tracks_path, summary = get_tracks(args, dataset, rig, num_frames, out_dir)
    print_frontend(summary)
    with open(out_dir / "frontend_summary.json", "w") as f:
        json.dump({**summary, "tracks": str(tracks_path)}, f, indent=2)
    frames_csv = tracks_path.parent / "frames.csv"
    if frames_csv.is_file():
        with open(frames_csv) as src, open(out_dir / "frames.csv", "w") as dst:
            for k, row in enumerate(src):
                if k > num_frames:  # header + num_frames rows
                    break
                dst.write(row)
    if args.prepare_only:
        print(f"tracks written to {tracks_path}")
        return

    # --- 2. OKVIS ----------------------------------------------------------------
    imu_noise = load_imu_noise(args.calib, args.imu_noise, args.imu_noise_scale)
    print(f"IMU noise model ({args.imu_noise}, x{args.imu_noise_scale:g}): accelerometer "
          f"{imu_noise['accelerometer_noise_density']:.2e} m/s^2/sqrt(Hz), gyroscope "
          f"{imu_noise['gyroscope_noise_density']:.2e} rad/s/sqrt(Hz), bias random walks "
          f"{imu_noise['accelerometer_random_walk']:.2e} / {imu_noise['gyroscope_random_walk']:.2e}; "
          f"{imu_noise['update_rate']:.0f} Hz")
    config_path = out_dir / "okvis_config.yaml"
    write_okvis_config(str(config_path), rig, imu_noise, fps,
                       num_keyframes=args.num_keyframes, num_imu_frames=args.num_imu_frames,
                       max_iterations=args.max_iterations)

    if not Path(args.okvis_bin).is_file():
        raise SystemExit(f"okvis_app_kosha not found: {args.okvis_bin}\n"
                         f"build it with:  bash {HERE / 'scripts' / 'setup_pod.sh'}")
    states_path = out_dir / "states.csv"
    if states_path.exists():
        states_path.unlink()
    env = dict(os.environ)
    env["OKVIS_EXTERNAL_GATE"] = "1" if args.gate else "0"
    cmd = [str(args.okvis_bin), str(config_path), str(dataset.root / "imu0" / "data.csv"),
           str(tracks_path), str(states_path), str(num_frames)]
    seconds = run_okvis(cmd, out_dir / "okvis.log", env)
    print(f"okvis: {num_frames} frames in {seconds:.1f} s ({num_frames / seconds:.1f} fps)")

    est_t, est_p, est_q = read_states(states_path)
    with open(out_dir / "estimate.txt", "w") as f:
        for t, p, q in zip(est_t, est_p, est_q):
            f.write(f"{t} " + " ".join(f"{v:.9f}" for v in list(p) + list(q)) + "\n")
    with open(out_dir / "trajectory_tum.txt", "w") as f:
        f.write("# timestamp tx ty tz qx qy qz qw\n")
        for t, p, q in zip(est_t, est_p, est_q):
            f.write(f"{t * 1e-9:.9f} " + " ".join(f"{v:.9f}" for v in list(p) + list(q)) + "\n")
    path_len = float(np.linalg.norm(np.diff(est_p, axis=0), axis=1).sum())
    print(f"estimate.txt: {len(est_t)} poses of {num_frames} frames, path length {path_len:.1f} m")
    if len(est_t) < 0.9 * num_frames:
        print("WARNING: OKVIS returned a pose for fewer than 90 % of the frames")

    # --- 3. evaluation against ground truth --------------------------------------
    if not args.gt:
        print("no --gt given: skipping metrics.csv and trajectory_plot.png")
        print(f"results written to {out_dir.resolve()}")
        return
    gt = load_trajectory(args.gt, args.gt_format)
    est = Trajectory(est_t, est_p, est_q)
    T_i_c0 = rig.T_imu_cam[0]

    def run_eval(sensor: str, align: str):
        return evaluate(est, gt, T_body_sensor=T_i_c0 if sensor == "cam0" else None,
                        align=align, max_gap_ns=int(args.gt_max_gap_ms * 1e6),
                        delta_s=args.relative_interval_s)

    gt_sensor = args.gt_sensor
    if gt_sensor == "auto":
        # cam0 and the IMU differ by a large fixed rotation, so the wrong
        # choice shows up as a constant orientation error of that size.
        trials = {s: run_eval(s, args.align) for s in ("cam0", "imu")}
        gt_sensor = min(trials, key=lambda s: trials[s].metrics["APE_rotation"]["median"])
        result = trials[gt_sensor]
        print("GT frame auto-detected: " + gt_sensor + " (median rotation error "
              + ", ".join(f"{s}: {r.metrics['APE_rotation']['median']:.1f} deg"
                          for s, r in trials.items()) + ")")
    else:
        result = run_eval(gt_sensor, args.align)
    result.info["gt_sensor"] = gt_sensor
    write_metrics_csv(result, str(out_dir / "metrics.csv"))
    for name, s in result.metrics.items():
        print(f"{name:13s} [{result.units[name]:3s}] rmse {s['rmse']:.4f}  "
              f"mean {s['mean']:.4f}  median {s['median']:.4f}")
    print(f"alignment: {args.align}, scale {result.scale:.4f}, "
          f"{result.num_matched} GT poses evaluated")
    if args.align == "se3":
        sim = run_eval(gt_sensor, "sim3")
        print(f"scale check (sim3): scale {sim.scale:.4f}, ATE rmse {sim.metrics['ATE']['rmse']:.4f} m")

    from kosha_okvis.plotting import plot_trajectories

    lo, hi = max(est_t[0], gt.t_ns[0]), min(est_t[-1], gt.t_ns[-1])
    e_sel = (est_t >= lo) & (est_t <= hi)
    g_sel = (gt.t_ns >= lo) & (gt.t_ns <= hi)
    ate = result.metrics["ATE"]
    plot_trajectories(
        str(out_dir / "trajectory_plot.png"), result.est_aligned[e_sel], gt.pos[g_sel],
        title=(f"OKVIS + DISK / LightGlue / MAGSAC++: estimate vs ground truth "
               f"({args.align} aligned)  -  ATE rmse {ate['rmse']:.3f} m, "
               f"median {ate['median']:.3f} m"))
    print(f"results written to {out_dir.resolve()}")


def main() -> None:
    args = parse_args()
    tags = list(args.tags)
    if tags == ["all"]:
        root = Path(args.data_root)
        tags = sorted(d.name for d in root.iterdir()
                      if (d / "cam0").is_dir() or (d / "aria").is_dir())
    if not tags:
        run_sequence(resolve_paths(args, None))
        return
    if len(tags) > 1 and (args.dataset_path or args.calib or args.gt or args.output or args.tracks):
        raise SystemExit("explicit paths work with one sequence only")
    if args.run_name is None:
        args.run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    failed = []
    for tag in tags:
        print(f"=== {tag}")
        try:
            run_sequence(resolve_paths(args, tag))
        except (Exception, SystemExit) as exc:  # one sequence must not stop the others
            if len(tags) == 1:
                raise
            import traceback
            traceback.print_exc()
            print(f"{tag} FAILED: {exc}")
            failed.append(tag)
    if failed:
        raise SystemExit("FAILED: " + " ".join(failed))


if __name__ == "__main__":
    main()
