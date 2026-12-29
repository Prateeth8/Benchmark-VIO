#!/usr/bin/env python3
"""Run LARVIO with the DISK + LightGlue + MAGSAC++ front end on a camera + IMU
sequence (LaMAria ASL folder) and compare the trajectory with the ground truth.

Three stages per sequence:
  1. front end   cam0 images -> feature tracks (tracks.bin)          GPU, Python
  2. estimator   tracks + IMU -> poses (larvio_tracks, the LARVIO filter) C++
  3. evaluation  poses vs ground truth (as in Basalt-VIO-Kosha)

Usage (sequence names are folders under --data-root):
    python run_larvio.py R_01_easy                     one sequence
    python run_larvio.py R_01_easy --max-frames 1000   the first 1000 frames
    python run_larvio.py R_01_easy R_02_easy R_03_easy several sequences
    python run_larvio.py all                           every sequence in --data-root

    reads   <data-root>/<tag>/{cam0,imu0,calibration.json,gt/pose_gt.txt}
    writes  <output-root>/<tag>/<run-name>/     (run-name: date_time unless
                                                 --run-name is given; every run
                                                 gets its own folder)

Explicit paths instead of a tag:
    python run_larvio.py --dataset-path <dir with cam0,imu0> \
        --calib <calibration.json> --gt <pose file> --output <dir>

The estimator can be run again on the tracks of an earlier run, without a GPU:
    python run_larvio.py R_01_easy --tracks <earlier run>/tracks.bin --set noise_feature=0.012

Options may be written with '-' or '_' (--max-frames or --max_frames).

Outputs:
    tracks.bin               feature tracks of the front end (learned_frontend/tracks_io.py)
    frame_stats.csv          per frame: track counts and time per stage
    larvio_config.yaml       the configuration the estimator used
    estimate.txt             timestamp[ns] tx ty tz qx qy qz qw (world_from_imu)
    trajectory_tum.txt       same poses, timestamps in seconds
    states.csv               pose, velocity, biases, camera-IMU time offset
    backend.log              output of the estimator
    metrics.csv              ATE, APE rotation, RTE, RRE (rmse/mean/median/...)
    metrics_sim3.csv         the same after an alignment with scale
    trajectory_plot.png      x-z, y-z, x-y and 3D: estimate vs ground truth
    summary.json             the numbers of this run in one place
    run_config.json          the options this run used
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

from learned_frontend.evaluation import Trajectory, evaluate, load_trajectory, write_metrics_csv
from learned_frontend.lamaria import load_calibration, write_larvio_config
from learned_frontend.tracks_io import TrackWriter, read_header

HERE = Path(__file__).resolve().parent

# RunPod layout (the one Basalt-VIO-Kosha uses for the data)
DEFAULT_DATA_ROOT = "/workspace/prateeth/lamaria/data/training"
DEFAULT_OUTPUT_ROOT = "/workspace/prateeth/lamaria/benchmark-vio-out/larvio"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="LARVIO with a DISK + LightGlue + MAGSAC++ front end"
    )
    p.add_argument("tags", nargs="*", metavar="TAG",
                   help="sequence name(s) under --data-root, e.g. R_01_easy; "
                        "'all' runs every sequence found there")
    p.add_argument("--data-root", default=os.environ.get("DATA_ROOT", DEFAULT_DATA_ROOT))
    p.add_argument("--output-root", default=os.environ.get("OUTPUT_ROOT", DEFAULT_OUTPUT_ROOT))
    p.add_argument("--dataset-path", default=None,
                   help="folder with cam0, imu0 (default: <data-root>/<tag>)")
    p.add_argument("--calib", default=None,
                   help="LaMAria pinhole calibration JSON "
                        "(default: <data-root>/<tag>/calibration.json)")
    p.add_argument("--run-name", default=None,
                   help="name of this experiment; results go to "
                        "<output-root>/<tag>/<run-name> (default: date_time, so "
                        "earlier results are never overwritten)")
    p.add_argument("--output", default=None,
                   help="exact output folder (overrides --output-root/--run-name)")
    p.add_argument("--max-frames", type=int, default=0, help="0 = all frames")

    g = p.add_argument_group("front end (DISK + LightGlue + MAGSAC++)")
    g.add_argument("--device", default=None, help="cuda / cuda:0 / cpu (default: auto)")
    g.add_argument("--io-workers", type=int, default=16,
                   help="threads that read images ahead of the front end "
                        "(network volumes are slow file by file); 1 = off")
    g.add_argument("--max-detections", type=int, default=1024, help="DISK keypoints per image")
    g.add_argument("--grid-size", type=int, default=40,
                   help="new tracks start in empty cells of this size [px]")
    g.add_argument("--magsac-px", type=float, default=1.5,
                   help="MAGSAC++ epipolar threshold in pixels")
    g.add_argument("--no-preprocess", action="store_true",
                   help="feed the raw images to DISK (no bilateral filter)")
    g.add_argument("--tracks", default=None,
                   help="track file of an earlier run: skip the front end")
    g.add_argument("--frontend-only", action="store_true",
                   help="stop after writing tracks.bin")

    g = p.add_argument_group("estimator (LARVIO)")
    g.add_argument("--larvio-bin", default=os.environ.get("LARVIO_BIN"),
                   help="larvio_tracks executable (default: build/larvio_tracks)")
    g.add_argument("--config", default=str(HERE / "config" / "lamaria_base.yaml"),
                   help="filter parameters")
    g.add_argument("--imu-noise", choices=["larvio", "datasheet"], default="larvio",
                   help="larvio: the noise model of the filter parameters (LARVIO's own "
                        "tuning); datasheet: the densities of the calibration file")
    g.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override a filter parameter, e.g. --set pub_frequency=20 "
                        "(may be repeated)")

    g = p.add_argument_group("ground truth / evaluation")
    g.add_argument("--gt", default=None,
                   help="ground-truth trajectory (default: <data-root>/<tag>/gt/pose_gt.txt)")
    g.add_argument("--gt-format", choices=["auto", "tum", "euroc"], default="auto")
    g.add_argument("--gt-sensor", choices=["auto", "cam0", "imu"], default="auto",
                   help="sensor the GT poses refer to; auto picks the one whose "
                        "orientation agrees with the estimate")
    g.add_argument("--align", choices=["se3", "sim3"], default="se3",
                   help="alignment of the estimate to the GT for metrics.csv and the "
                        "plot (metrics_sim3.csv is always written as well)")
    g.add_argument("--gt-max-gap-ms", type=float, default=200.0,
                   help="the estimate is interpolated at the GT timestamps; GT poses "
                        "inside a gap of the estimate longer than this are skipped")
    g.add_argument("--relative-interval-s", type=float, default=1.0,
                   help="time interval for the relative errors (RTE, RRE)")
    args = p.parse_args(_normalize_argv(sys.argv[1:]))

    tags = list(args.tags)
    if "all" in tags:
        root = Path(args.data_root)
        if not root.is_dir():
            p.error(f"--data-root: {root} does not exist")
        tags = sorted(d.name for d in root.iterdir() if (d / "cam0").is_dir())
        if not tags:
            p.error(f"no sequences (folders with cam0/) found in {root}")
    args.tags = tags
    # one name for all sequences of this invocation
    args.run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    args.command = " ".join(sys.argv)

    explicit = args.dataset_path or args.calib or args.output or args.gt or args.tracks
    if len(tags) > 1 and explicit:
        p.error("--dataset-path/--calib/--gt/--output/--tracks apply to a single sequence")
    if not tags and not (args.dataset_path and args.calib):
        p.error("give a sequence name (e.g. R_01_easy), or both --dataset-path and --calib")
    if args.tracks and args.frontend_only:
        p.error("--tracks and --frontend-only exclude each other")
    return args


def _normalize_argv(argv):
    """Accept --max_frames as well as --max-frames."""
    out = []
    for a in argv:
        if a.startswith("--") and len(a) > 2:
            name, sep, value = a[2:].partition("=")
            a = "--" + name.replace("_", "-") + sep + value
        out.append(a)
    return out


def usable_cpu_count() -> int:
    """CPUs this process may really use (in a container the machine's core
    count is visible, but the pod is limited to its vCPU quota)."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    quota = None
    try:  # cgroup v2
        q, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if q != "max":
            quota = int(q) / int(period)
    except (OSError, ValueError):
        try:  # cgroup v1
            q = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
            period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
            if q > 0 and period > 0:
                quota = q / period
        except (OSError, ValueError):
            pass
    if quota:
        n = min(n, max(1, int(quota)))
    return max(1, n)


def find_larvio_bin(explicit) -> Path:
    candidates = [Path(explicit)] if explicit else [
        HERE / "build" / "larvio_tracks",
    ]
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c.resolve()
    raise SystemExit(
        "The LARVIO estimator is not built (looked for "
        + ", ".join(str(c) for c in candidates)
        + f").\nBuild it once with:\n  bash {HERE / 'scripts' / 'setup_runpod.sh'}"
    )


def resolve_paths(args: argparse.Namespace, tag) -> argparse.Namespace:
    """Fill dataset / calibration / GT / output paths for one sequence."""
    args = copy.copy(args)
    if tag:
        seq = Path(args.data_root) / tag
        args.dataset_path = args.dataset_path or str(seq)
        args.calib = args.calib or str(seq / "calibration.json")
        if args.gt is None and (seq / "gt" / "pose_gt.txt").is_file():
            args.gt = str(seq / "gt" / "pose_gt.txt")
        args.output = args.output or str(Path(args.output_root) / tag / args.run_name)
    args.output = args.output or "results"
    for name in ("dataset_path", "calib", "gt", "tracks", "config"):
        value = getattr(args, name)
        if value and not Path(value).exists():
            raise FileNotFoundError(f"--{name.replace('_', '-')}: {value} does not exist")
    return args


def _num(value: float, digits: int = 3) -> str:
    """CSV cell: empty for NaN."""
    return f"{value:.{digits}f}" if np.isfinite(value) else ""


# ------------------------------------------------------------- front end ----


def run_frontend(args, dataset, calib, num_frames: int, out_dir: Path) -> dict:
    """cam0 images -> tracks.bin and frame_stats.csv. Returns a summary."""
    import cv2
    import torch
    from tqdm import tqdm

    from learned_frontend.disk_lightglue import (
        DiskLightGlueFrontend,
        FrontendConfig,
        PinholeCamera,
        to_gray_tensor,
    )
    from learned_frontend.preprocess import ImagePreprocessor, PreprocessConfig

    torch.manual_seed(0)
    cpus = usable_cpu_count()
    torch.set_num_threads(cpus)
    cv2.setNumThreads(cpus)

    frontend = DiskLightGlueFrontend(
        PinholeCamera(calib.fx, calib.fy, calib.cx, calib.cy),
        FrontendConfig(
            max_detections=args.max_detections,
            grid_size=args.grid_size,
            magsac_px_threshold=args.magsac_px,
        ),
        args.device,
    )
    preprocessor = ImagePreprocessor(PreprocessConfig(enable=not args.no_preprocess))
    print(f"front end: DISK + LightGlue + MAGSAC++ on {frontend.device} "
          f"(usable CPUs: {cpus}), preprocessing: "
          + ("bilateral filter" if not args.no_preprocess else "off"))

    stage_names = ["image_load", "preprocess"] + list(frontend.timings)
    total = {k: 0.0 for k in stage_names}
    prev_stage = dict(total)
    sums = np.zeros(4)  # detected, matched, tracked, new
    ages = []
    num_sudden = 0
    gyro_t = dataset.imu_t_ns
    last_t = None
    start = time.time()

    stats_file = open(out_dir / "frame_stats.csv", "w", buffering=1)
    stats_file.write("frame,t_ns,detected,matched,tracked,new,track_age,noise_sigma,sudden_motion,"
                     + ",".join(f"{k}_ms" for k in stage_names) + ",total_ms\n")

    loader = dataset.iter_images(range(num_frames), workers=args.io_workers)
    progress = tqdm(range(num_frames), unit="frame")
    writer = None
    try:
        for i in progress:
            t_ns = int(dataset.image_t_ns[i])
            t_frame = time.perf_counter()

            _, image = next(loader)  # read ahead by background threads
            t1 = time.perf_counter()
            total["image_load"] += t1 - t_frame
            tensor = to_gray_tensor(image, frontend.device)
            if writer is None:
                h, w = tensor.shape[-2:]
                if (w, h) != (calib.width, calib.height):
                    raise ValueError(
                        f"cam0 images are {w} x {h} px, the calibration is for "
                        f"{calib.width} x {calib.height} px"
                    )
                writer = TrackWriter(out_dir / "tracks.bin", w, h)

            # gyroscope samples since the last frame (sudden-motion flag)
            gyro = None
            if last_t is not None:
                a = int(np.searchsorted(gyro_t, last_t, side="right"))
                b = int(np.searchsorted(gyro_t, t_ns, side="right"))
                gyro = dataset.gyro[a:b]
            last_t = t_ns

            t2 = time.perf_counter()
            pre = preprocessor(tensor, gyro)
            if frontend.device.type == "cuda":
                torch.cuda.synchronize(frontend.device)
            total["preprocess"] += time.perf_counter() - t2
            tracks = frontend.process(pre.image, sudden_motion=pre.sudden_motion)
            writer.add(t_ns, tracks.ids, tracks.points)

            num_sudden += int(pre.sudden_motion)
            sums += np.array([tracks.num_detected, tracks.num_matched,
                              tracks.num_tracked, tracks.num_new])
            if np.isfinite(tracks.track_age):
                ages.append(tracks.track_age)
            total.update(frontend.timings)
            ms = {k: 1000.0 * (total[k] - prev_stage[k]) for k in stage_names}
            prev_stage = dict(total)
            total_ms = 1000.0 * (time.perf_counter() - t_frame)
            stats_file.write(
                f"{i},{t_ns},{tracks.num_detected},{tracks.num_matched},{tracks.num_tracked},"
                f"{tracks.num_new},{_num(tracks.track_age, 1)},{pre.noise_sigma:.5f},"
                f"{int(pre.sudden_motion)},"
                + ",".join(f"{ms[k]:.1f}" for k in stage_names) + f",{total_ms:.1f}\n"
            )
            slowest = max(ms, key=ms.get)
            progress.set_postfix(tracked=tracks.num_tracked, new=tracks.num_new,
                                 sudden=num_sudden, slowest=f"{slowest} {ms[slowest]:.0f}ms")
    finally:
        loader.close()
        stats_file.close()
    if writer is None:
        raise RuntimeError("no image was processed")
    writer.close()

    elapsed = time.time() - start
    n = writer.frames
    print(f"front end: {n} frames in {elapsed:.1f}s ({n / max(elapsed, 1e-9):.1f} fps), "
          f"sudden-motion frames: {num_sudden}")
    print("time per frame [ms]: " + ", ".join(f"{k} {1000.0 * v / n:.1f}" for k, v in total.items()))
    median_age = float(np.median(ages)) if ages else float("nan")
    print(f"tracks per frame: {sums[2] / n:.1f} continued "
          f"({sums[1] / n:.1f} LightGlue matches before MAGSAC++), {sums[3] / n:.1f} new; "
          f"median track age {median_age:.0f} frames")
    print(f"outlier rejection: MAGSAC++ on {frontend.magsac_frames} of {max(n - 1, 0)} frame pairs"
          + (f" ({frontend.magsac_skipped} had too few matches for a model)"
             if frontend.magsac_skipped else ""))
    return {
        "frames": n,
        "fps": n / max(elapsed, 1e-9),
        "tracked_per_frame": sums[2] / n,
        "matched_per_frame": sums[1] / n,
        "new_per_frame": sums[3] / n,
        "median_track_age_frames": median_age,
        "sudden_motion_frames": num_sudden,
        "magsac_frames": frontend.magsac_frames,
    }


# -------------------------------------------------------------- estimator ----


def run_backend(larvio_bin: Path, imu_csv: Path, tracks: Path, config: Path,
                out_dir: Path, max_frames: int) -> int:
    """Run larvio_tracks; its output goes to the terminal and backend.log.
    Returns the exit code (0 ok, 3 the state became non-finite)."""
    cmd = [str(larvio_bin), str(imu_csv), str(tracks), str(config), str(out_dir)]
    if max_frames > 0:
        cmd.append(str(max_frames))
    print("estimator: " + " ".join(cmd))
    start = time.time()
    with open(out_dir / "backend.log", "w") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace")
        for line in proc.stdout:
            log.write(line)
            sys.stdout.write("  | " + line)
        code = proc.wait()
    print(f"estimator: finished in {time.time() - start:.1f}s (exit code {code})")
    if code == 2:
        raise RuntimeError("LARVIO did not initialize: no pose was produced "
                           f"(see {out_dir / 'backend.log'})")
    if code not in (0, 3):
        raise RuntimeError(f"larvio_tracks failed with exit code {code} "
                           f"(see {out_dir / 'backend.log'})")
    return code


# ------------------------------------------------------------- evaluation ----


def run_evaluation(args, out_dir: Path, est: Trajectory, T_imu_cam: np.ndarray,
                   span_ns) -> dict:
    """metrics.csv, metrics_sim3.csv and trajectory_plot.png. Returns a summary."""
    from learned_frontend.plotting import plot_trajectories

    gt = load_trajectory(args.gt, args.gt_format)

    def run_eval(sensor: str, align: str):
        return evaluate(
            est,
            gt,
            T_body_sensor=T_imu_cam if sensor == "cam0" else None,
            align=align,
            max_gap_ns=int(args.gt_max_gap_ms * 1e6),
            delta_s=args.relative_interval_s,
        )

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

    other = "sim3" if args.align == "se3" else "se3"
    second = run_eval(gt_sensor, other)
    second.info["gt_sensor"] = gt_sensor
    results = {args.align: result, other: second}
    write_metrics_csv(results["sim3"], str(out_dir / "metrics_sim3.csv"))

    for name, s in result.metrics.items():
        print(f"{name:13s} [{result.units[name]:3s}] rmse {s['rmse']:.4f}  "
              f"mean {s['mean']:.4f}  median {s['median']:.4f}")
    # GT poses inside the part of the sequence that was processed
    in_span = int(((gt.t_ns >= span_ns[0]) & (gt.t_ns <= span_ns[1])).sum())
    coverage = result.num_matched / in_span if in_span else float("nan")
    print(f"alignment: {args.align}, {result.num_matched} of {in_span} GT poses of the "
          f"processed time span evaluated ({100.0 * coverage:.1f} %)")
    sim3 = results["sim3"]
    print(f"with scale (sim3): ATE rmse {sim3.metrics['ATE']['rmse']:.4f} m, "
          f"scale {sim3.scale:.4f} (1 = the estimate has the right scale)")

    # plot only the time span covered by both trajectories
    lo, hi = max(est.t_ns[0], gt.t_ns[0]), min(est.t_ns[-1], gt.t_ns[-1])
    e_sel = (est.t_ns >= lo) & (est.t_ns <= hi)
    g_sel = (gt.t_ns >= lo) & (gt.t_ns <= hi)
    ate = result.metrics["ATE"]
    plot_trajectories(
        str(out_dir / "trajectory_plot.png"),
        result.est_aligned[e_sel],
        gt.pos[g_sel],
        title=(f"LARVIO + DISK/LightGlue/MAGSAC++ vs ground truth ({args.align} aligned)  -  "
               f"ATE rmse {ate['rmse']:.3f} m, median {ate['median']:.3f} m"),
    )
    return {
        "gt_sensor": gt_sensor,
        "alignment": args.align,
        "metrics": result.metrics,
        "evaluated_gt_poses": result.num_matched,
        "gt_poses_in_processed_span": in_span,
        "coverage": coverage,
        "sim3_ate_rmse_m": sim3.metrics["ATE"]["rmse"],
        "sim3_scale": sim3.scale,
    }


def write_tum(est: Trajectory, path: Path) -> None:
    with open(path, "w") as f:
        f.write("# timestamp[s] tx ty tz qx qy qz qw (world_from_imu)\n")
        for t, p, q in zip(est.t_ns, est.pos, est.quat):
            f.write(f"{t / 1e9:.9f} {p[0]:.9f} {p[1]:.9f} {p[2]:.9f} "
                    f"{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")


# ------------------------------------------------------------------ run ------


def run_sequence(args: argparse.Namespace) -> None:
    from learned_frontend.dataset import AslDataset

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"output folder: {out_dir}")
    with open(out_dir / "run_config.json", "w") as f:
        json.dump({k: v for k, v in sorted(vars(args).items())}, f, indent=2, default=str)
    summary = {"sequence": Path(args.dataset_path).name, "command": args.command}

    # --- data and calibration -------------------------------------------------
    dataset = AslDataset(args.dataset_path)
    calib = load_calibration(args.calib)
    num_frames = len(dataset) if args.max_frames <= 0 else min(len(dataset), args.max_frames)
    steps = np.diff(dataset.image_t_ns[:num_frames])
    img_rate = 1e9 / float(np.median(steps)) if len(steps) else 20.0
    print(f"data: {dataset.root}, frames: {num_frames} of {len(dataset)} at {img_rate:.1f} Hz, "
          f"IMU samples: {len(dataset.imu_t_ns)} at {calib.imu_rate:g} Hz")
    print(f"cam0: {calib.width} x {calib.height} px, focal length {calib.fx:.1f} px")

    config_path = out_dir / "larvio_config.yaml"
    changes = write_larvio_config(args.config, calib, str(config_path), str(out_dir),
                                  img_rate, args.imu_noise, args.overrides)
    print(f"estimator configuration: {config_path}"
          + ("".join("\n  " + c for c in changes) if changes else ""))
    larvio_bin = None if args.frontend_only else find_larvio_bin(args.larvio_bin)

    # --- 1. front end -----------------------------------------------------------
    if args.tracks:
        tracks_path = Path(args.tracks)
        w, h, n = read_header(tracks_path)
        if (w, h) != (calib.width, calib.height):
            raise ValueError(f"{tracks_path} was made from {w} x {h} px images")
        print(f"tracks: {tracks_path} ({n} frames, front end skipped)")
        summary["frontend"] = {"reused_tracks": str(tracks_path), "frames": n}
    else:
        tracks_path = out_dir / "tracks.bin"
        summary["frontend"] = run_frontend(args, dataset, calib, num_frames, out_dir)
    if args.frontend_only:
        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print(f"results written to {out_dir.resolve()}")
        return

    # --- 2. estimator -----------------------------------------------------------
    code = run_backend(larvio_bin, dataset.imu_csv, tracks_path, config_path, out_dir,
                       args.max_frames if args.tracks else 0)
    est = load_trajectory(str(out_dir / "estimate.txt"), "tum")
    write_tum(est, out_dir / "trajectory_tum.txt")
    span_ns = (int(dataset.image_t_ns[0]), int(dataset.image_t_ns[num_frames - 1]))
    duration = (span_ns[1] - span_ns[0]) / 1e9
    covered = (est.t_ns[-1] - est.t_ns[0]) / 1e9
    path_len = float(np.linalg.norm(np.diff(est.pos, axis=0), axis=1).sum())
    print(f"{len(est)} poses over {covered:.1f}s of {duration:.1f}s "
          f"(first pose {(est.t_ns[0] - span_ns[0]) / 1e9:.1f}s after the first image), "
          f"path length {path_len:.1f} m")
    summary["estimator"] = {
        "poses": len(est), "exit_code": code, "state_became_non_finite": code == 3,
        "sequence_duration_s": duration, "estimated_duration_s": covered,
        "initialization_delay_s": (est.t_ns[0] - span_ns[0]) / 1e9,
        "path_length_m": path_len,
    }
    if code == 3:
        print("WARNING: the filter state became non-finite; the trajectory ends there")

    # --- 3. evaluation against ground truth ---------------------------------------
    if args.gt:
        summary["evaluation"] = run_evaluation(args, out_dir, est, calib.T_imu_cam, span_ns)
    else:
        print("no --gt given: skipping metrics.csv and trajectory_plot.png")

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"results written to {out_dir.resolve()}")


def main() -> None:
    args = parse_args()
    failed = []
    for tag in args.tags or [None]:
        if tag:
            print(f"\n=== {tag}")
        try:
            run_sequence(resolve_paths(args, tag))
        except Exception:
            if len(args.tags) <= 1:
                raise
            traceback.print_exc()
            failed.append(tag)
    if failed:
        raise SystemExit(f"FAILED: {' '.join(failed)}")


if __name__ == "__main__":
    main()
