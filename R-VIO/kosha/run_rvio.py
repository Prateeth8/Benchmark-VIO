#!/usr/bin/env python3
"""R-VIO with the DISK + LightGlue + MAGSAC++ front end on a LaMAria sequence,
compared with the ground truth.

    python run_rvio.py R_01_easy                       one sequence, all images
    python run_rvio.py R_01_easy --max-frames 1000     the first 1000 images
    python run_rvio.py R_01_easy R_02_easy R_03_easy   several sequences

    reads   <data-root>/<tag>/{cam0,imu0,calibration.json,gt/pose_gt.txt}
    writes  <output-root>/<tag>/<run-name>/

Or with explicit paths (one sequence):

    python run_rvio.py --dataset-path <ASL folder> --calib <calibration.json> \\
        --gt <pose file> --output <dir>

Stages:
  1. settings   LaMAria calibration -> rvio_settings.yaml
  2. front end  DISK + LightGlue + MAGSAC++ on cam0 -> tracks.txt, frame_stats.csv
  3. filter     rvio_offline (R-VIO without ROS) -> estimate.txt, states.csv, rvio.log
  4. evaluation against the ground truth -> metrics.csv, metrics_sim3.csv,
                trajectory_plot.png, summary.json

estimate.txt holds "timestamp [ns] px py pz qx qy qz qw": the pose of the IMU
in R-VIO's gravity-aligned world frame.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RVIO_DIR = HERE.parent

DEFAULT_DATA_ROOT = "/workspace/prateeth/lamaria/data/training"
DEFAULT_OUTPUT_ROOT = "/workspace/prateeth/lamaria/benchmark-vio-out/R-VIO"

# Exit codes of rvio_offline
RVIO_DIVERGED = 2


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("tags", nargs="*", metavar="TAG", help="sequence names, e.g. R_01_easy")
    p.add_argument("--data-root", default=os.environ.get("DATA_ROOT", DEFAULT_DATA_ROOT))
    p.add_argument("--output-root", default=os.environ.get("OUTPUT_ROOT", DEFAULT_OUTPUT_ROOT))
    p.add_argument("--dataset-path", default=None, help="ASL folder (with cam0, imu0)")
    p.add_argument("--calib", default=None, help="LaMAria calibration.json")
    p.add_argument("--run-name", default=None, help="default: date and time")
    p.add_argument("--output", default=None, help="output folder (one sequence)")
    p.add_argument("--binary", default=os.environ.get("RVIO_BINARY"),
                   help="rvio_offline executable (default: found in the build folders)")
    p.add_argument("--max-frames", type=int, default=0, help="0 = all images")

    g = p.add_argument_group("ground truth / evaluation")
    g.add_argument("--gt", default=None,
                   help="ground-truth trajectory (default: <data-root>/<tag>/gt/pose_gt.txt)")
    g.add_argument("--gt-format", choices=["auto", "tum", "euroc"], default="auto")
    g.add_argument("--gt-sensor", choices=["auto", "cam0", "imu"], default="auto",
                   help="sensor the ground-truth poses refer to (auto: the one with "
                        "the smaller orientation error)")
    g.add_argument("--align", choices=["se3", "sim3"], default="se3",
                   help="alignment of metrics.csv and the plot; the other one is "
                        "written to metrics_<other>.csv")
    g.add_argument("--gt-max-gap-ms", type=float, default=200.0,
                   help="skip ground-truth poses inside a longer gap of the estimate")
    g.add_argument("--relative-interval-s", type=float, default=1.0)

    g = p.add_argument_group("front end (DISK + LightGlue + MAGSAC++)")
    g.add_argument("--tracks", default=None,
                   help="use this tracks.txt and skip the front end (to repeat the "
                        "filter with other settings)")
    g.add_argument("--device", default=None, help="cuda / cuda:0 / cpu (default: auto)")
    g.add_argument("--io-workers", type=int, default=16, help="threads that read images ahead")
    g.add_argument("--max-detections", type=int, default=1024, help="DISK keypoints per image")
    g.add_argument("--grid-size", type=int, default=40,
                   help="new tracks: at most one per empty cell of this size [px]")
    g.add_argument("--max-features", type=int, default=300,
                   help="tracks per image (Tracker.nFeatures of R-VIO)")
    g.add_argument("--inlier-px", type=float, default=1.5, help="MAGSAC++ threshold [px]")
    g.add_argument("--no-clahe", action="store_true",
                   help="no histogram equalization before the detector")
    g.add_argument("--klt", action="store_true",
                   help="follow the tracks LightGlue does not match with optical flow")

    g = p.add_argument_group("IMU model and filter")
    g.add_argument("--imu-noise", choices=["tuned", "datasheet"], default="tuned",
                   help="tuned: noise model of Basalt-VIO-Kosha; datasheet: values of "
                        "the calibration file")
    g.add_argument("--imu-noise-scale", type=float, default=1.0)
    g.add_argument("--sigma-px", type=float, default=1.0,
                   help="standard deviation of a feature position [px]")
    g.add_argument("--time-offset-ms", type=float, default=0.0,
                   help="t_imu = t_cam + offset")
    g.add_argument("--gravity", type=float, default=9.81)
    g.add_argument("--max-track-length", type=int, default=15,
                   help="Tracker.nMaxTrackingLength; the sliding window has one pose less")
    g.add_argument("--min-track-length", type=int, default=3)
    g.add_argument("--init-angle", type=float, default=0.005,
                   help="initialization: rotation per image interval that counts as moving [rad]")
    g.add_argument("--init-displacement", type=float, default=0.01,
                   help="initialization: displacement per image interval that counts as moving [m]")
    g.add_argument("--init-velocity-sigma", type=float, default=0.0,
                   help="initial standard deviation of the velocity [m/s]; 0 = original "
                        "R-VIO, which assumes a start at rest")
    g.add_argument("--init-gravity-sigma", type=float, default=0.0,
                   help="initial standard deviation of the gravity direction (unit "
                        "vector, so about radians); 0 = original R-VIO")

    args = p.parse_args()
    explicit = args.dataset_path or args.calib or args.output or args.gt or args.tracks
    if len(args.tags) > 1 and explicit:
        p.error("--dataset-path/--calib/--gt/--output/--tracks apply to a single sequence")
    if not args.tags and not (args.dataset_path and args.calib):
        p.error("give a sequence name, or --dataset-path and --calib")
    if args.run_name is None:
        args.run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    return args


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
    for name in ("dataset_path", "calib", "gt", "tracks"):
        value = getattr(args, name)
        if value and not Path(value).exists():
            raise FileNotFoundError(f"--{name.replace('_', '-')}: {value} does not exist")
    return args


def find_binary(given) -> str:
    candidates = [given] if given else [
        str(RVIO_DIR / "build" / "rvio_offline"),
        "/workspace/prateeth/benchmark-vio-build/R-VIO/build/rvio_offline",
    ]
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError(
        "rvio_offline not found (" + ", ".join(str(c) for c in candidates)
        + "); build it with  bash scripts/setup_pod.sh"
    )


# ------------------------------------------------------------------ front end


def make_tracks(args, dataset, calib, num_frames: int, out_dir: Path) -> dict:
    """Run the front end over the first `num_frames` images and write
    tracks.txt (read by rvio_offline) and frame_stats.csv."""
    import torch
    from tqdm import tqdm

    from kosha_rvio.frontend import FrontendConfig, LearnedFrontend

    cfg = FrontendConfig(
        max_detections=args.max_detections,
        grid_size=args.grid_size,
        max_tracks=args.max_features,
        magsac_px_threshold=args.inlier_px,
        clahe=not args.no_clahe,
        klt_fallback=args.klt,
    )
    torch.manual_seed(0)
    frontend = LearnedFrontend(calib, cfg, device=args.device)
    print(f"front end on {frontend.device}"
          + (f" ({torch.cuda.get_device_name(frontend.device)})"
             if frontend.device.type == "cuda" else "  (no GPU: this will be slow)"))

    t_img = dataset.image_t_ns
    gyro_norm = np.linalg.norm(dataset.gyro, axis=1)
    stats_cols = ["frame", "timestamp_ns", "detected", "matched", "tracked", "klt", "new",
                  "active", "track_age", "magsac", "sudden_motion", "peak_gyro_rate"]
    rows = []
    start = time.perf_counter()
    with open(out_dir / "tracks.txt", "w") as f:
        f.write("# R-VIO external tracks: DISK + LightGlue + MAGSAC++ (kosha/run_rvio.py)\n")
        f.write("# frame <index> <timestamp [ns]> <count>, then <count> lines: <track id> <u [px]> <v [px]>\n")
        loader = dataset.iter_images(range(num_frames), workers=args.io_workers)
        for i, image in tqdm(loader, total=num_frames, desc="front end", unit="img",
                             mininterval=5.0, file=sys.stdout):
            if image.shape[0] != calib.height or image.shape[1] != calib.width:
                raise ValueError(
                    f"image {i} is {image.shape[1]}x{image.shape[0]}, the calibration "
                    f"says {calib.width}x{calib.height}"
                )
            peak = 0.0
            if i > 0:
                a, b = np.searchsorted(dataset.imu_t_ns, [t_img[i - 1], t_img[i]])
                if b > a:
                    peak = float(gyro_norm[a:b].max())
            obs = frontend.process(image, peak_gyro_rate=peak)

            f.write(f"frame {i} {int(t_img[i])} {len(obs.ids)}\n")
            f.writelines(
                f"{int(k)} {p[0]:.3f} {p[1]:.3f}\n" for k, p in zip(obs.ids, obs.points)
            )
            rows.append([i, int(t_img[i]), obs.num_detected, obs.num_matched, obs.num_tracked,
                         obs.num_klt, obs.num_new, len(obs.ids),
                         "" if np.isnan(obs.track_age) else f"{obs.track_age:.1f}",
                         int(obs.magsac_ran), int(obs.sudden_motion), f"{peak:.3f}"])
    elapsed = time.perf_counter() - start

    with open(out_dir / "frame_stats.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(stats_cols)
        w.writerows(rows)

    later = rows[1:] or rows
    tracked = np.array([r[4] for r in later], dtype=float)
    matched = np.array([r[3] for r in later], dtype=float)
    active = np.array([r[7] for r in rows], dtype=float)
    ages = np.array([float(r[8]) for r in later if r[8] != ""], dtype=float)
    info = {
        "frames": num_frames,
        "frontend_seconds": round(elapsed, 1),
        "frontend_fps": round(num_frames / max(elapsed, 1e-9), 2),
        "tracks_per_frame_median": float(np.median(active)),
        "tracked_per_frame_median": float(np.median(tracked)),
        "tracked_per_frame_min": float(tracked.min()),
        "inlier_ratio_median": float(np.median(tracked / np.maximum(matched, 1.0))),
        "track_age_median_frames": float(np.median(ages)) if ages.size else float("nan"),
        "magsac_frames": int(sum(r[9] for r in later)),
        "tracks_started": int(frontend._next_id),
    }
    print(f"front end: {num_frames} images in {elapsed:.1f}s ({info['frontend_fps']:.1f} fps); "
          + ", ".join(f"{k} {v:.1f}s" for k, v in frontend.timings.items()))
    print(f"tracks per frame: median {info['tracks_per_frame_median']:.0f}; continued from the "
          f"previous image: median {info['tracked_per_frame_median']:.0f}, "
          f"min {info['tracked_per_frame_min']:.0f}; median track age "
          f"{info['track_age_median_frames']:.0f} frames")
    print(f"outlier rejection: MAGSAC++ on {info['magsac_frames']} of {len(later)} frames, "
          f"median inlier ratio {info['inlier_ratio_median']:.2f}")
    return info


# --------------------------------------------------------------------- filter


def run_filter(binary: str, settings: Path, imu_csv: Path, tracks: Path, out_dir: Path) -> int:
    """Run rvio_offline; its output goes to the terminal and to rvio.log."""
    cmd = [binary, str(settings), str(imu_csv), str(tracks), str(out_dir)]
    print("$ " + " ".join(cmd))
    with open(out_dir / "rvio.log", "w") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace")
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        return proc.wait()


# ----------------------------------------------------------------- evaluation


def evaluate_run(args, calib, out_dir: Path) -> dict:
    from kosha_rvio.evaluation import evaluate, load_trajectory, write_metrics_csv
    from kosha_rvio.plotting import plot_trajectories

    est = load_trajectory(str(out_dir / "estimate.txt"), "tum")
    gt = load_trajectory(args.gt, args.gt_format)

    def run_eval(sensor: str, align: str):
        return evaluate(
            est,
            gt,
            T_body_sensor=calib.T_imu_cam if sensor == "cam0" else None,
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
        print("GT frame auto-detected: " + gt_sensor + " (median rotation error "
              + ", ".join(f"{s}: {r.metrics['APE_rotation']['median']:.1f} deg"
                          for s, r in trials.items()) + ")")

    other = "sim3" if args.align == "se3" else "se3"
    results = {a: run_eval(gt_sensor, a) for a in (args.align, other)}
    for align, r in results.items():
        r.info["gt_sensor"] = gt_sensor
        name = "metrics.csv" if align == args.align else f"metrics_{align}.csv"
        write_metrics_csv(r, str(out_dir / name))

    result = results[args.align]
    for name, s in result.metrics.items():
        print(f"{name:13s} [{result.units[name]:3s}] rmse {s['rmse']:.4f}  "
              f"mean {s['mean']:.4f}  median {s['median']:.4f}")
    sim3 = results["sim3"]
    print(f"alignment: {args.align}, {result.num_matched} GT poses evaluated; "
          f"scale of the estimate against the GT (sim3): {sim3.scale:.4f}, "
          f"ATE rmse with that scale {sim3.metrics['ATE']['rmse']:.4f} m")

    # plot only the time span covered by both trajectories
    lo, hi = max(est.t_ns[0], gt.t_ns[0]), min(est.t_ns[-1], gt.t_ns[-1])
    e_sel = (est.t_ns >= lo) & (est.t_ns <= hi)
    g_sel = (gt.t_ns >= lo) & (gt.t_ns <= hi)
    ate = result.metrics["ATE"]
    plot_trajectories(
        str(out_dir / "trajectory_plot.png"),
        result.est_aligned[e_sel],
        gt.pos[g_sel],
        title=(f"R-VIO + DISK/LightGlue/MAGSAC++ vs ground truth ({args.align} aligned)  -  "
               f"ATE rmse {ate['rmse']:.3f} m, median {ate['median']:.3f} m"),
    )

    gt_in_span = int(((gt.t_ns >= est.t_ns[0]) & (gt.t_ns <= est.t_ns[-1])).sum())
    path = float(np.linalg.norm(np.diff(gt.pos[g_sel], axis=0), axis=1).sum()) if g_sel.sum() > 1 else 0.0
    return {
        "gt_sensor": gt_sensor,
        "alignment": args.align,
        "ate_rmse_m": result.metrics["ATE"]["rmse"],
        "ate_median_m": result.metrics["ATE"]["median"],
        "ape_rot_rmse_deg": result.metrics["APE_rotation"]["rmse"],
        "rte_rmse_m": result.metrics["RTE"]["rmse"],
        "rre_rmse_deg": result.metrics["RRE"]["rmse"],
        "sim3_scale": sim3.scale,
        "ate_rmse_sim3_m": sim3.metrics["ATE"]["rmse"],
        "gt_poses_evaluated": result.num_matched,
        "gt_poses_in_estimate_span": gt_in_span,
        "gt_path_length_m": path,
    }


# ------------------------------------------------------------------- sequence


def run_sequence(args: argparse.Namespace, tag) -> dict:
    from kosha_rvio.calibration import RvioSettings, load_lamaria_calibration, write_rvio_settings
    from kosha_rvio.dataset import AslDataset

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {tag or args.dataset_path}")
    print(f"output folder: {out_dir}")
    summary = {"sequence": tag or Path(args.dataset_path).name, "output": str(out_dir),
               "status": "failed"}

    binary = find_binary(args.binary)

    # --- 1. settings -------------------------------------------------------
    dataset = AslDataset(args.dataset_path)
    calib = load_lamaria_calibration(args.calib, args.imu_noise, args.imu_noise_scale)
    num_frames = len(dataset) if args.max_frames <= 0 else min(args.max_frames, len(dataset))
    settings = RvioSettings(
        camera_fps=dataset.frame_rate(),
        imu_rate=round(dataset.imu_rate()),
        gravity=args.gravity,
        time_offset_s=args.time_offset_ms * 1e-3,
        sigma_px=args.sigma_px,
        max_features=args.max_features,
        max_tracking_length=args.max_track_length,
        min_tracking_length=args.min_track_length,
        init_threshold_angle=args.init_angle,
        init_threshold_displacement=args.init_displacement,
        init_velocity_sigma=args.init_velocity_sigma,
        init_gravity_sigma=args.init_gravity_sigma,
    )
    settings_path = out_dir / "rvio_settings.yaml"
    write_rvio_settings(calib, settings, str(settings_path))
    duration = (dataset.image_t_ns[num_frames - 1] - dataset.image_t_ns[0]) * 1e-9
    print(f"dataset: {dataset.root}: {num_frames} of {len(dataset)} images "
          f"({duration:.1f} s at {settings.camera_fps:.2f} fps), "
          f"IMU at {settings.imu_rate:.0f} Hz, image {calib.width}x{calib.height}, "
          f"focal length {calib.fx:.1f} px")
    print(f"IMU noise: {calib.imu_noise_source}")
    with open(out_dir / "run_config.json", "w") as f:
        json.dump({k: v for k, v in vars(args).items()}, f, indent=2, default=str)

    # --- 2. front end ------------------------------------------------------
    if args.tracks:
        tracks_path = Path(args.tracks)
        print(f"front end skipped, tracks from {tracks_path}")
    else:
        summary.update(make_tracks(args, dataset, calib, num_frames, out_dir))
        tracks_path = out_dir / "tracks.txt"

    # --- 3. filter ---------------------------------------------------------
    start = time.perf_counter()
    code = run_filter(binary, settings_path, dataset.imu_csv, tracks_path, out_dir)
    summary["filter_seconds"] = round(time.perf_counter() - start, 1)
    summary["filter_exit_code"] = code

    poses = 0
    est_file = out_dir / "estimate.txt"
    if est_file.is_file():
        with open(est_file) as f:
            poses = sum(1 for line in f if line.strip())
    summary["poses"] = poses
    summary["coverage"] = round(poses / max(num_frames, 1), 4)
    if code not in (0, RVIO_DIVERGED):
        print(f"rvio_offline stopped with exit code {code} (see {out_dir / 'rvio.log'})")
    if code == RVIO_DIVERGED:
        print(f"THE FILTER DIVERGED after {poses} poses; the poses before that are evaluated")
        summary["status"] = "diverged"
    if poses < 3:
        print("too few poses for an evaluation")
        return summary

    # --- 4. evaluation -----------------------------------------------------
    if args.gt:
        summary.update(evaluate_run(args, calib, out_dir))
    else:
        print("no ground truth given: skipping metrics.csv and trajectory_plot.png")
    if code == 0:
        summary["status"] = "ok"
    return summary


def main() -> int:
    args = parse_args()
    tags = args.tags or [None]
    summaries = []
    for tag in tags:
        summary = {"sequence": tag, "status": "failed"}
        try:
            seq_args = resolve_paths(args, tag)
            summary = run_sequence(seq_args, tag)
        except Exception as exc:  # one sequence must not stop the others
            import traceback

            traceback.print_exc()
            summary["error"] = f"{type(exc).__name__}: {exc}"
        if "output" in summary:
            with open(Path(summary["output"]) / "summary.json", "w") as f:
                json.dump(summary, f, indent=2, default=float)
        summaries.append(summary)

    bad = [s["sequence"] for s in summaries if s["status"] != "ok"]
    if bad:
        print(f"\nNOT OK: {', '.join(str(b) for b in bad)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
