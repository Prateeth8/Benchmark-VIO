#!/usr/bin/env python3
"""Run LDSO-Kosha on ASL-format stereo + IMU sequences (LaMAria).

    python run_ldso.py R_01_easy --max-frames 1000
    python run_ldso.py R_01_easy R_02_easy R_03_easy
    python run_ldso.py --dataset-path <dir> --calib <json> --gt <poses> --output <dir>

Front end: DISK + LightGlue (kornia) + MAGSAC++. Back end: GTSAM
visual-inertial fixed-lag smoother with landmarks triangulated from the stereo
head, loop closures in a GTSAM pose graph. See README.md.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from kosha_ldso import __version__  # noqa: E402
from kosha_ldso.calibration import load_imu_intrinsics, load_rig  # noqa: E402
from kosha_ldso.dataset import EurocDataset  # noqa: E402
from kosha_ldso.evaluation import Trajectory, evaluate, load_trajectory, write_metrics_csv  # noqa: E402
from kosha_ldso.imu import ImuData  # noqa: E402
from kosha_ldso.plotting import filter_map_points, height_colors, plot_trajectories, save_ply  # noqa: E402

DATA_ROOT = "/workspace/prateeth/lamaria/data/training"
OUTPUT_ROOT = "/workspace/prateeth/lamaria/benchmark-vio-out/ldso/version1"


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tags", nargs="*", help="sequence names under --data-root, e.g. R_01_easy")
    g = p.add_argument_group("paths")
    g.add_argument("--data-root", default=DATA_ROOT)
    g.add_argument("--output-root", default=OUTPUT_ROOT)
    g.add_argument("--run-name", default=None, help="default: date and time")
    g.add_argument("--dataset-path", help="one sequence folder (instead of a tag)")
    g.add_argument("--calib", help="LaMAria pinhole calibration or Basalt calibration")
    g.add_argument("--gt", help="ground-truth poses: timestamp tx ty tz qx qy qz qw")
    g.add_argument("--output", help="output folder (instead of output-root/tag/run-name)")

    g = p.add_argument_group("run")
    g.add_argument("--max-frames", type=int, default=0, help="process only the first N frames")
    g.add_argument("--device", default=None, help="cuda:0, cpu, ... (default: auto)")
    g.add_argument("--io-workers", type=int, default=16, help="threads reading images ahead")
    g.add_argument("--no-stereo", action="store_true", help="use cam0 only")

    g = p.add_argument_group("front end (DISK + LightGlue + MAGSAC++)")
    g.add_argument("--max-detections", type=int, default=1024)
    g.add_argument("--grid-size", type=int, default=40, help="cell size [px] for new tracks")
    g.add_argument("--magsac-px", type=float, default=1.5, help="MAGSAC++ threshold [px]")
    g.add_argument("--klt", action="store_true",
                   help="follow tracks LightGlue does not match with optical flow")
    g.add_argument("--klt-max-age", type=int, default=10)

    g = p.add_argument_group("IMU")
    g.add_argument("--imu-noise", choices=("tuned", "file"), default="tuned",
                   help="tuned: the model of Basalt-VIO-Kosha v3; file: the calibration file")
    g.add_argument("--imu-noise-scale", type=float, default=1.0)
    g.add_argument("--imu-intrinsics",
                   help="imu_intrinsics.json of Basalt-VIO-Kosha's check_calibration.py")

    g = p.add_argument_group("back end (GTSAM)")
    g.add_argument("--smoother", choices=("incremental", "batch"), default="incremental",
                   help="iSAM2 or Levenberg-Marquardt fixed-lag smoother")
    g.add_argument("--lag", type=int, default=12, help="keyframes in the window")
    g.add_argument("--kf-min-gap", type=int, default=2, help="frames between keyframes, at least")
    g.add_argument("--kf-max-gap", type=int, default=6)
    g.add_argument("--kf-parallax-px", type=float, default=15.0)
    g.add_argument("--pixel-sigma", type=float, default=1.0)
    g.add_argument("--huber-px", type=float, default=2.0)
    g.add_argument("--no-mono-landmarks", action="store_true",
                   help="landmarks from the stereo head only")

    g = p.add_argument_group("loop closure")
    g.add_argument("--no-loop", action="store_true")
    g.add_argument("--loop-radius-m", type=float, default=3.0)
    g.add_argument("--loop-drift-ratio", type=float, default=0.03)
    g.add_argument("--loop-min-time-gap-s", type=float, default=10.0)
    g.add_argument("--loop-min-kf-gap", type=int, default=40, help="keyframes between the two")
    g.add_argument("--loop-min-verified", type=int, default=40, help="MAGSAC++ inliers")
    g.add_argument("--loop-min-inliers", type=int, default=25, help="PnP inliers")

    g = p.add_argument_group("evaluation")
    g.add_argument("--align", choices=("se3", "sim3"), default="se3")
    g.add_argument("--gt-sensor", choices=("auto", "cam0", "imu"), default="auto")
    g.add_argument("--gt-format", choices=("auto", "tum", "euroc"), default="auto")
    g.add_argument("--gt-max-gap-ms", type=float, default=200.0)
    g.add_argument("--relative-interval-s", type=float, default=1.0)
    g.add_argument("--map-margin-m", type=float, default=30.0)

    args = p.parse_args(argv)
    if not args.tags and not args.dataset_path:
        p.error("give a sequence name or --dataset-path")
    if args.dataset_path and len(args.tags) > 1:
        p.error("--dataset-path works with one sequence")
    args.run_name = args.run_name or time.strftime("%Y%m%d_%H%M%S")
    return args


def usable_cpu_count() -> int:
    """CPUs this process may use (a container often sees more than it gets)."""
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max":
            return max(1, int(float(quota) / float(period)))
    except (OSError, ValueError):
        pass
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return os.cpu_count() or 1


def resolve_paths(args: argparse.Namespace, tag) -> argparse.Namespace:
    args = copy.copy(args)
    if tag:
        seq = Path(args.data_root) / tag
        args.dataset_path = args.dataset_path or str(seq)
        args.calib = args.calib or str(seq / "calibration.json")
        if args.gt is None and (seq / "gt" / "pose_gt.txt").is_file():
            args.gt = str(seq / "gt" / "pose_gt.txt")
        args.output = args.output or str(Path(args.output_root) / tag / args.run_name)
    args.output = args.output or "results"
    if not args.calib:
        raise FileNotFoundError("--calib is required with --dataset-path")
    for name in ("dataset_path", "calib", "gt", "imu_intrinsics"):
        value = getattr(args, name)
        if value and not Path(value).exists():
            raise FileNotFoundError(f"--{name.replace('_', '-')}: {value} does not exist")
    return args


def save_trajectory(path: Path, t_ns, pos, quat, seconds: bool = False) -> None:
    with open(path, "w") as f:
        for t, p, q in zip(t_ns, pos, quat):
            stamp = f"{t * 1e-9:.9f}" if seconds else str(int(t))
            f.write(stamp + " " + " ".join(f"{v:.9f}" for v in (*p, *q)) + "\n")


def run_evaluation(args, est: Trajectory, gt: Trajectory, T_i_c0: np.ndarray, sensor: str):
    """Returns (result, sensor). With sensor "auto" the GT frame is the one
    with the smaller constant orientation error (cam0 and the IMU differ by a
    large fixed rotation)."""

    def run(s):
        return evaluate(est, gt, T_body_sensor=T_i_c0 if s == "cam0" else None, align=args.align,
                        max_gap_ns=int(args.gt_max_gap_ms * 1e6), delta_s=args.relative_interval_s)

    if sensor == "auto":
        trials = {s: run(s) for s in ("cam0", "imu")}
        sensor = min(trials, key=lambda s: trials[s].metrics["APE_rotation"]["median"])
        print("GT frame auto-detected: " + sensor + " (median rotation error "
              + ", ".join(f"{s}: {r.metrics['APE_rotation']['median']:.1f} deg"
                          for s, r in trials.items()) + ")")
        result = trials[sensor]
    else:
        result = run(sensor)
    result.info["gt_sensor"] = sensor
    return result, sensor


def run_sequence(args: argparse.Namespace) -> dict:
    import cv2
    import torch
    from tqdm import tqdm

    from kosha_ldso.backend import BackendConfig
    from kosha_ldso.estimator import KeyframeConfig
    from kosha_ldso.frontend import FrontendConfig
    from kosha_ldso.loop_closure import LoopConfig
    from kosha_ldso.pipeline import VioPipeline

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"LDSO-Kosha {__version__}, output folder: {out_dir}")
    with open(out_dir / "run_config.json", "w") as f:
        json.dump({"command": " ".join(sys.argv), **{k: v for k, v in sorted(vars(args).items())}},
                  f, indent=2, default=str)

    # --- calibration and data ----------------------------------------------
    rig = load_rig(args.calib, args.imu_noise, args.imu_noise_scale, stereo=not args.no_stereo)
    print(rig.describe())
    dataset = EurocDataset(args.dataset_path)
    if rig.num_cams > 1 and not dataset.stereo:
        raise FileNotFoundError(f"{dataset.root} has no cam1 folder; run with --no-stereo")
    gyro, accel = dataset.gyro, dataset.accel
    if args.imu_intrinsics:
        M, bg, ba = load_imu_intrinsics(args.imu_intrinsics)
        gyro, accel = gyro @ M.T - bg, accel - ba
        print(f"IMU intrinsics from {args.imu_intrinsics}: gyroscope bias "
              f"{np.round(np.degrees(bg), 3)} deg/s, accelerometer bias {np.round(ba, 3)} m/s^2")
    else:
        print("IMU samples are used raw (no --imu-intrinsics): the back end estimates the biases")
    imu = ImuData(dataset.imu_t_ns, gyro, accel)
    rate = 1e9 / np.median(np.diff(imu.t_ns))
    num_frames = len(dataset) if args.max_frames <= 0 else min(len(dataset), args.max_frames)

    torch.manual_seed(0)
    cpus = usable_cpu_count()
    torch.set_num_threads(cpus)
    cv2.setNumThreads(cpus)

    pipeline = VioPipeline(
        rig, imu, device=args.device,
        frontend_cfg=FrontendConfig(
            max_detections=args.max_detections, grid_size=args.grid_size,
            magsac_px_threshold=args.magsac_px, klt_fallback=args.klt,
            klt_max_age=args.klt_max_age),
        backend_cfg=BackendConfig(
            lag=args.lag, smoother=args.smoother, pixel_sigma=args.pixel_sigma,
            huber_px=args.huber_px, use_mono_landmarks=not args.no_mono_landmarks),
        keyframe_cfg=KeyframeConfig(min_gap=args.kf_min_gap, max_gap=args.kf_max_gap,
                                    parallax_px=args.kf_parallax_px),
        loop_cfg=LoopConfig(
            enable=not args.no_loop, search_radius_m=args.loop_radius_m,
            drift_ratio=args.loop_drift_ratio, min_time_gap_s=args.loop_min_time_gap_s,
            min_keyframe_gap=args.loop_min_kf_gap,
            min_verified=args.loop_min_verified, min_pnp_inliers=args.loop_min_inliers),
    )
    est = pipeline.estimator
    print(f"device: {pipeline.device}, cameras: {rig.num_cams}, frames: {num_frames} of "
          f"{len(dataset)}, IMU: {len(imu.t_ns)} samples at {rate:.0f} Hz, usable CPUs: {cpus}, "
          f"data: {dataset.root}")

    # --- frames -------------------------------------------------------------
    first = dataset.load_images(0)
    for c in range(rig.num_cams):
        h, w = first[c].shape[:2]
        if (w, h) != tuple(rig.size[c]):
            raise ValueError(f"cam{c} images are {w}x{h}, the calibration says "
                             f"{rig.size[c][0]}x{rig.size[c][1]}")

    stats = open(out_dir / "frame_stats.csv", "w", newline="")
    writer = csv.writer(stats)
    writer.writerow(["frame", "t_ns", "keyframe", "is_keyframe", "detected", "matched", "tracked",
                     "klt", "new", "stereo_matched", "stereo", "track_age", "landmarks",
                     "new_landmarks", "new_stereo_landmarks", "factors", "gated", "outliers",
                     "loops", "backend_ms"])
    sums = np.zeros(6)  # tracked, matched, klt, new, stereo matched, stereo kept
    ages, skipped, loops_total = [], 0, 0
    t_start = time.perf_counter()
    bar = tqdm(dataset.iter_images(range(num_frames), workers=args.io_workers),
               total=num_frames, unit="frame", mininterval=2.0)
    for i, images in bar:
        t_ns = int(dataset.image_t_ns[i])
        result, obs = pipeline.add_frame(t_ns, images)
        sums += (obs.num_tracked, obs.num_matched, obs.num_klt, obs.num_new,
                 obs.num_stereo_matched, obs.num_stereo)
        if np.isfinite(obs.track_age):
            ages.append(obs.track_age)
        if result is None:
            skipped += 1
            continue
        info = result.info
        loops_total += result.loops
        writer.writerow([
            i, t_ns, result.keyframe, int(result.is_keyframe), obs.num_detected, obs.num_matched,
            obs.num_tracked, obs.num_klt, obs.num_new, obs.num_stereo_matched, obs.num_stereo,
            f"{obs.track_age:.1f}", len(est.backend.landmarks),
            info.new_landmarks if info else 0, info.new_stereo if info else 0,
            info.observations if info else 0, info.gated if info else 0,
            info.outliers if info else 0, result.loops, f"{info.ms:.1f}" if info else ""])
        if i % 20 == 0:
            bar.set_postfix(kf=len(est.kf_frames), lm=len(est.backend.landmarks),
                            tracked=obs.num_tracked, stereo=obs.num_stereo, loops=loops_total,
                            resets=est.backend.num_resets)
    stats.close()
    pipeline.finish()
    elapsed = time.perf_counter() - t_start
    frames_done = max(num_frames, 1)

    # --- summary of the run -----------------------------------------------------
    t_ns, pos, quat = est.trajectory(loop_corrected=True)
    n = len(t_ns)
    if n < 3:
        raise RuntimeError(f"only {n} poses were estimated (frames outside the IMU data: {skipped})")
    be = est.backend
    front = pipeline.frontend
    print(f"{n} poses in {elapsed:.1f} s ({n / elapsed:.1f} fps), keyframes: {len(est.kf_frames)}, "
          f"frames outside the IMU data: {skipped}, sudden-motion frames: {pipeline.num_sudden}")
    print(f"time per frame [ms]: front end {1000 * pipeline.frontend_s / frames_done:.1f} ("
          + ", ".join(f"{k} {1000 * v / frames_done:.1f}" for k, v in front.timings.items())
          + f"), back end and loops {1000 * pipeline.backend_s / frames_done:.1f}")
    print(f"tracks per frame: {sums[0] / frames_done:.1f} continued "
          f"({sums[1] / frames_done:.1f} LightGlue matches before MAGSAC++, "
          f"{sums[2] / frames_done:.1f} by optical flow), {sums[3] / frames_done:.1f} new; "
          f"median track age {np.median(ages) if ages else float('nan'):.0f} frames")
    print(f"MAGSAC++: model on {front.magsac_frames} frames, too few matches on "
          f"{front.magsac_skipped}")
    if rig.num_cams > 1:
        print(f"stereo matches per frame: LightGlue {sums[4] / frames_done:.1f}, "
              f"{sums[5] / frames_done:.1f} after the epipolar check")
    print(f"landmarks: {be.total_landmarks} created, {be.total_stereo_landmarks} of them "
          f"triangulated from the stereo head; window restarts: {be.num_resets}")
    final = be.states[be.newest]
    print(f"final biases: gyroscope {np.round(np.degrees(final.bias_gyro), 3)} deg/s, "
          f"accelerometer {np.round(final.bias_acc, 3)} m/s^2; accelerometer spread at start "
          f"{est.gravity_std:.3f} m/s^2")
    loops = est.graph.loops
    attempts = len(est.closer.attempts) if est.closer else 0
    kept = [l for l in loops if not l.rejected]
    print(f"loop closure: {attempts} candidates matched, {len(loops)} accepted, "
          f"{len(loops) - len(kept)} rejected by the pose graph, "
          f"{est.graph.num_optimizations} pose-graph optimizations"
          + (f", largest correction {max(l.shift_m for l in loops):.2f} m" if loops else ""))

    # --- trajectories and map -------------------------------------------------
    v_t, v_pos, v_quat = est.trajectory(loop_corrected=False)
    save_trajectory(out_dir / "estimate.txt", t_ns, pos, quat)
    save_trajectory(out_dir / "trajectory_tum.txt", t_ns, pos, quat, seconds=True)
    save_trajectory(out_dir / "estimate_vio.txt", v_t, v_pos, v_quat)
    est.save_states_csv(str(out_dir / "states.csv"))
    est.save_loops_csv(str(out_dir / "loops.csv"))
    map_pts = np.array(be.map_points).reshape(-1, 3)
    keep = filter_map_points(map_pts, v_pos, args.map_margin_m)
    save_ply(str(out_dir / "reconstruction.ply"), map_pts[keep], height_colors(map_pts[keep]))
    print(f"reconstruction.ply: {int(keep.sum())} points ({int((~keep).sum())} outliers removed)")

    # --- evaluation against ground truth ----------------------------------------
    summary = {"sequence": Path(args.dataset_path).name, "frames": n,
               "keyframes": len(est.kf_frames), "fps": n / elapsed, "loops": len(kept),
               "loop_candidates": attempts, "resets": be.num_resets,
               "landmarks": be.total_landmarks, "stereo_landmarks": be.total_stereo_landmarks,
               "output": str(out_dir)}
    if not args.gt:
        print("no ground truth: skipping metrics.csv and trajectory_plot.png")
        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        return summary
    gt = load_trajectory(args.gt, args.gt_format)
    T_i_c0 = rig.T_b_c[0]
    result, sensor = run_evaluation(args, Trajectory(t_ns, pos, quat), gt, T_i_c0, args.gt_sensor)
    result_vio, _ = run_evaluation(args, Trajectory(v_t, v_pos, v_quat), gt, T_i_c0, sensor)
    write_metrics_csv(result, str(out_dir / "metrics.csv"))
    write_metrics_csv(result_vio, str(out_dir / "metrics_vio.csv"))
    print(f"{'':13s} {'':5s} {'with loop closure':>26s}   {'smoother only':>26s}")
    print(f"{'':13s} {'':5s} {'rmse':>8s} {'mean':>8s} {'median':>8s}   "
          f"{'rmse':>8s} {'mean':>8s} {'median':>8s}")
    for name, s in result.metrics.items():
        v = result_vio.metrics[name]
        print(f"{name:13s} [{result.units[name]:3s}] {s['rmse']:8.4f} {s['mean']:8.4f} "
              f"{s['median']:8.4f}   {v['rmse']:8.4f} {v['mean']:8.4f} {v['median']:8.4f}")
    # the part of the ground truth this run covers
    lo, hi = max(t_ns[0], gt.t_ns[0]), min(t_ns[-1], gt.t_ns[-1])
    e_sel = (t_ns >= lo) & (t_ns <= hi)
    g_sel = (gt.t_ns >= lo) & (gt.t_ns <= hi)
    path_m = float(np.linalg.norm(np.diff(gt.pos[g_sel], axis=0), axis=1).sum())
    print(f"alignment: {args.align}, scale {result.scale:.4f}, {result.num_matched} of "
          f"{result.num_gt} GT poses evaluated, GT path of this part {path_m:.1f} m")
    ate = result.metrics["ATE"]
    plot_trajectories(
        str(out_dir / "trajectory_plot.png"), result.est_aligned[e_sel], gt.pos[g_sel],
        title=(f"Estimate vs ground truth ({args.align} aligned)  -  "
               f"ATE rmse {ate['rmse']:.3f} m, median {ate['median']:.3f} m"))
    for name in result.metrics:
        summary[name] = result.metrics[name]["rmse"]
        summary[name + "_vio"] = result_vio.metrics[name]["rmse"]
    summary.update(gt_sensor=sensor, gt_path_m=path_m, alignment=args.align)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"results written to {out_dir.resolve()}")
    return summary


def main() -> int:
    args = parse_args()
    failed = []
    for tag in (args.tags or [None]):
        print(f"\n=== {tag or args.dataset_path}")
        try:
            run_sequence(resolve_paths(args, tag))
        except Exception:
            traceback.print_exc()
            failed.append(tag or args.dataset_path)
    if failed:
        print(f"FAILED: {failed}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
