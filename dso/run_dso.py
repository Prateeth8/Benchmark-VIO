#!/usr/bin/env python3
"""DSO with a DISK + LightGlue + MAGSAC++ front end, the IMU and a GTSAM
visual-inertial back end with loop closures, on a stereo + IMU sequence
(LaMAria or EuRoC ASL folder). Writes the trajectories, their comparison with
the ground truth, the sparse map and a video.

Usage (sequence names are folders under --data-root):
    python run_dso.py R_01_easy                     one sequence
    python run_dso.py R_01_easy --max-frames 1000   the first 1000 frames
    python run_dso.py R_01_easy R_02_easy R_03_easy several sequences
    python run_dso.py all                           every sequence in --data-root

    reads   <data-root>/<tag>/{cam0,cam1,imu0,calibration.json,gt/pose_gt.txt}
    writes  <output-root>/<tag>/<run-name>/   (run-name: date_time unless
                                               --run-name is given)

Explicit paths instead of a tag:
    python run_dso.py --dataset-path <dir with cam0,cam1,imu0> \
        --calib <calibration.json> --gt <pose file> --output <dir>

Options may be written with '-' or '_' (--max-frames or --max_frames).

Outputs:
    estimate.txt             final trajectory (sliding window + pose graph with
                             the loop closures): timestamp[ns] tx ty tz qx qy qz qw
                             (world_from_imu)
    estimate_online.txt      what was known when each frame arrived (no loop
                             closures, no later corrections)
    dso_trajectory.txt       DSO alone (one camera, own unit of length)
    metrics.csv              ATE, APE rotation, RTE, RRE of estimate.txt
    metrics_online.csv       ... of estimate_online.txt
    metrics_dso.csv          ... of dso_trajectory.txt (similarity alignment)
    summary.json             the numbers of this run in one file
    trajectory_plot.png      x-z, y-z, x-y and 3D: final estimate vs ground truth
    reconstruction.ply       sparse 3D map (landmarks of the back end)
    tracking_video.mp4       tracked keypoints + camera motion / map growth
    trajectory_tum.txt       final trajectory, timestamps in seconds
    states.csv               per frame: pose, velocity, gyro and accelerometer bias
    keyframe_states.csv      per keyframe: window pose, final pose, velocity, biases
    frame_stats.csv          per frame: track counts, DSO, back end, time per stage
    keyframes.csv            keyframes chosen by the keyframe initializer
    loop_candidates.csv      loop-closure candidates (MixVPR + geometric check)
    loops.csv                candidates that reached the pose computation (PnP)
    failure_report.txt       where the run fails against the GT (with
    failure_segments.csv     failure_plot.png; see kosha_dso/diagnose.py)
    run_config.json          the options this run used
    basalt_calib.json        the calibration in Basalt's format (as used by
                             Basalt-VIO-Kosha, for a side-by-side comparison)
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from kosha_dso.version import VERSION

# RunPod layout (the same data folder as Basalt-VIO-Kosha)
DEFAULT_DATA_ROOT = "/workspace/prateeth/lamaria/data/training"
DEFAULT_OUTPUT_ROOT = "/workspace/prateeth/lamaria/benchmark-vio-out/dso/" + VERSION


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="DSO + DISK / LightGlue / MAGSAC++ front end + IMU + GTSAM back end")
    p.add_argument("tags", nargs="*", metavar="TAG",
                   help="sequence name(s) under --data-root, e.g. R_01_easy; "
                        "'all' runs every sequence found there")
    p.add_argument("--tag", action="append", default=[],
                   help="same as the positional TAG (may be repeated)")
    p.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    p.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--dataset-path", default=None,
                   help="folder with cam0, cam1, imu0 (default: <data-root>/<tag>)")
    p.add_argument("--calib", default=None,
                   help="LaMAria pinhole calibration JSON or a Basalt calibration "
                        "JSON (default: <data-root>/<tag>/calibration.json)")
    p.add_argument("--run-name", default=None,
                   help="results go to <output-root>/<tag>/<run-name> (default: "
                        "date_time, so earlier results are never overwritten)")
    p.add_argument("--output", default=None,
                   help="exact output folder (overrides --output-root/--run-name)")

    g = p.add_argument_group("ground truth / evaluation")
    g.add_argument("--gt", default=None,
                   help="ground-truth trajectory (default: <data-root>/<tag>/gt/pose_gt.txt)")
    g.add_argument("--gt-format", choices=["auto", "tum", "euroc"], default="auto")
    g.add_argument("--gt-sensor", choices=["auto", "cam0", "imu"], default="auto",
                   help="sensor the GT poses refer to; auto picks the one whose "
                        "orientation agrees with the estimate")
    g.add_argument("--align", choices=["se3", "sim3"], default="se3",
                   help="alignment of the estimate to the GT (DSO alone is "
                        "always aligned with sim3: it has no metric scale)")
    g.add_argument("--gt-max-gap-ms", type=float, default=200.0)
    g.add_argument("--relative-interval-s", type=float, default=1.0,
                   help="time interval for the relative errors (RTE, RRE)")

    g = p.add_argument_group("pipeline")
    g.add_argument("--device", default=None, help="cuda / cuda:0 / cpu (default: auto)")
    g.add_argument("--max-frames", type=int, default=0, help="0 = all frames")
    g.add_argument("--start-frame", type=int, default=0, help="skip this many frames")
    g.add_argument("--io-workers", type=int, default=16,
                   help="threads that read images ahead of the pipeline; 1 = off")

    g = p.add_argument_group("front end (DISK + LightGlue + MAGSAC++)")
    g.add_argument("--max-detections", type=int, default=1024, help="DISK keypoints per image")
    g.add_argument("--grid-size", type=int, default=40,
                   help="tracks for the back end: at most one new track per cell of this size")
    g.add_argument("--no-klt", action="store_true",
                   help="do not continue unmatched tracks with optical flow")
    g.add_argument("--klt-max-age", type=int, default=10)
    g.add_argument("--magsac-px", type=float, default=1.5,
                   help="MAGSAC++ epipolar threshold in pixels")
    g.add_argument("--no-preprocess", action="store_true",
                   help="feed the raw images to the detector (no CLAHE, bilateral "
                        "filter, unsharp mask)")
    g.add_argument("--stereo", choices=["both", "sgbm", "lightglue"], default="both",
                   help="cam1 positions of the cam0 tracks: LightGlue matches, "
                        "dense stereo (rectification + SGBM), or both")

    g = p.add_argument_group("DSO")
    g.add_argument("--no-dso", action="store_true",
                   help="leave DSO out: front end and GTSAM back end only (also "
                        "runs without the compiled pydso module)")
    g.add_argument("--dso-points", choices=["disk", "hybrid", "dso"], default="disk",
                   help="where DSO places its points: on the DISK keypoints, on "
                        "the keypoints plus its own gradient-based selection, or "
                        "its own selection only (original DSO)")
    g.add_argument("--dso-preset", type=int, choices=[0, 2], default=0,
                   help="0: 2000 points, 5-7 keyframes; 2: 800 points, 4-6 keyframes")
    g.add_argument("--no-dso-prior", action="store_true",
                   help="DSO's image alignment starts from its constant-velocity "
                        "guess only (original DSO)")
    g.add_argument("--no-dso-factors", action="store_true",
                   help="run DSO but do not give its relative poses to the back end")
    g.add_argument("--dso-verbose", action="store_true", help="print DSO's own messages")

    g = p.add_argument_group("IMU and GTSAM back end")
    g.add_argument("--imu-noise", choices=["tuned", "datasheet"], default="tuned",
                   help="tuned: the noise model Basalt-VIO-Kosha runs with; "
                        "datasheet: the densities of the calibration file")
    g.add_argument("--imu-noise-scale", type=float, default=1.0)
    g.add_argument("--imu-intrinsics", default=None,
                   help="imu_intrinsics.json written by Basalt-VIO-Kosha's "
                        "check_calibration.py: corrects the raw IMU samples")
    g.add_argument("--window", type=int, default=12, help="keyframes that are optimized")
    g.add_argument("--fixed-window", type=int, default=10,
                   help="older keyframes kept in the graph with their poses held")
    g.add_argument("--kf-max-gap", type=int, default=8,
                   help="a back-end keyframe at least every this many frames")
    g.add_argument("--pixel-sigma", type=float, default=1.0)
    g.add_argument("--stereo-only-landmarks", action="store_true",
                   help="landmarks from the stereo head only (default: tracks "
                        "outside the shared view are triangulated over time)")
    g.add_argument("--gravity", type=float, default=9.81)

    g = p.add_argument_group("loop closures (MixVPR -> LightGlue -> MAGSAC++ -> PnP)")
    g.add_argument("--no-loops", action="store_true",
                   help="no place recognition and no loop closures (no MixVPR weights needed)")
    g.add_argument("--vpr-weights", default=None,
                   help="MixVPR checkpoint (default: weights/mixvpr_resnet50_4096.ckpt "
                        "in this folder, downloaded on first use)")
    g.add_argument("--vpr-rotate-deg", type=int, choices=[0, 90, 180, 270], default=0)
    g.add_argument("--kf-window", type=int, default=10)
    g.add_argument("--kf-overlap", type=float, default=0.35)
    g.add_argument("--kf-min-gap", type=int, default=5)
    g.add_argument("--kf-max-gap-vpr", type=int, default=30)
    g.add_argument("--loop-top-k", type=int, default=3)
    g.add_argument("--loop-similarity", type=float, default=0.35)
    g.add_argument("--loop-min-time-gap-s", type=float, default=15.0)
    g.add_argument("--loop-min-inliers", type=int, default=30,
                   help="MAGSAC++ inliers of a verified candidate")
    g.add_argument("--loop-min-pnp-inliers", type=int, default=20,
                   help="PnP inliers of an accepted loop closure")
    g.add_argument("--loop-gt-radius-m", type=float, default=3.0)

    g = p.add_argument_group("outputs")
    g.add_argument("--video-seconds", type=float, default=60.0)
    g.add_argument("--no-video", action="store_true")
    g.add_argument("--map-margin-m", type=float, default=30.0,
                   help="drop map points farther than this outside the trajectory bounds")
    args = p.parse_args(_normalize_argv(sys.argv[1:]))

    tags = list(args.tags) + list(args.tag)
    if "all" in tags:
        root = Path(args.data_root)
        if not root.is_dir():
            p.error(f"--data-root: {root} does not exist")
        tags = sorted(d.name for d in root.iterdir() if (d / "cam0").is_dir())
        if not tags:
            p.error(f"no sequences (folders with cam0/) found in {root}")
    args.tags = tags
    args.run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    args.command = " ".join(sys.argv)
    args.pipeline_version = VERSION

    explicit = args.dataset_path or args.calib or args.output or args.gt
    if len(tags) > 1 and explicit:
        p.error("--dataset-path/--calib/--gt/--output apply to a single sequence")
    if not tags and not (args.dataset_path and args.calib):
        p.error("give a sequence name (e.g. R_01_easy), or both --dataset-path and --calib")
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
    """CPUs this process may really use (a pod sees all cores of the machine
    but is limited to its quota)."""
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


def _num(value: float, digits: int = 3) -> str:
    """CSV cell: empty for NaN."""
    return f"{value:.{digits}f}" if value is not None and np.isfinite(value) else ""


def load_imu_intrinsics(path: str):
    """imu_intrinsics.json -> (gyro matrix 3x3, gyro bias, accel bias)."""
    with open(path) as f:
        d = json.load(f)
    M = np.asarray(d.get("gyro_matrix", np.eye(3)), dtype=np.float64).reshape(3, 3)
    bg = np.asarray(d.get("gyro_bias", [0, 0, 0]), dtype=np.float64).reshape(3)
    ba = np.asarray(d.get("accel_bias", [0, 0, 0]), dtype=np.float64).reshape(3)
    if not (np.isfinite(M).all() and np.isfinite(bg).all() and np.isfinite(ba).all()):
        raise ValueError(f"{path}: values are not finite")
    if np.abs(M - np.eye(3)).max() > 0.1 or np.abs(bg).max() > 0.2 or np.abs(ba).max() > 3.0:
        raise ValueError(f"{path}: implausible IMU intrinsics")
    return M, bg, ba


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
    for name in ("dataset_path", "calib", "gt", "imu_intrinsics"):
        value = getattr(args, name)
        if value and not Path(value).exists():
            raise FileNotFoundError(f"--{name.replace('_', '-')}: {value} does not exist")
    return args


def poses_to_arrays(T: np.ndarray):
    """(N,4,4) -> positions (N,3), quaternions xyzw (N,4)."""
    if len(T) == 0:
        return np.zeros((0, 3)), np.zeros((0, 4))
    return T[:, :3, 3].copy(), Rotation.from_matrix(T[:, :3, :3]).as_quat()


def save_trajectory_ns(path, t_ns, pos, quat) -> None:
    """``timestamp[ns] tx ty tz qx qy qz qw`` (world_from_imu), the LaMAria
    submission format."""
    with open(path, "w") as f:
        for t, p, q in zip(t_ns, pos, quat):
            f.write(f"{int(t)} {p[0]:.9f} {p[1]:.9f} {p[2]:.9f} "
                    f"{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")


def save_trajectory_tum(path, t_ns, pos, quat) -> None:
    with open(path, "w") as f:
        f.write("# timestamp tx ty tz qx qy qz qw\n")
        for t, p, q in zip(t_ns, pos, quat):
            f.write(f"{int(t) / 1e9:.9f} {p[0]:.9f} {p[1]:.9f} {p[2]:.9f} "
                    f"{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")


def pair_distances(t_ns, pos, t_a, t_b, max_gap_ns: int = 500_000_000) -> np.ndarray:
    """Distance between the positions of a trajectory at times t_a and t_b
    (linear interpolation). NaN where the trajectory does not cover a time."""
    t_ns = np.asarray(t_ns, dtype=np.int64)
    pos = np.asarray(pos, dtype=np.float64)
    out = np.full(len(t_a), np.nan)
    if len(t_ns) < 2:
        return out
    t0 = int(t_ns[0])
    rel = (t_ns - t0).astype(np.float64)

    def at(t):
        t = np.asarray(t, dtype=np.int64)
        p = np.stack([np.interp((t - t0).astype(np.float64), rel, pos[:, k])
                      for k in range(3)], axis=1)
        hi = np.clip(np.searchsorted(t_ns, t, side="left"), 1, len(t_ns) - 1)
        ok = (t >= t_ns[0]) & (t <= t_ns[-1]) & (t_ns[hi] - t_ns[hi - 1] <= max_gap_ns)
        return p, ok

    pa, oka = at(t_a)
    pb, okb = at(t_b)
    ok = oka & okb
    out[ok] = np.linalg.norm(pa[ok] - pb[ok], axis=1)
    return out


def run_sequence(args: argparse.Namespace) -> dict:
    # imported here: --help and argument errors do not need torch or GTSAM
    import torch

    from kosha_dso.backend import BackendConfig
    from kosha_dso.calibration import load_calibration
    from kosha_dso.dataset import EurocDataset
    from kosha_dso.diagnose import diagnose_run
    from kosha_dso.dso import DsoConfig
    from kosha_dso.evaluation import Trajectory, evaluate, load_trajectory, write_metrics_csv
    from kosha_dso.frontend import FrontendConfig
    from kosha_dso.keyframes import KeyframeConfig
    from kosha_dso.lamaria import convert_calibration, is_basalt_calibration
    from kosha_dso.loop import LoopConfig
    from kosha_dso.pipeline import DsoVioPipeline
    from kosha_dso.preprocess import PreprocessConfig
    from kosha_dso.stereo import StereoConfig
    from kosha_dso.visualization import (
        VideoRecorder, filter_map_points, height_colors, plot_trajectories, save_ply)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"pipeline dso-{VERSION}, output folder: {out_dir}")
    with open(out_dir / "run_config.json", "w") as f:
        json.dump({k: v for k, v in sorted(vars(args).items())}, f, indent=2, default=str)

    # --- calibration -------------------------------------------------------------
    rig, imu_noise = load_calibration(args.calib, args.imu_noise, args.imu_noise_scale)
    print(f"calibration {args.calib}: {rig.describe()}")
    print(f"IMU noise model ({args.imu_noise}, x{args.imu_noise_scale:g}): accelerometer "
          f"{imu_noise.accel_noise_density:.2e}, gyroscope {imu_noise.gyro_noise_density:.2e}, "
          f"bias random walks {imu_noise.accel_random_walk:.2e} / "
          f"{imu_noise.gyro_random_walk:.2e}")
    # the same calibration in Basalt's format (failure analysis, comparison)
    if is_basalt_calibration(args.calib):
        (out_dir / "basalt_calib.json").write_text(Path(args.calib).read_text())
    else:
        convert_calibration(args.calib, str(out_dir / "basalt_calib.json"),
                            args.imu_noise_scale, args.imu_noise)
    T_i_c0 = rig.T_i_c(0)

    # --- data -----------------------------------------------------------------------
    dataset = EurocDataset(args.dataset_path)
    first = max(0, args.start_frame)
    last = len(dataset) if args.max_frames <= 0 else min(len(dataset), first + args.max_frames)
    num_frames = last - first
    if num_frames <= 0:
        raise ValueError(f"no frames to process (sequence has {len(dataset)})")
    if args.imu_intrinsics:
        M, bg, ba = load_imu_intrinsics(args.imu_intrinsics)
        dataset.gyro = np.ascontiguousarray(dataset.gyro @ M.T - bg)
        dataset.accel = np.ascontiguousarray(dataset.accel - ba)
        print(f"IMU intrinsics from {args.imu_intrinsics}: gyroscope bias "
              f"{np.round(np.degrees(bg), 3)} deg/s, accelerometer bias {np.round(ba, 3)} m/s^2")
    else:
        print("IMU samples are used raw (no --imu-intrinsics): the back end estimates the biases")
    frame_dt = np.diff(dataset.image_t_ns[first:last]).astype(np.float64) * 1e-9
    fps_data = 1.0 / np.median(frame_dt) if len(frame_dt) else float("nan")
    imu_rate = 1e9 / np.median(np.diff(dataset.imu_t_ns)) if len(dataset.imu_t_ns) > 1 else 0.0
    print(f"frames: {num_frames} of {len(dataset)} at {fps_data:.1f} Hz, "
          f"IMU: {len(dataset.imu_t_ns)} samples at {imu_rate:.0f} Hz, data: {dataset.root}")

    torch.manual_seed(0)
    cpus = usable_cpu_count()
    torch.set_num_threads(cpus)
    cv2.setNumThreads(cpus)
    print(f"usable CPUs: {cpus} (of {os.cpu_count()} visible)")

    use_dso = not args.no_dso
    pipeline = DsoVioPipeline(
        rig, imu_noise,
        device=args.device,
        preprocess_cfg=PreprocessConfig(enable=not args.no_preprocess),
        frontend_cfg=FrontendConfig(
            max_detections=args.max_detections, grid_size=args.grid_size,
            klt_fallback=not args.no_klt, klt_max_age=args.klt_max_age,
            magsac_px_threshold=args.magsac_px),
        stereo_cfg=StereoConfig(mode=args.stereo),
        backend_cfg=BackendConfig(
            free_keyframes=args.window, fixed_keyframes=args.fixed_window,
            pixel_sigma=args.pixel_sigma, stereo_only=args.stereo_only_landmarks,
            gravity=args.gravity, use_dso=use_dso and not args.no_dso_factors),
        dso_cfg=DsoConfig(
            point_mode=args.dso_points, preset=args.dso_preset,
            use_motion_prior=not args.no_dso_prior,
            quiet=not args.dso_verbose) if use_dso else None,
        keyframe_cfg=None if args.no_loops else KeyframeConfig(
            window_size=args.kf_window, overlap_thresh=args.kf_overlap,
            min_gap_frames=args.kf_min_gap, max_gap_frames=args.kf_max_gap_vpr,
            top_k=args.loop_top_k, similarity_thresh=args.loop_similarity,
            min_time_gap_s=args.loop_min_time_gap_s, min_inliers=args.loop_min_inliers),
        loop_cfg=LoopConfig(min_inliers=args.loop_min_pnp_inliers),
        vpr_weights=args.vpr_weights, vpr_rotate_deg=args.vpr_rotate_deg,
        kf_max_gap=args.kf_max_gap,
    )
    pipeline.set_imu(dataset.imu_t_ns, dataset.accel, dataset.gyro)
    backend, keyframer, dso = pipeline.backend, pipeline.keyframer, pipeline.dso
    print(f"device: {pipeline.device}, cameras: {pipeline.num_cams}")
    print("front end: DISK + LightGlue + MAGSAC++, stereo depth: " + pipeline.frontend.stereo_note)
    print("DSO: " + (dso.describe() if dso else "off (--no-dso)"))
    print(f"back end: GTSAM, window {args.window} + {args.fixed_window} held keyframes, "
          f"DSO relative poses: {'on' if backend.cfg.use_dso else 'off'}, "
          f"landmarks: {'stereo head only' if args.stereo_only_landmarks else 'stereo head + over time'}")
    print("loop closures: " + (f"MixVPR {pipeline.vpr.dim}-d -> LightGlue -> MAGSAC++ -> PnP"
                               if keyframer else "off (--no-loops)"))

    recorder = None if args.no_video else VideoRecorder(num_frames, args.video_seconds)

    # --- run ----------------------------------------------------------------------------
    imu_t = dataset.imu_t_ns
    num_sudden = 0
    track_sum = np.zeros(4)  # tracked, LightGlue matches, optical flow, new
    stereo_sum = np.zeros(2)
    track_ages, stereo_depth = [], []
    dso_tracked = dso_kfs = 0
    load_s = 0.0
    start = time.time()

    def stage_totals():
        return {"image_load": load_s, **pipeline.frontend.timings, **pipeline.timings,
                **{"backend_" + k: v for k, v in backend.timings.items()}}

    stage_names = list(stage_totals())
    stats_file = open(out_dir / "frame_stats.csv", "w", buffering=1)
    stats_file.write(
        "frame,t_ns,detected,tracked,matched,klt,track_age,new,stereo,stereo_lightglue,"
        "stereo_dense,stereo_agree_px,stereo_depth_m,noise_sigma,sudden_motion,"
        "keyframe,loop_candidates,loop_verified,loops_accepted,"
        "dso_tracked,dso_keyframe,dso_epoch,dso_points,dso_scale,"
        "backend_keyframe,landmarks,factors,optimize_ms,"
        + ",".join(f"{k}_ms" for k in stage_names) + ",total_ms\n")
    prev_stage = {k: 0.0 for k in stage_names}

    loader = dataset.iter_images(range(first, last), workers=args.io_workers)
    progress = tqdm(range(first, last), unit="frame")
    frames_done = 0
    for i in progress:
        t_ns = int(dataset.image_t_ns[i])
        t_frame = time.perf_counter()
        if t_ns > imu_t[-1]:
            print(f"\nIMU data ends before frame {i}; stopping.")
            break

        t_load = time.perf_counter()
        _, images = next(loader)  # read ahead by background threads
        load_s += time.perf_counter() - t_load
        state = pipeline.add_frame(t_ns, images)
        frames_done += 1

        pre, obs = pipeline.last_preprocess, pipeline.last_observations
        kf, d = pipeline.last_keyframe, pipeline.last_dso
        num_sudden += int(pre.sudden_motion)
        stereo_sum += np.array([obs.num_stereo_lightglue, obs.num_stereo_dense])
        track_sum += np.array([obs.num_tracked, obs.num_matched, obs.num_klt, obs.num_new])
        if np.isfinite(obs.track_age):
            track_ages.append(obs.track_age)
        if np.isfinite(obs.stereo_depth_m):
            stereo_depth.append(obs.stereo_depth_m)
        if d is not None:
            dso_tracked += int(d.tracked)
            dso_kfs += int(d.is_keyframe)
        if recorder:
            recorder.observe(frames_done - 1, t_ns, obs)

        total = stage_totals()
        ms = {k: 1000.0 * (total[k] - prev_stage[k]) for k in stage_names}
        prev_stage = total
        total_ms = 1000.0 * (time.perf_counter() - t_frame)
        slowest = max(ms, key=ms.get)
        noise = pre.noise_sigma[0] if pre.noise_sigma else float("nan")
        stats_file.write(
            f"{i},{t_ns},{obs.num_detected},{obs.num_tracked},{obs.num_matched},"
            f"{obs.num_klt},{_num(obs.track_age, 1)},{obs.num_new},"
            f"{obs.num_stereo},{obs.num_stereo_lightglue},{obs.num_stereo_dense},"
            f"{_num(obs.stereo_agree_px)},{_num(obs.stereo_depth_m)},"
            f"{_num(noise, 5)},{int(pre.sudden_motion)},"
            f"{int(kf.is_keyframe)},{len(kf.candidates)},{kf.num_verified},{pipeline.last_loops},"
            f"{int(d.tracked) if d else ''},{int(d.is_keyframe) if d else ''},"
            f"{d.epoch if d else ''},{d.num_points if d else ''},{_num(backend.dso_scale, 5)},"
            f"{int(state.is_keyframe)},{state.num_landmarks},{state.num_factors},"
            f"{state.optimize_ms:.1f},"
            + ",".join(f"{ms[k]:.1f}" for k in stage_names) + f",{total_ms:.1f}\n")
        progress.set_postfix(
            tracked=obs.num_tracked, stereo=obs.num_stereo,
            dso=("-" if d is None else ("ok" if d.tracked else "init" if not d.initialized else "lost")),
            kf=len(backend.keyframes), lm=state.num_landmarks if state.is_keyframe else "",
            loops=backend.stats["loops"], slowest=f"{slowest} {ms[slowest]:.0f}ms")

    loader.close()
    stats_file.close()
    if frames_done == 0:
        raise RuntimeError("no frame was processed")
    pipeline.finish()
    elapsed = time.time() - start
    print(f"{frames_done} frames in {elapsed:.1f}s ({frames_done / max(elapsed, 1e-9):.1f} fps), "
          f"sudden-motion frames: {num_sudden}")
    stages = stage_totals()
    print("time per frame [ms]: " + ", ".join(
        f"{k} {1000.0 * v / frames_done:.1f}" for k, v in stages.items()))
    print(f"tracks per frame: {track_sum[0] / frames_done:.1f} continued "
          f"({track_sum[1] / frames_done:.1f} LightGlue matches before MAGSAC++, "
          f"{track_sum[2] / frames_done:.1f} by optical flow), {track_sum[3] / frames_done:.1f} new; "
          f"median track age {np.median(track_ages) if track_ages else float('nan'):.0f} frames")
    if pipeline.num_cams > 1:
        line = (f"stereo matches per frame: LightGlue {stereo_sum[0] / frames_done:.1f}, "
                f"added by dense stereo {stereo_sum[1] / frames_done:.1f}")
        if stereo_depth:
            line += f"; median depth of the dense matches {np.median(stereo_depth):.2f} m"
        print(line)
    dso_stats = {}
    if dso:
        dso_stats = dso.statistics()
        print(f"DSO: tracked {dso_tracked} of {frames_done} frames, {dso_kfs} keyframes, "
              f"{dso_stats['resets']} restarts; new points on DISK keypoints "
              f"{dso_stats['points_on_keypoints']}, by its own selector "
              f"{dso_stats['points_by_selector']}")
        print(f"DSO image alignment: started from the front-end motion on "
              f"{dso_stats['prior_used']} frames (rotation from the essential matrix "
              f"{dso_stats['prior_from_matches']}, from the gyroscope "
              f"{dso_stats['prior_from_gyro']}); that start gave the result on "
              f"{dso_stats['prior_won']}")
    bs = backend.stats
    print(f"back end: {bs['keyframes']} keyframes; landmarks from the stereo head "
          f"{bs['landmarks_stereo']}, triangulated over time {bs['landmarks_mono']}, "
          f"removed {bs['landmarks_removed']}; outlier observations {bs['observations_removed']}; "
          f"failed optimizations {bs['optimizations_failed']}, discarded results "
          f"{bs['results_discarded']}")
    if dso:
        used = bs["dso_edges"] - bs["dso_edges_dropped"]
        print(f"DSO relative poses: {bs['dso_edges']} from DSO, {used} in the graph "
              f"({bs['dso_edges_rotation_only']} with rotation only), metres per DSO unit "
              f"at the end: {backend.dso_scale:.4f}")
    if keyframer:
        keyframer.save_keyframes_csv(str(out_dir / "keyframes.csv"))
        keyframer.save_candidates_csv(str(out_dir / "loop_candidates.csv"))
        print(f"loop closures: {len(keyframer.keyframes)} place-recognition keyframes, "
              f"{len(keyframer.candidates)} candidates, "
              f"{sum(c.verified for c in keyframer.candidates)} verified (MAGSAC++), "
              f"{bs['loops']} with a pose (PnP), {backend.loops_rejected} of those rejected "
              f"by the pose graph")
        with open(out_dir / "loops.csv", "w") as f:
            f.write("query_frame,match_frame,query_t_ns,match_t_ns,matches,inliers,"
                    "points_3d,pnp_inliers,accepted,translation_m,rotation_deg\n")
            for e in pipeline.loop_log:
                f.write(f"{e['query_frame']},{e['match_frame']},{e['query_t_ns']},"
                        f"{e['match_t_ns']},{e['matches']},{e['inliers']},{e['points_3d']},"
                        f"{e['pnp_inliers']},{int(e['accepted'])},"
                        f"{_num(e['translation_m'])},{_num(e['rotation_deg'])}\n")

    # --- trajectories ---------------------------------------------------------------------
    fin_t, fin_T = backend.final_trajectory()
    onl_t, onl_T = backend.online_trajectory()
    fin_p, fin_q = poses_to_arrays(fin_T)
    onl_p, onl_q = poses_to_arrays(onl_T)
    save_trajectory_ns(out_dir / "estimate.txt", fin_t, fin_p, fin_q)
    save_trajectory_tum(out_dir / "trajectory_tum.txt", fin_t, fin_p, fin_q)
    save_trajectory_ns(out_dir / "estimate_online.txt", onl_t, onl_p, onl_q)
    with open(out_dir / "states.csv", "w") as f:
        f.write("#t_ns,tx,ty,tz,qx,qy,qz,qw,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz\n")
        for s, p, q in zip(backend.frames, onl_p, onl_q):
            vals = np.concatenate((p, q, s.vel, s.bias_gyro, s.bias_accel))
            f.write(f"{s.t_ns}," + ",".join(f"{v:.9f}" for v in vals) + "\n")
    with open(out_dir / "keyframe_states.csv", "w") as f:
        f.write("#t_ns,frame,tx,ty,tz,qx,qy,qz,qw,final_tx,final_ty,final_tz,final_qx,"
                "final_qy,final_qz,final_qw,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz\n")
        for s in backend.keyframe_states():
            Tw, Tf = s["T_w_b"], s["T_w_b_final"]
            vals = np.concatenate((
                Tw[:3, 3], Rotation.from_matrix(Tw[:3, :3]).as_quat(),
                Tf[:3, 3], Rotation.from_matrix(Tf[:3, :3]).as_quat(),
                s["vel"], s["bias_gyro"], s["bias_accel"]))
            f.write(f"{s['t_ns']},{s['frame_id']}," + ",".join(f"{v:.9f}" for v in vals) + "\n")
    dso_poses = 0
    if dso:
        dso_poses = dso.save_trajectory(str(out_dir / "dso_trajectory.txt"),
                                        np.linalg.inv(T_i_c0))

    # --- sparse map ---------------------------------------------------------------------------
    map_pts, map_seen = backend.map_points()
    keep = filter_map_points(map_pts, fin_p, args.map_margin_m)
    map_pts, map_seen = map_pts[keep], map_seen[keep]
    save_ply(str(out_dir / "reconstruction.ply"), map_pts, height_colors(map_pts))
    print(f"reconstruction.ply: {len(map_pts)} points ({int((~keep).sum())} outliers removed)")

    # --- evaluation against ground truth ----------------------------------------------------------
    summary = {
        "sequence": Path(args.dataset_path).name, "output": str(out_dir),
        "pipeline": "dso-" + VERSION, "frames": frames_done, "seconds": round(elapsed, 1),
        "fps": round(frames_done / max(elapsed, 1e-9), 2),
        "dso": bool(dso), "dso_factors": bool(backend.cfg.use_dso),
        "dso_points": args.dso_points if dso else None,
        "dso_tracked_frames": dso_tracked, "dso_keyframes": dso_kfs,
        "dso_restarts": dso_stats.get("resets", 0),
        "backend_keyframes": bs["keyframes"], "landmarks_stereo": bs["landmarks_stereo"],
        "landmarks_mono": bs["landmarks_mono"],
        "loops_accepted": bs["loops"] - backend.loops_rejected,
        "metrics": {},
    }
    result, gt = None, None
    if args.gt:
        gt = load_trajectory(args.gt, args.gt_format)
        max_gap = int(args.gt_max_gap_ms * 1e6)

        def run_eval(t, p, q, sensor, align, rotation_only=False):
            T_bs = None
            if sensor == "cam0":
                T_bs = T_i_c0.copy()
                if rotation_only:  # a trajectory without metric scale
                    T_bs[:3, 3] = 0.0
            return evaluate(Trajectory(t, p, q), gt, T_body_sensor=T_bs, align=align,
                            max_gap_ns=max_gap, delta_s=args.relative_interval_s)

        gt_sensor = args.gt_sensor
        if gt_sensor == "auto":
            # cam0 and the IMU differ by a large fixed rotation, so the wrong
            # choice shows up as a constant orientation error of that size
            try:
                trials = {s: run_eval(fin_t, fin_p, fin_q, s, args.align)
                          for s in ("cam0", "imu")}
            except ValueError as exc:
                print(f"the estimate cannot be compared with the ground truth: {exc}")
                trials = {}
            gt_sensor = "imu"
            if trials:
                gt_sensor = min(trials, key=lambda s: trials[s].metrics["APE_rotation"]["median"])
                print("GT frame auto-detected: " + gt_sensor + " (median rotation error "
                      + ", ".join(f"{s}: {r.metrics['APE_rotation']['median']:.1f} deg"
                                  for s, r in trials.items()) + ")")
        summary["gt_sensor"] = gt_sensor

        def report(name, label, t, p, q, align, rotation_only=False):
            try:
                r = run_eval(t, p, q, gt_sensor, align, rotation_only)
            except ValueError as exc:
                print(f"{label}: not evaluated ({exc})")
                return None
            r.info["gt_sensor"] = gt_sensor
            write_metrics_csv(r, str(out_dir / name))
            print(f"--- {label} ({align} alignment, scale {r.scale:.4f}, "
                  f"{r.num_matched} GT poses)")
            for metric, s in r.metrics.items():
                print(f"{metric:13s} [{r.units[metric]:3s}] rmse {s['rmse']:.4f}  "
                      f"mean {s['mean']:.4f}  median {s['median']:.4f}")
            summary["metrics"][name[:-4]] = {
                "alignment": align, "scale": round(float(r.scale), 6),
                "gt_poses": int(r.num_matched),
                **{m: {k: round(float(s[k]), 6) for k in ("rmse", "mean", "median", "max")}
                   for m, s in r.metrics.items()},
            }
            return r

        result = report("metrics.csv", "final trajectory (with loop closures)",
                        fin_t, fin_p, fin_q, args.align)
        report("metrics_online.csv", "online trajectory (no loop closures)",
               onl_t, onl_p, onl_q, args.align)
        if dso and dso_poses >= 10:
            d = load_trajectory(str(out_dir / "dso_trajectory.txt"), "tum")
            report("metrics_dso.csv", f"DSO alone, longest stretch ({dso_poses} poses)",
                   d.t_ns, d.pos, d.quat, "sim3", rotation_only=True)

        if result is not None:
            lo, hi = max(fin_t[0], gt.t_ns[0]), min(fin_t[-1], gt.t_ns[-1])
            e_sel = (fin_t >= lo) & (fin_t <= hi)
            g_sel = (gt.t_ns >= lo) & (gt.t_ns <= hi)
            ate = result.metrics["ATE"]
            plot_trajectories(
                str(out_dir / "trajectory_plot.png"), result.est_aligned[e_sel], gt.pos[g_sel],
                title=(f"DSO + DISK/LightGlue/MAGSAC++ + GTSAM vs ground truth "
                       f"({args.align} aligned)  -  ATE rmse {ate['rmse']:.3f} m, "
                       f"median {ate['median']:.3f} m"))
    else:
        print("no ground truth: skipping the metrics and trajectory_plot.png")
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # --- loop candidates: how far apart are the two keyframes? ----------------------------------------
    if keyframer and keyframer.candidates:
        cands = keyframer.candidates
        tq = np.array([c.query_t_ns for c in cands], dtype=np.int64)
        tm = np.array([c.match_t_ns for c in cands], dtype=np.int64)
        est_dist = pair_distances(onl_t, onl_p, tq, tm)
        gt_dist = pair_distances(gt.t_ns, gt.pos, tq, tm) if gt is not None else None
        keyframer.save_candidates_csv(str(out_dir / "loop_candidates.csv"), est_dist, gt_dist)
        ver = np.array([c.verified for c in cands], dtype=bool)
        if gt_dist is not None and ver.any() and np.isfinite(gt_dist[ver]).any():
            dd = gt_dist[ver]
            dd = dd[np.isfinite(dd)]
            near = int((dd < args.loop_gt_radius_m).sum())
            print(f"verified loop candidates vs GT: {near} of {len(dd)} within "
                  f"{args.loop_gt_radius_m:g} m (median distance {np.median(dd):.2f} m)")

    # --- where does it fail? -------------------------------------------------------------------------
    if result is not None:
        try:
            diagnose_run(str(out_dir), gt_path=args.gt, gt_format=args.gt_format,
                         gt_sensor=result.info["gt_sensor"])
        except Exception:  # the analysis must never cost the results of a run
            traceback.print_exc()
            print("failure analysis did not finish (see above); the other outputs are complete")

    # --- video ---------------------------------------------------------------------------------------
    if recorder:
        try:
            T_w_c = fin_T @ T_i_c0
            gt_t, gt_in_est = None, None
            if result is not None:
                gt_t, gt_in_est = gt.t_ns, result.gt_to_estimate_frame(gt.pos)
            video_set = _FrameSubset(dataset, first)
            frames = recorder.render(
                str(out_dir / "tracking_video.mp4"), video_set, fin_t, fin_p, T_w_c,
                map_pts, map_seen, gt_t, gt_in_est, io_workers=args.io_workers)
            print(f"tracking_video.mp4: {frames} frames")
        except Exception:
            traceback.print_exc()
            print("the video was not written (see above); the other outputs are complete")

    print(f"results written to {out_dir.resolve()}")
    return summary


class _FrameSubset:
    """The dataset as the video recorder sees it when --start-frame skipped
    frames: index 0 is the first processed frame."""

    def __init__(self, dataset, first: int):
        self._dataset, self._first = dataset, first
        self.image_t_ns = dataset.image_t_ns[first:]

    def __len__(self):
        return len(self._dataset) - self._first

    def load_images(self, index: int):
        return self._dataset.load_images(index + self._first)

    def iter_images(self, indices, workers: int = 16, lookahead: int = 48):
        for i, images in self._dataset.iter_images(
                [k + self._first for k in indices], workers, lookahead):
            yield i - self._first, images

    def __getattr__(self, name):
        return getattr(self._dataset, name)


def main() -> None:
    args = parse_args()

    if not args.no_dso:
        # Fail once, early and clearly, if the C++ module has not been built.
        try:
            from kosha_dso import pydso  # noqa: F401
        except ImportError as exc:
            here = Path(__file__).resolve().parent
            raise SystemExit(
                f"{exc}\n\nThe pydso C++ module is not built. Build it once with:\n"
                f"  bash {here / 'scripts' / 'setup_pod.sh'}\n"
                "or run without DSO: --no-dso")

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
