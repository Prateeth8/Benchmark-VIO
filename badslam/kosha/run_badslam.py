#!/usr/bin/env python3
"""BAD SLAM with the Kosha learned front end on LaMAria sequences.

    python run_badslam.py R_01_easy                       one sequence
    python run_badslam.py R_01_easy --max-frames 1000     first 1000 frames
    python run_badslam.py R_01_easy R_02_easy R_03_easy   several
    python run_badslam.py R_01_easy --frontend none       BAD SLAM as published (baseline)

    reads   <data-root>/<tag>/{cam0,cam1,calibration.json,gt/pose_gt.txt}
    writes  <output-root>/<tag>/<run-name>/   results of this run
            <output-root>/<tag>/_dataset_*/   converted RGB-D dataset (reused by later runs)

Explicit paths instead of a tag:

    python run_badslam.py --dataset-path <asl dir> --calib <calibration.json> \
        --gt <pose file> --output <dir>

Three stages:
  1. prepare   stereo depth for cam0 (BAD SLAM needs RGB-D) and the front end
               (DISK + LightGlue + MAGSAC++): relative pose of every frame.
  2. badslam   the C++ program, started with --frontend_poses.
  3. evaluate  ATE, APE rotation, RTE, RRE against the ground truth, with the
               evaluation code of Basalt-VIO-Kosha.
"""

from __future__ import annotations

import argparse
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from kosha_badslam.calibration import load_rig  # noqa: E402
from kosha_badslam.convert import (  # noqa: E402
    describe_frames, prepare_dataset, read_frames_csv, timestamp_string)
from kosha_badslam.dataset import EurocDataset  # noqa: E402
from kosha_badslam.evaluation import (  # noqa: E402
    Trajectory, evaluate, load_trajectory, write_metrics_csv)
from kosha_badslam.stereo import StereoConfig  # noqa: E402

DEFAULT_DATA_ROOT = "/workspace/prateeth/lamaria/data/training"
DEFAULT_OUTPUT_ROOT = "/workspace/prateeth/lamaria/benchmark-vio-out/badslam"
DEFAULT_BINARY = HERE.parent / "build" / "applications" / "badslam" / "badslam"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tags", nargs="*", help="sequence names under --data-root (or 'all')")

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
    g.add_argument("--badslam-bin", default=os.environ.get("BADSLAM_BIN", str(DEFAULT_BINARY)),
                   help="badslam executable built by scripts/setup_pod.sh")
    g.add_argument("--work-dir", default=None,
                   help="folder of the converted RGB-D dataset (default: "
                        "<output-root>/<tag>/_dataset_<frontend>)")

    g = p.add_argument_group("run")
    g.add_argument("--max-frames", type=int, default=None, help="process only the first N frames")
    g.add_argument("--prepare-only", action="store_true", help="stop after stage 1")
    g.add_argument("--device", default=None, help="device of the networks (default: auto)")
    g.add_argument("--io-workers", type=int, default=16, help="threads reading images ahead")

    g = p.add_argument_group("front end")
    g.add_argument("--frontend", choices=["disk", "none"], default="disk",
                   help="disk: DISK + LightGlue + MAGSAC++ relative poses; none: BAD SLAM's "
                        "own constant motion model only (baseline)")
    g.add_argument("--frontend-mode", choices=["prior", "replace"], default="prior",
                   help="prior: start value of BAD SLAM's direct alignment; replace: used "
                        "as the odometry itself (no direct alignment on metric frames)")
    g.add_argument("--max-detections", type=int, default=2048, help="DISK keypoints per image")
    g.add_argument("--magsac-px", type=float, default=1.5, help="MAGSAC++ threshold [px]")

    g = p.add_argument_group("stereo depth")
    g.add_argument("--max-depth", type=float, default=15.0, help="largest depth kept [m]")
    g.add_argument("--depth-scaling", type=float, default=1000.0,
                   help="16-bit depth value per meter (max-depth * this must be < 32768)")
    g.add_argument("--stereo-num-disparities", type=int, default=64)
    g.add_argument("--stereo-focal-scale", type=float, default=1.25)
    g.add_argument("--stereo-min-disparity", type=float, default=0.75)

    g = p.add_argument_group("BAD SLAM")
    g.add_argument("--ba", choices=["sequential", "parallel"], default="sequential",
                   help="sequential: bundle adjustment after every keyframe, offline and "
                        "repeatable; parallel: real-time mode at the sequence's frame rate")
    g.add_argument("--keyframe-interval", type=int, default=10)
    g.add_argument("--loop-detection", action="store_true",
                   help="BAD SLAM's own loop closing (needs resources/brief_k10L6.voc and "
                        "brief_pattern.yml next to the executable)")
    g.add_argument("--badslam-args", default="",
                   help="further options for badslam, in one string, e.g. "
                        "\"--final_ba_iterations 10 --num_scales 4\"")
    g.add_argument("--no-point-cloud", action="store_true", help="do not export reconstruction.ply")

    g = p.add_argument_group("evaluation")
    g.add_argument("--gt-format", choices=["auto", "tum", "euroc"], default="auto")
    g.add_argument("--gt-sensor", choices=["auto", "cam0", "imu"], default="auto",
                   help="sensor the GT poses refer to")
    g.add_argument("--align", choices=["se3", "sim3"], default="se3")
    g.add_argument("--gt-max-gap-ms", type=float, default=200.0)
    g.add_argument("--relative-interval-s", type=float, default=1.0)
    return p.parse_args([_normalize(a) for a in sys.argv[1:]])


def _normalize(arg: str) -> str:
    """--max_frames and --max-frames are the same option. Values are left
    alone (also the badslam options given as --badslam-args="--num_scales 4")."""
    if not arg.startswith("--") or " " in arg:
        return arg
    name, sep, value = arg.partition("=")
    return name.replace("_", "-") + sep + value


# ----------------------------------------------------------------- stage 2 ----


def badslam_command(args, dataset_dir: Path, out_dir: Path, num_frames: int,
                    baseline_fx: float, fps: float):
    binary = Path(args.badslam_bin)
    cmd = [
        str(binary), str(dataset_dir),
        "--depth_scaling", f"{args.depth_scaling:g}",
        "--max_depth", f"{args.max_depth:g}",
        "--baseline_fx", f"{baseline_fx:.4f}",
        "--keyframe_interval", str(args.keyframe_interval),
        "--end_frame", str(num_frames),
        "--export_poses", str(out_dir / "badslam_poses.txt"),
        "--export_final_timings", str(out_dir / "badslam_timings.txt"),
    ]
    if args.ba == "sequential":
        cmd += ["--sequential_ba", "--restrict_fps_to", "0"]
    else:
        cmd += ["--restrict_fps_to", f"{fps:.3f}"]
    resources = binary.parent / "resources"
    if args.loop_detection and (resources / "brief_k10L6.voc").is_file() \
            and (resources / "brief_pattern.yml").is_file():
        cmd += ["--loop_detection_image_frequency", f"{fps / args.keyframe_interval:.4f}"]
        if args.ba == "sequential":
            cmd += ["--sequential_loop_detection"]
    else:
        if args.loop_detection:
            print(f"WARNING: loop detection resources are missing in {resources}; running without")
        cmd += ["--no_loop_detection"]
    if args.frontend != "none":
        cmd += ["--frontend_poses", str(dataset_dir / "frontend_poses.txt"),
                "--frontend_mode", args.frontend_mode]
    if not args.no_point_cloud:
        cmd += ["--export_point_cloud", str(out_dir / "reconstruction.ply")]
    cmd += shlex.split(args.badslam_args)
    return cmd


def run_badslam(cmd, log_path: Path) -> float:
    env = dict(os.environ)
    # BAD SLAM always creates a QApplication; a pod has no display.
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    print("running: " + " ".join(shlex.quote(c) for c in cmd))
    t0 = time.perf_counter()
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                env=env, text=True, errors="replace")
        for line in proc.stdout:
            log.write(line)
            if any(k in line for k in ("ERROR", "FATAL", "WARN", "Front end", "Read dataset")):
                print("  badslam: " + line.rstrip())
        code = proc.wait()
    dt = time.perf_counter() - t0
    if code != 0:
        raise RuntimeError(f"badslam stopped with exit code {code} (log: {log_path})")
    return dt


def read_badslam_poses(path: Path, stamps_ns: np.ndarray):
    """BAD SLAM writes one line per frame: timestamp tx ty tz qx qy qz qw
    (world from cam0, world = cam0 of the first frame). Returns the rows with
    finite values as (t_ns, T_world_cam0 (N,4,4))."""
    by_string = {timestamp_string(int(t)): int(t) for t in stamps_ns}
    t_ns, poses = [], []
    with open(path) as f:
        for line in f:
            tok = line.split()
            if len(tok) != 8 or line.startswith("#"):
                continue
            vals = np.array([float(v) for v in tok[1:]])
            if not np.isfinite(vals).all() or np.linalg.norm(vals[3:]) < 1e-6:
                continue
            t = by_string.get(tok[0])
            if t is None:
                t = int(round(float(tok[0]) * 1e9))
            T = np.eye(4)
            T[:3, :3] = Rotation.from_quat(vals[3:]).as_matrix()
            T[:3, 3] = vals[:3]
            t_ns.append(t)
            poses.append(T)
    if not poses:
        raise RuntimeError(f"no poses in {path}")
    return np.asarray(t_ns, dtype=np.int64), np.stack(poses)


# ---------------------------------------------------------------- sequence ----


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
        a.work_dir = a.work_dir or str(Path(args.output_root) / tag / f"_dataset_{a.frontend}")
    if not a.dataset_path or not a.calib or not a.output:
        raise SystemExit("give a sequence name, or --dataset-path, --calib and --output")
    a.work_dir = a.work_dir or str(Path(a.output) / "dataset")
    for name in ("dataset_path", "calib", "gt"):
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
    dataset = EurocDataset(args.dataset_path)
    if not dataset.stereo:
        raise SystemExit(f"{dataset.root} has no cam1: the depth for BAD SLAM comes from stereo")
    num_frames = len(dataset) if args.max_frames is None else min(args.max_frames, len(dataset))
    span_s = (dataset.image_t_ns[-1] - dataset.image_t_ns[0]) * 1e-9
    fps = (len(dataset) - 1) / span_s if span_s > 0 else 10.0
    print(f"sequence {dataset.root}: {len(dataset)} stereo frames, {fps:.1f} fps; using {num_frames}")
    print(f"cam0 {rig.size[0][0]}x{rig.size[0][1]} px, focal {rig.focal(0):.1f} px; "
          f"baseline {100 * np.linalg.norm(rig.T_cam0_cam1[:3, 3]):.1f} cm")

    # --- 1. stereo depth + front end ---------------------------------------------
    use_frontend = args.frontend != "none"
    frontend_cfg = None
    if use_frontend:
        from kosha_badslam.frontend import FrontendConfig
        frontend_cfg = FrontendConfig(max_detections=args.max_detections,
                                      magsac_px_threshold=args.magsac_px)
    stereo_cfg = StereoConfig(mode="sgbm", num_disparities=args.stereo_num_disparities,
                              focal_scale=args.stereo_focal_scale,
                              min_disparity_px=args.stereo_min_disparity)
    summary = prepare_dataset(
        dataset, rig, args.work_dir, num_frames, use_frontend=use_frontend,
        frontend_cfg=frontend_cfg, stereo_cfg=stereo_cfg, max_depth_m=args.max_depth,
        depth_scaling=args.depth_scaling, device=args.device, io_workers=args.io_workers)
    dataset_dir = Path(summary["dataset_dir"])
    rows = read_frames_csv(str(dataset_dir), num_frames)
    info = describe_frames(rows, use_frontend)
    with open(out_dir / "frontend_summary.json", "w") as f:
        json.dump(info, f, indent=2)
    with open(out_dir / "frames.csv", "w") as f:
        f.write(",".join(rows[0].keys()) + "\n")
        f.writelines(",".join(r.values()) + "\n" for r in rows)
    print(f"stereo depth per frame: median {100 * info['depth_valid_fraction_median']:.1f} % of "
          f"the pixels, median depth {info['depth_median_m']:.2f} m, "
          f"{info['frames_without_depth']} of {info['frames']} frames with (almost) none")
    if use_frontend and "frontend_metric" in info:
        print(f"front end poses: {info['frontend_metric']} metric, "
              f"{info['frontend_scale_carried']} with the scale carried over, "
              f"{info['frontend_none']} none; per frame pair (median) "
              f"{info['matches_median']:.0f} LightGlue matches, "
              f"{info['inliers_median']:.0f} MAGSAC++ inliers, "
              f"{info['depth_points_median']:.0f} with stereo depth")
    if info["depth_valid_fraction_median"] < 0.02:
        print("WARNING: under 2 % of the pixels have a depth; BAD SLAM builds its map from "
              "the depth image and is unlikely to track with this little")
    if args.prepare_only:
        print(f"dataset prepared in {dataset_dir}")
        return

    # --- 2. BAD SLAM -------------------------------------------------------------
    if not Path(args.badslam_bin).is_file():
        raise SystemExit(f"badslam executable not found: {args.badslam_bin}\n"
                         f"build it with:  bash {HERE / 'scripts' / 'setup_pod.sh'}")
    for name in ("badslam_poses.txt", "reconstruction.ply"):
        if (out_dir / name).exists():
            (out_dir / name).unlink()
    cmd = badslam_command(args, dataset_dir, out_dir, num_frames, summary["baseline_fx"], fps)
    seconds = run_badslam(cmd, out_dir / "badslam.log")
    print(f"badslam: {num_frames} frames in {seconds:.1f} s ({num_frames / seconds:.2f} fps)")
    if not (out_dir / "badslam_poses.txt").is_file():
        raise RuntimeError(f"badslam wrote no poses (log: {out_dir / 'badslam.log'})")

    # --- trajectories: world from IMU, as Basalt-VIO-Kosha writes them ---------------
    est_t, T_w_c0 = read_badslam_poses(out_dir / "badslam_poses.txt", dataset.image_t_ns[:num_frames])
    T_i_c0 = rig.T_imu_cam[0]
    T_w_i = T_w_c0 @ np.linalg.inv(T_i_c0)
    est_p = T_w_i[:, :3, 3]
    est_q = Rotation.from_matrix(T_w_i[:, :3, :3]).as_quat()
    with open(out_dir / "estimate.txt", "w") as f:
        f.write("# timestamp[ns] tx ty tz qx qy qz qw (world from IMU; world = first cam0 frame)\n")
        for t, p, q in zip(est_t, est_p, est_q):
            f.write(f"{t} " + " ".join(f"{v:.9f}" for v in list(p) + list(q)) + "\n")
    with open(out_dir / "trajectory_tum.txt", "w") as f:
        for t, p, q in zip(est_t, est_p, est_q):
            f.write(f"{t * 1e-9:.9f} " + " ".join(f"{v:.9f}" for v in list(p) + list(q)) + "\n")
    path_len = float(np.linalg.norm(np.diff(est_p, axis=0), axis=1).sum())
    print(f"estimate.txt: {len(est_t)} poses, path length {path_len:.1f} m")

    # --- 3. evaluation against ground truth ----------------------------------------
    if not args.gt:
        print("no --gt given: skipping metrics.csv and trajectory_plot.png")
        print(f"results written to {out_dir.resolve()}")
        return
    gt = load_trajectory(args.gt, args.gt_format)
    est = Trajectory(est_t, est_p, est_q)

    def run_eval(sensor: str):
        return evaluate(est, gt, T_body_sensor=T_i_c0 if sensor == "cam0" else None,
                        align=args.align, max_gap_ns=int(args.gt_max_gap_ms * 1e6),
                        delta_s=args.relative_interval_s)

    gt_sensor = args.gt_sensor
    if gt_sensor == "auto":
        # cam0 and the IMU differ by a large fixed rotation, so the wrong
        # choice shows up as a constant orientation error of that size.
        trials = {s: run_eval(s) for s in ("cam0", "imu")}
        gt_sensor = min(trials, key=lambda s: trials[s].metrics["APE_rotation"]["median"])
        result = trials[gt_sensor]
        print("GT frame auto-detected: " + gt_sensor + " (median rotation error "
              + ", ".join(f"{s}: {r.metrics['APE_rotation']['median']:.1f} deg"
                          for s, r in trials.items()) + ")")
    else:
        result = run_eval(gt_sensor)
    result.info["gt_sensor"] = gt_sensor
    write_metrics_csv(result, str(out_dir / "metrics.csv"))
    for name, s in result.metrics.items():
        print(f"{name:13s} [{result.units[name]:3s}] rmse {s['rmse']:.4f}  "
              f"mean {s['mean']:.4f}  median {s['median']:.4f}")
    print(f"alignment: {args.align}, scale {result.scale:.4f}, "
          f"{result.num_matched} GT poses evaluated")
    if args.align == "se3":
        # the scale a similarity alignment would choose: 1 = metric estimate
        sim = evaluate(est, gt, T_body_sensor=T_i_c0 if gt_sensor == "cam0" else None,
                       align="sim3", max_gap_ns=int(args.gt_max_gap_ms * 1e6),
                       delta_s=args.relative_interval_s)
        print(f"scale check (sim3): scale {sim.scale:.4f}, ATE rmse {sim.metrics['ATE']['rmse']:.4f} m")

    from kosha_badslam.plotting import plot_trajectories

    lo, hi = max(est_t[0], gt.t_ns[0]), min(est_t[-1], gt.t_ns[-1])
    e_sel = (est_t >= lo) & (est_t <= hi)
    g_sel = (gt.t_ns >= lo) & (gt.t_ns <= hi)
    ate = result.metrics["ATE"]
    plot_trajectories(
        str(out_dir / "trajectory_plot.png"), result.est_aligned[e_sel], gt.pos[g_sel],
        title=(f"BAD SLAM, front end {args.frontend}: estimate vs ground truth "
               f"({args.align} aligned)  -  ATE rmse {ate['rmse']:.3f} m, "
               f"median {ate['median']:.3f} m"))
    print(f"results written to {out_dir.resolve()}")


def main() -> None:
    args = parse_args()
    tags = list(args.tags)
    if tags == ["all"]:
        root = Path(args.data_root)
        tags = sorted(d.name for d in root.iterdir() if (d / "cam0").is_dir() or (d / "aria").is_dir())
    if not tags:
        run_sequence(resolve_paths(args, None))
        return
    if len(tags) > 1 and (args.dataset_path or args.calib or args.gt or args.output or args.work_dir):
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
