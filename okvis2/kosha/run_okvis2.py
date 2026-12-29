#!/usr/bin/env python3
"""OKVIS2 with the Kosha learned front end on LaMAria sequences.

    python run_okvis2.py R_01_easy                       one sequence
    python run_okvis2.py R_01_easy --max-frames 1000     first 1000 frames
    python run_okvis2.py R_01_easy R_02_easy R_03_easy   several
    python run_okvis2.py R_01_easy --frontend brisk      OKVIS2 as published (baseline)

    reads   <data-root>/<tag>/{cam0,cam1,imu0,calibration.json,gt/pose_gt.txt}
    writes  <output-root>/<tag>/<run-name>/

Explicit paths instead of a tag:

    python run_okvis2.py --dataset-path <asl dir> --calib <calibration.json> \
        --gt <pose file> --output <dir>

Three stages:
  1. front end  DISK + LightGlue + MAGSAC++ on all frames: keypoints and track
                ids (tracks.bin). Skipped with --frontend brisk or --tracks.
  2. okvis2     the C++ program okvis_app_kosha with those tracks.
  3. evaluate   ATE, APE rotation, RTE, RRE against the ground truth, with the
                evaluation code of Basalt-VIO-Kosha.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from kosha_okvis2.calibration import load_rig  # noqa: E402
from kosha_okvis2.dataset import EurocDataset  # noqa: E402
from kosha_okvis2.evaluation import (  # noqa: E402
    Trajectory, evaluate, load_trajectory, write_metrics_csv)
from kosha_okvis2.okvis_io import (  # noqa: E402
    DEFAULT_CONFIG, IMU_NOISE, apply_overrides, imu_noise, load_imu_intrinsics,
    prepare_input, read_frames_csv, read_trajectory_csv, write_config)
from kosha_okvis2.tracks import read_tracks  # noqa: E402

DEFAULT_DATA_ROOT = "/workspace/prateeth/lamaria/data/training"
DEFAULT_OUTPUT_ROOT = "/workspace/prateeth/lamaria/benchmark-vio-out/okvis2"
DEFAULT_BINARY = HERE.parent / "build" / "okvis_app_kosha"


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
    g.add_argument("--okvis-bin", default=os.environ.get("OKVIS_BIN", str(DEFAULT_BINARY)),
                   help="okvis_app_kosha executable built by scripts/setup_pod.sh")

    g = p.add_argument_group("run")
    g.add_argument("--max-frames", type=int, default=None, help="process only the first N frames")
    g.add_argument("--device", default=None, help="device of the networks (default: auto)")
    g.add_argument("--io-workers", type=int, default=16, help="threads reading images ahead")
    g.add_argument("--tracks", default=None,
                   help="tracks.bin of an earlier run: skip stage 1 (to try other OKVIS2 settings)")
    g.add_argument("--tracks-only", action="store_true", help="stop after stage 1")

    g = p.add_argument_group("front end")
    g.add_argument("--frontend", choices=["disk", "brisk"], default="disk",
                   help="disk: DISK + LightGlue + MAGSAC++ keypoints and tracks; brisk: "
                        "OKVIS2's own BRISK front end (baseline)")
    g.add_argument("--max-detections", type=int, default=768, help="DISK keypoints per image")
    g.add_argument("--magsac-px", type=float, default=1.5, help="MAGSAC++ threshold [px]")
    g.add_argument("--anchors", type=int, default=2,
                   help="reference frames used to find lost tracks again (0: previous frame only)")
    g.add_argument("--no-stereo", action="store_true",
                   help="do not match cam0 to cam1 (every landmark is then seen by one camera)")
    g.add_argument("--clahe", action="store_true",
                   help="contrast-limited histogram equalization before DISK")
    g.add_argument("--keypoint-sigma-px", type=float, default=1.0,
                   help="standard deviation OKVIS2 assumes for a keypoint position")

    g = p.add_argument_group("OKVIS2")
    g.add_argument("--loop-closures", choices=["auto", "on", "off"], default="auto",
                   help="OKVIS2 place recognition and loop closure. It works on BRISK "
                        "descriptors, so it finds nothing with the disk front end. auto: off "
                        "with disk, on with brisk (OKVIS2 as published)")
    g.add_argument("--final-ba", action="store_true",
                   help="full bundle adjustment at the end (changes the final trajectory only)")
    g.add_argument("--imu-noise", choices=sorted(IMU_NOISE) + ["datasheet"], default="okvis",
                   help="okvis: noise model of OKVIS2's EuRoC configuration; basalt: the model "
                        "Basalt-VIO-Kosha uses; datasheet: the values in the calibration file")
    g.add_argument("--imu-noise-scale", type=float, default=1.0,
                   help="multiplies the noise densities and bias random walks")
    g.add_argument("--imu-intrinsics", default=None,
                   help="imu_intrinsics.json of Basalt-VIO-Kosha's check_calibration.py: corrects "
                        "the raw IMU samples (gyroscope matrix, both biases)")
    g.add_argument("--no-imu", action="store_true", help="visual odometry only")
    g.add_argument("--okvis-set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                   help="override an entry of the OKVIS2 configuration, e.g. "
                        "--okvis-set estimator_parameters.num_keyframes=7 (may be repeated)")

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
    alone (also SECTION.KEY=VALUE of --okvis-set, which is not an option name)."""
    if not arg.startswith("--") or " " in arg:
        return arg
    name, sep, value = arg.partition("=")
    return name.replace("_", "-") + sep + value


def usable_cpu_count() -> int:
    """CPUs this process may really use: in a container the machine's core
    count is visible, but the pod is limited to its quota."""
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


# ----------------------------------------------------------------- stage 1 ----


def make_tracks(args, rig, dataset, num_frames: int, out_dir: Path) -> Path:
    """DISK + LightGlue + MAGSAC++ on the first `num_frames` frames. Writes
    tracks.bin, frontend_stats.csv and frontend_summary.json."""
    import torch
    from tqdm import tqdm

    from kosha_okvis2.frontend import FrontendConfig, TrackingFrontend

    torch.manual_seed(0)
    cfg = FrontendConfig(
        max_detections=args.max_detections, magsac_px_threshold=args.magsac_px,
        num_anchors=args.anchors, stereo=not args.no_stereo, clahe=args.clahe)
    frontend = TrackingFrontend(rig, cfg, args.device)
    print(f"front end: DISK ({cfg.max_detections} keypoints) + LightGlue + MAGSAC++ "
          f"({cfg.magsac_px_threshold} px) on {frontend.device}; anchors: {cfg.num_anchors}; "
          f"stereo: {'on' if cfg.stereo and rig.num_cams > 1 else 'off'}")
    if frontend.device.type != "cuda":
        print("WARNING: no GPU: the front end runs on the CPU and will be slow")

    cams = range(rig.num_cams)
    names = ["detected", "matched", "tracked", "recovered", "new"]
    columns = [f"{n}{c}" for n in names for c in cams]
    per_frame = []
    start = time.perf_counter()
    with open(out_dir / "frontend_stats.csv", "w", buffering=1) as f:
        f.write("frame,t_ns," + ",".join(columns) + ",joined,stereo_matched,stereo,new_anchor,ms\n")
        loader = dataset.iter_images(range(num_frames), workers=args.io_workers)
        for i, images in tqdm(loader, total=num_frames, unit="frame", desc="front end"):
            t0 = time.perf_counter()
            s = frontend.process(int(dataset.image_t_ns[i]), images[:rig.num_cams])
            ms = 1000.0 * (time.perf_counter() - t0)
            row = [v for n in names for v in getattr(s, n)] + [s.joined, s.stereo_matched, s.stereo]
            per_frame.append(row)
            f.write(f"{i},{int(dataset.image_t_ns[i])}," + ",".join(str(v) for v in row)
                    + f",{int(s.new_anchor)},{ms:.1f}\n")
    elapsed = time.perf_counter() - start

    summary = frontend.finish()
    tracks_path = out_dir / "tracks.bin"
    frontend.store.write(str(tracks_path), keypoint_size=8.0 * args.keypoint_sigma_px)

    stats = np.asarray(per_frame, dtype=np.float64).reshape(len(per_frame), len(columns) + 3)
    later = stats[1:] if len(stats) > 1 else stats  # the first frame has nothing to match
    for k, name in enumerate(columns + ["joined", "stereo_matched", "stereo"]):
        summary[f"{name}_median"] = float(np.median(later[:, k]))
    summary["seconds"] = elapsed
    summary["fps"] = len(per_frame) / max(elapsed, 1e-9)
    summary["ms_per_frame"] = {k: 1000.0 * v / max(len(per_frame), 1)
                               for k, v in frontend.timings.items()}
    summary["device"] = str(frontend.device)
    with open(out_dir / "frontend_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"front end: {len(per_frame)} frames in {elapsed:.1f} s ({summary['fps']:.1f} fps); "
          "per frame [ms]: " + ", ".join(f"{k} {v:.1f}" for k, v in summary["ms_per_frame"].items()))
    for c in cams:
        print(f"  cam{c} per frame (median): {summary[f'detected{c}_median']:.0f} keypoints, "
              f"{summary[f'matched{c}_median']:.0f} LightGlue matches to the previous frame, "
              f"{summary[f'tracked{c}_median']:.0f} after MAGSAC++, "
              f"{summary[f'recovered{c}_median']:.0f} found again through an anchor, "
              f"{summary[f'new{c}_median']:.0f} new")
    if rig.num_cams > 1 and cfg.stereo:
        print(f"  stereo per frame (median): {summary['stereo_matched_median']:.0f} LightGlue "
              f"matches cam0-cam1, {summary['stereo_median']:.0f} consistent with the rig")
    print(f"  tracks: {summary['tracks']} with {summary['observations']} keypoints; length "
          f"median {summary['track_length_median']:.0f}, mean {summary['track_length_mean']:.1f} "
          f"frames; {summary['tracks_over_10_frames']} longer than 10 frames; "
          f"{summary['tracks_in_all_cameras']} seen by both cameras; "
          f"{summary['ids_joined']} broken tracks joined")
    return tracks_path


def check_tracks(path: Path, stamps_ns: np.ndarray, num_cams: int) -> None:
    """A tracks file given with --tracks must cover the frames of this run."""
    t_ns, points, _, _ = read_tracks(str(path))
    if len(points) and len(points[0]) != num_cams:
        raise SystemExit(f"{path} has {len(points[0])} cameras, the calibration has {num_cams}")
    missing = int((~np.isin(stamps_ns, t_ns)).sum())
    if missing == len(stamps_ns):
        raise SystemExit(f"{path} has none of the {len(stamps_ns)} frames of this sequence")
    if missing:
        print(f"WARNING: {path} lacks {missing} of the {len(stamps_ns)} frames; OKVIS2 gets no "
              "keypoints there")


# ----------------------------------------------------------------- stage 2 ----


def run_okvis(cmd, log_path: Path) -> float:
    echo = ("Kosha front end", "Initialized", "Progress", "LOOP CLOSURE", "Finished",
            "total processing time", "terminate", "Check failed", "Usage", "what():")
    severity = re.compile(r"^([IWEF])\d{4,8}\s")  # glog: severity letter, then the date
    print("running: " + " ".join(shlex.quote(c) for c in cmd))
    count = {"I": 0, "W": 0, "E": 0, "F": 0}
    t0 = time.perf_counter()
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace")
        for line in proc.stdout:
            log.write(line)
            m = severity.match(line)
            level = m.group(1) if m else ""
            if level:
                count[level] += 1
            is_error = level in ("E", "F") and count["E"] + count["F"] <= 20
            if is_error or any(k in line for k in echo):
                print("  okvis2: " + line.rstrip())
        code = proc.wait()
    seconds = time.perf_counter() - t0
    print(f"okvis2: {seconds:.1f} s, {count['W']} warnings, {count['E'] + count['F']} errors "
          f"(log: {log_path})")
    if code != 0:
        raise RuntimeError(f"okvis_app_kosha stopped with exit code {code} (log: {log_path})")
    return seconds


def write_estimate(out_dir: Path, traj, suffix: str = "") -> None:
    """estimate.txt (ns) and trajectory_tum.txt (s), world from IMU, as
    Basalt-VIO-Kosha writes them."""
    with open(out_dir / f"estimate{suffix}.txt", "w") as f:
        f.write("# timestamp[ns] tx ty tz qx qy qz qw (world from IMU)\n")
        for t, p, q in zip(traj["t_ns"], traj["pos"], traj["quat"]):
            f.write(f"{t} " + " ".join(f"{v:.9f}" for v in list(p) + list(q)) + "\n")
    with open(out_dir / f"trajectory_tum{suffix}.txt", "w") as f:
        for t, p, q in zip(traj["t_ns"], traj["pos"], traj["quat"]):
            f.write(f"{t * 1e-9:.9f} " + " ".join(f"{v:.9f}" for v in list(p) + list(q)) + "\n")


def write_states(out_dir: Path, traj) -> None:
    with open(out_dir / "states.csv", "w") as f:
        f.write("t_ns,px,py,pz,qx,qy,qz,qw,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz\n")
        cols = np.concatenate([traj["pos"], traj["quat"], traj["vel"], traj["gyro_bias"],
                               traj["accel_bias"]], axis=1)
        for t, row in zip(traj["t_ns"], cols):
            f.write(f"{t}," + ",".join(f"{v:.9f}" for v in row) + "\n")


# ----------------------------------------------------------------- stage 3 ----


def evaluate_trajectory(args, traj, gt, T_i_c0, out_dir: Path, name: str, title: str):
    """metrics<name>.csv and trajectory_plot<name>.png. Returns the result."""
    est = Trajectory(traj["t_ns"], traj["pos"], traj["quat"])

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
    write_metrics_csv(result, str(out_dir / f"metrics{name}.csv"))
    for metric, s in result.metrics.items():
        print(f"{metric:13s} [{result.units[metric]:3s}] rmse {s['rmse']:.4f}  "
              f"mean {s['mean']:.4f}  median {s['median']:.4f}")
    print(f"alignment: {args.align}, scale {result.scale:.4f}, "
          f"{result.num_matched} GT poses evaluated")
    sim_scale = result.scale
    if args.align == "se3":
        # the scale a similarity alignment would choose: 1 = metric estimate
        sim = run_eval(gt_sensor, "sim3")
        sim_scale = sim.scale
        print(f"scale check (sim3): scale {sim.scale:.4f}, ATE rmse {sim.metrics['ATE']['rmse']:.4f} m")

    from kosha_okvis2.plotting import plot_trajectories

    est_t = traj["t_ns"]
    lo, hi = max(est_t[0], gt.t_ns[0]), min(est_t[-1], gt.t_ns[-1])
    e_sel = (est_t >= lo) & (est_t <= hi)
    g_sel = (gt.t_ns >= lo) & (gt.t_ns <= hi)
    ate = result.metrics["ATE"]
    plot_trajectories(
        str(out_dir / f"trajectory_plot{name}.png"), result.est_aligned[e_sel], gt.pos[g_sel],
        title=(f"{title} ({args.align} aligned)  -  ATE rmse {ate['rmse']:.3f} m, "
               f"median {ate['median']:.3f} m"))
    return result, sim_scale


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
    if not a.dataset_path or not a.calib or not a.output:
        raise SystemExit("give a sequence name, or --dataset-path, --calib and --output")
    for name in ("dataset_path", "calib", "gt", "tracks", "imu_intrinsics"):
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
    if rig.num_cams > 1 and not dataset.stereo:
        raise SystemExit(f"{dataset.root} has no cam1, but the calibration has {rig.num_cams} cameras")
    num_frames = len(dataset) if args.max_frames is None else min(args.max_frames, len(dataset))
    stamps = dataset.image_t_ns[:num_frames]
    span_s = (dataset.image_t_ns[-1] - dataset.image_t_ns[0]) * 1e-9
    fps = (len(dataset) - 1) / span_s if span_s > 0 else float("nan")
    print(f"sequence {dataset.root}: {len(dataset)} frames, {fps:.1f} fps; using {num_frames}")
    for c in range(rig.num_cams):
        print(f"cam{c}: {rig.size[c][0]}x{rig.size[c][1]} px, focal {rig.focal(c):.1f} px")
    if rig.num_cams > 1:
        T01 = rig.T_cam0_cam1
        angle = np.degrees(np.arccos(np.clip((np.trace(T01[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)))
        print(f"cam0-cam1: baseline {100 * np.linalg.norm(T01[:3, 3]):.1f} cm, "
              f"optical axes {angle:.0f} deg apart")

    # --- 1. learned front end ------------------------------------------------------
    tracks_path = None
    if args.frontend == "disk":
        if args.tracks:
            tracks_path = Path(args.tracks)
            check_tracks(tracks_path, stamps, rig.num_cams)
            print(f"front end: tracks from {tracks_path}")
        else:
            tracks_path = make_tracks(args, rig, dataset, num_frames, out_dir)
    else:
        print("front end: BRISK (OKVIS2's own; baseline)")
    if args.tracks_only:
        print(f"tracks written to {tracks_path}")
        return

    # --- 2. OKVIS2 -------------------------------------------------------------------
    binary = Path(args.okvis_bin)
    if not binary.is_file():
        raise SystemExit(f"okvis_app_kosha not found: {binary}\n"
                         f"build it with:  bash {HERE / 'scripts' / 'setup_pod.sh'}")

    gyro, accel = dataset.gyro, dataset.accel
    if args.imu_intrinsics:
        M, bg, ba = load_imu_intrinsics(args.imu_intrinsics)
        gyro, accel = gyro @ M.T - bg, accel - ba
        print(f"IMU intrinsics from {args.imu_intrinsics}: gyroscope bias "
              f"{np.round(np.degrees(bg), 3)} deg/s, scale {np.round(np.diag(M), 4)}, "
              f"accelerometer bias {np.round(ba, 3)} m/s^2")
    else:
        print("IMU samples are used raw (no --imu-intrinsics): OKVIS2 estimates the biases")

    loops = args.loop_closures
    if loops == "auto":
        loops = "on" if args.frontend == "brisk" else "off"
    elif loops == "on" and args.frontend == "disk":
        print("note: OKVIS2 recognises places by BRISK descriptors; with the disk front end "
              "--loop-closures on finds no loops")
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["estimator_parameters"]["do_loop_closures"] = loops == "on"
    config["estimator_parameters"]["do_final_ba"] = bool(args.final_ba)
    config["imu_parameters"]["use"] = not args.no_imu
    noise = imu_noise(args.imu_noise, args.calib, args.imu_noise_scale)
    config["imu_parameters"].update(noise)
    cpus = usable_cpu_count()
    for section, key in (("frontend_parameters", "num_matching_threads"),
                         ("estimator_parameters", "realtime_num_threads"),
                         ("estimator_parameters", "full_graph_num_threads")):
        config[section][key] = max(1, min(config[section][key], cpus))
    apply_overrides(config, args.okvis_set)
    config_path = out_dir / "okvis2_config.yaml"
    write_config(str(config_path), rig, config)
    print(f"OKVIS2: loop closures {loops}, IMU noise model {args.imu_noise} "
          f"(gyroscope {noise['sigma_g_c']:.2e}, accelerometer {noise['sigma_a_c']:.2e}, bias "
          f"random walks {noise['sigma_gw_c']:.2e} / {noise['sigma_aw_c']:.2e}), "
          f"usable CPUs {cpus}")

    input_dir = out_dir / "okvis2_input"
    info = prepare_input(str(input_dir), dataset._paths[:num_frames], stamps,
                         dataset.imu_t_ns, gyro, accel)
    print(f"input: {info['frames']} frames, {info['imu_samples']} IMU samples"
          + (f" at {info['imu_rate_hz']:.0f} Hz" if "imu_rate_hz" in info else ""))
    if info["imu_samples"] < 2 or info.get("imu_after_last_image_s", 0.0) < 0.0:
        print("WARNING: the IMU data does not cover all images; OKVIS2 stops where it ends")

    for name in ("okvis2_trajectory.csv", "okvis2_final_trajectory.csv", "okvis2_frames.csv"):
        if (out_dir / name).exists():
            (out_dir / name).unlink()
    cmd = [str(binary), str(config_path), str(input_dir), str(out_dir)]
    if tracks_path is not None:
        cmd.append(str(tracks_path))
    seconds = run_okvis(cmd, out_dir / "okvis2.log")

    # --- trajectories: world from IMU, as Basalt-VIO-Kosha writes them ----------------
    if not (out_dir / "okvis2_trajectory.csv").is_file():
        raise RuntimeError(f"OKVIS2 wrote no trajectory (log: {out_dir / 'okvis2.log'})")
    traj = read_trajectory_csv(str(out_dir / "okvis2_trajectory.csv"))
    n = len(traj["t_ns"])
    if n < 3:
        raise RuntimeError(f"OKVIS2 estimated {n} poses for {num_frames} frames: it did not "
                           f"initialise (log: {out_dir / 'okvis2.log'})")
    write_estimate(out_dir, traj)
    write_states(out_dir, traj)
    path_len = float(np.linalg.norm(np.diff(traj["pos"], axis=0), axis=1).sum())
    print(f"estimate.txt: {n} poses for {num_frames} frames ({num_frames / seconds:.1f} fps), "
          f"path length {path_len:.1f} m")
    frames = read_frames_csv(str(out_dir / "okvis2_frames.csv"))
    if len(frames["timestamp"]):
        q = frames["tracking_quality"]
        print(f"tracking: {int(frames['keyframe'].sum())} keyframes; quality good on "
              f"{int((q == 0).sum())}, marginal on {int((q == 1).sum())}, lost on "
              f"{int((q == 2).sum())} frames; median {np.median(frames['landmarks']):.0f} "
              f"landmarks; {int(frames['recognised_place'].sum())} loop closures")
    print(f"final biases: gyroscope {np.round(np.degrees(traj['gyro_bias'][-1]), 3)} deg/s, "
          f"accelerometer {np.round(traj['accel_bias'][-1], 3)} m/s^2")

    final = None
    final_csv = out_dir / "okvis2_final_trajectory.csv"
    if final_csv.is_file():
        final = read_trajectory_csv(str(final_csv))
        if len(final["t_ns"]) >= 3:
            write_estimate(out_dir, final, "_final")
        else:
            final = None

    # --- 3. evaluation against ground truth -------------------------------------------
    if not args.gt:
        print("no --gt given: skipping metrics.csv and trajectory_plot.png")
        print(f"results written to {out_dir.resolve()}")
        return
    gt = load_trajectory(args.gt, args.gt_format)
    T_i_c0 = rig.T_imu_cam[0]
    label = f"OKVIS2, front end {args.frontend}"
    print("--- estimate at the time of each frame (causal; estimate.txt)")
    result, sim_scale = evaluate_trajectory(
        args, traj, gt, T_i_c0, out_dir, "", f"{label}: estimate vs ground truth")
    summary = {
        "frames": int(num_frames), "poses": int(n), "okvis_seconds": seconds,
        "frontend": args.frontend, "loop_closures": loops, "gt_sensor": result.info["gt_sensor"],
        "sim3_scale": float(sim_scale), "path_length_m": path_len,
    }
    if final is not None:
        print("--- all states after the last optimisation (estimate_final.txt)")
        result_final, _ = evaluate_trajectory(
            args, final, gt, T_i_c0, out_dir, "_final", f"{label}: final states vs ground truth")
        summary["ATE_rmse_final"] = result_final.metrics["ATE"]["rmse"]
    with open(out_dir / "run_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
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
