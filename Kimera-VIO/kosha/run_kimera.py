#!/usr/bin/env python3
"""Kimera-VIO with the Kosha front end (DISK + LightGlue + MAGSAC++) on a
LaMAria sequence, compared with the ground truth.

    python run_kimera.py R_01_easy --max-frames 1000
    python run_kimera.py R_01_easy R_02_easy R_03_easy

Stages of one sequence:

  1. setup      calibration -> virtual rectified stereo pair -> Kimera
                parameter folder; dataset folder in Kimera's layout (links).
  2. front end  DISK keypoints, LightGlue matches over time and between the
                cameras, MAGSAC++ essential matrix: one track file per frame
                (GPU).
  3. Kimera     stereoVIOEuroc reads the track files in place of its own
                detector, optical flow and stereo matcher
                (--external_tracks_dir) and verifies keyframe pairs with
                MAGSAC++ (--mono_ransac_magsac); IMU preintegration and the
                fixed-lag smoother are Kimera's own (CPU).
  4. evaluation ATE, APE rotation, RTE, RRE and the trajectory plot, with the
                code of Basalt-VIO-Kosha.

Outputs in <output-root>/<tag>/<run-name>/:

    metrics.csv, trajectory_plot.png     comparison with the ground truth
    estimate.txt                         timestamp[ns] tx ty tz qx qy qz qw, world from IMU,
                                         one row per Kimera keyframe
    trajectory_tum.txt                   same poses, timestamps in seconds
    states.csv                           pose, velocity, gyro and accelerometer bias per keyframe
    frames.csv, frontend_summary.json    front-end statistics per frame / of the run
    tracks/<timestamp>.bin               the tracks Kimera read
    params/                              Kimera's parameter folder of this run
    kimera.log, kimera_logs/             Kimera's console output and its own CSV logs
    run_config.json                      command and options
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KIMERA = HERE.parent
sys.path.insert(0, str(HERE))

from kosha_kimera.calibration import load_imu_noise, load_rig  # noqa: E402
from kosha_kimera.dataset import EurocDataset  # noqa: E402
from kosha_kimera.evaluation import (  # noqa: E402
    Trajectory, evaluate, load_trajectory, write_metrics_csv)
from kosha_kimera.kimera_files import (  # noqa: E402
    kimera_command, parse_overrides, read_trajectory, run_kimera, write_dataset, write_params)
from kosha_kimera.tracks_io import RECORD, pack_tracks  # noqa: E402
from kosha_kimera.virtual_rig import build_virtual_rig, describe, stereo_measurements  # noqa: E402

DEFAULT_DATA_ROOT = "/workspace/prateeth/lamaria/data/training"
DEFAULT_OUTPUT_ROOT = "/workspace/prateeth/lamaria/benchmark-vio-out/kimera"
DEFAULT_BINARY = KIMERA / "build" / "stereoVIOEuroc"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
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
    g.add_argument("--kimera-bin", default=os.environ.get("KIMERA_BIN", str(DEFAULT_BINARY)),
                   help="stereoVIOEuroc built by scripts/setup_pod.sh")
    g.add_argument("--params-template", default=str(KIMERA / "params" / "Euroc"),
                   help="Kimera parameter folder the run's parameters start from")

    g = p.add_argument_group("run")
    g.add_argument("--max-frames", type=int, default=None, help="process only the first N frames")
    g.add_argument("--device", default=None, help="device of the networks (default: auto)")
    g.add_argument("--io-workers", type=int, default=16, help="threads reading images ahead")
    g.add_argument("--reuse-tracks", default=None, metavar="RUN_DIR",
                   help="skip the front end and use the tracks of an earlier run folder "
                        "(same sequence, rig and angle limit), e.g. to try Kimera parameters")
    g.add_argument("--frontend-only", action="store_true", help="stop after stage 2")

    g = p.add_argument_group("virtual stereo pair (see kosha_kimera/virtual_rig.py)")
    g.add_argument("--rig", choices=["stereo", "mono"], default="stereo",
                   help="stereo: rectified virtual pair, stereo matches where the cameras "
                        "overlap; mono: the whole cam0 image, no stereo matches")
    g.add_argument("--max-angle-deg", type=float, default=None,
                   help="keypoints further than this from the virtual optical axis are not "
                        "used (default: 62 for --rig stereo, 70 for mono)")
    g.add_argument("--stereo-row-px", type=float, default=1.5,
                   help="a stereo match must lie on the same row of the virtual pair within this")

    g = p.add_argument_group("front end")
    g.add_argument("--max-detections", type=int, default=1024, help="DISK keypoints per image")
    g.add_argument("--grid-size", type=int, default=40,
                   help="new tracks: at most one per empty cell of this size [px]")
    g.add_argument("--magsac-px", type=float, default=1.5,
                   help="MAGSAC++ threshold [px], in the front end and in Kimera")
    g.add_argument("--klt", action="store_true",
                   help="follow tracks LightGlue does not match with optical flow "
                        "(version 3 of Basalt-VIO-Kosha)")
    g.add_argument("--klt-max-age", type=int, default=10)

    g = p.add_argument_group("IMU")
    g.add_argument("--imu-noise", choices=["tuned", "datasheet"], default="tuned",
                   help="tuned: noise model of Basalt-VIO-Kosha version 3; datasheet: the "
                        "densities of the calibration file")
    g.add_argument("--imu-intrinsics", default=None,
                   help="imu_intrinsics.json written by check_calibration.py of "
                        "Basalt-VIO-Kosha: corrects the raw IMU samples")

    g = p.add_argument_group("Kimera")
    g.add_argument("--init", choices=["imu", "gt"], default="imu",
                   help="first state: imu = gravity direction from the accelerometer, zero "
                        "velocity (assumes a start at rest); gt = first ground-truth state "
                        "(needs a gravity-aligned GT of the IMU frame)")
    g.add_argument("--kimera-ransac", choices=["magsac", "opengv", "off"], default="magsac",
                   help="geometric verification between keyframes inside Kimera: MAGSAC++ "
                        "essential matrix, Kimera's OpenGV RANSAC, or none")
    g.add_argument("--backend-type", type=int, choices=[0, 1], default=1,
                   help="0: VioBackend, 1: RegularVioBackend in its structureless mode "
                        "(what all of Kimera's stereo parameter sets use)")
    g.add_argument("--parallel", action="store_true",
                   help="run Kimera's modules in threads (default: sequential, repeatable)")
    g.add_argument("--frontend-set", action="append", metavar="KEY=VALUE",
                   help="override an entry of FrontendParams.yaml, e.g. maxFeatureAge=40")
    g.add_argument("--backend-set", action="append", metavar="KEY=VALUE",
                   help="override an entry of BackendParams.yaml, e.g. smartNoiseSigma=2.0")
    g.add_argument("--imu-set", action="append", metavar="KEY=VALUE",
                   help="override an entry of ImuParams.yaml")
    g.add_argument("--kimera-args", default="",
                   help="further flags for stereoVIOEuroc, in one string, e.g. \"--v=1\"")
    g.add_argument("--kimera-timeout-min", type=float, default=None)

    g = p.add_argument_group("evaluation")
    g.add_argument("--gt-format", choices=["auto", "tum", "euroc"], default="auto")
    g.add_argument("--gt-sensor", choices=["auto", "cam0", "imu"], default="auto",
                   help="sensor the GT poses refer to")
    g.add_argument("--align", choices=["se3", "sim3"], default="se3")
    g.add_argument("--gt-max-gap-ms", type=float, default=1000.0,
                   help="the estimate (one pose per keyframe) is interpolated at the GT "
                        "timestamps; GT poses inside a longer gap of the estimate are skipped")
    g.add_argument("--relative-interval-s", type=float, default=1.0)
    return p.parse_args([_normalize(a) for a in sys.argv[1:]])


def _normalize(arg: str) -> str:
    """--max_frames and --max-frames are the same option. Values are left
    alone (also the Kimera flags given as --kimera-args="--v=1")."""
    if not arg.startswith("--") or " " in arg:
        return arg
    name, sep, value = arg.partition("=")
    return name.replace("_", "-") + sep + value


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


# ----------------------------------------------------------------- stage 2 ----


def run_frontend(args, dataset, rig, vr, num_frames: int, out_dir: Path) -> dict:
    """DISK + LightGlue + MAGSAC++ on every frame; writes tracks/<t>.bin and
    frames.csv. Returns the summary of the run."""
    import torch
    from tqdm import tqdm

    from kosha_kimera.frontend import FrontendConfig, LearnedFrontend, to_gray_u8

    torch.manual_seed(0)
    cfg = FrontendConfig(
        max_detections=args.max_detections,
        grid_size=args.grid_size,
        magsac_px_threshold=args.magsac_px,
        stereo=(vr.mode == "stereo"),
        klt_fallback=args.klt,
        klt_max_age=args.klt_max_age,
    )
    frontend = LearnedFrontend(rig, cfg, device=args.device, usable=vr.usable)
    print(f"front end on {frontend.device}: DISK ({cfg.max_detections} keypoints) + LightGlue + "
          f"MAGSAC++ ({cfg.magsac_px_threshold} px)" + (", optical-flow continuation" if args.klt else ""))
    if frontend.device.type != "cuda":
        print("WARNING: no GPU is used; the front end will be slow")

    tracks_dir = out_dir / "tracks"
    tracks_dir.mkdir(parents=True, exist_ok=True)
    for old in tracks_dir.glob("*.bin"):
        old.unlink()

    columns = ["frame", "timestamp_ns", "detected", "matched", "tracked", "klt", "new", "tracks",
               "track_age", "stereo_matched", "stereo_epipolar", "stereo_used", "stereo_depth_m",
               "ms"]
    stats = {c: [] for c in columns}
    t_start = time.perf_counter()
    with open(out_dir / "frames.csv", "w") as csv:
        csv.write(",".join(columns) + "\n")
        loader = dataset.iter_images(range(num_frames), workers=args.io_workers)
        for i, images in tqdm(loader, total=num_frames, unit="frame", desc="front end"):
            t0 = time.perf_counter()
            t_ns = int(dataset.image_t_ns[i])
            image1 = to_gray_u8(images[1]) if (vr.mode == "stereo" and len(images) > 1) else None
            obs = frontend.process(to_gray_u8(images[0]), image1)

            # cam0 pixels -> pixels of the virtual left camera
            left, ok = vr.to_virtual(0, obs.points)
            ids = obs.ids[ok]
            records = [pack_tracks(ids, left[ok], cam=0)]

            used, depth_med = 0, float("nan")
            if len(obs.stereo_ids) > 0:
                # cam0 pixel of every stereo match
                row = {int(t): k for k, t in enumerate(obs.ids)}
                src = np.array([row[int(t)] for t in obs.stereo_ids], dtype=np.int64)
                right, good, depth = stereo_measurements(
                    vr, obs.points[src], obs.stereo_points, args.stereo_row_px,
                    float(args.frontend_values["minPointDist"]),
                    float(args.frontend_values["maxPointDist"]))
                # Matches outside the depth limits are left out here; a match
                # whose cam0 keypoint is not exported cannot be used either.
                good &= ok[src]
                used = int(good.sum())
                if used > 0:
                    depth_med = float(np.median(depth[good]))
                    records.append(pack_tracks(obs.stereo_ids[good], right[good], cam=1))
            data = np.concatenate(records) if len(records) > 1 else records[0]
            (tracks_dir / f"{t_ns}.bin").write_bytes(data.astype(RECORD).tobytes())

            row_values = [i, t_ns, obs.num_detected, obs.num_matched, obs.num_tracked, obs.num_klt,
                          obs.num_new, int(ok.sum()), obs.track_age, obs.num_stereo_matched,
                          len(obs.stereo_ids), used, depth_med,
                          1e3 * (time.perf_counter() - t0)]
            for c, v in zip(columns, row_values):
                stats[c].append(v)
            csv.write(",".join(f"{v:.3f}" if isinstance(v, float) else str(v)
                               for v in row_values) + "\n")
    wall = time.perf_counter() - t_start

    def med(name, skip_first=False):
        a = np.asarray(stats[name][1 if skip_first else 0:], dtype=np.float64)
        a = a[np.isfinite(a)]
        return float(np.median(a)) if a.size else float("nan")

    summary = {
        "frames": num_frames,
        "device": str(frontend.device),
        "wall_s": wall,
        "ms_per_frame": 1e3 * wall / max(num_frames, 1),
        "detected_median": med("detected"),
        "matched_median": med("matched", True),
        "tracked_median": med("tracked", True),
        "tracks_median": med("tracks"),
        "track_age_median": med("track_age", True),
        "stereo_matched_median": med("stereo_matched"),
        "stereo_epipolar_median": med("stereo_epipolar"),
        "stereo_used_median": med("stereo_used"),
        "stereo_depth_median_m": med("stereo_depth_m"),
        "frames_without_tracks": int(np.sum(np.asarray(stats["tracks"]) == 0)),
        "magsac_frames": frontend.magsac_frames,
        "magsac_skipped": frontend.magsac_skipped,
        "timings_s": {k: round(v, 3) for k, v in frontend.timings.items()},
    }
    print(f"front end: {num_frames} frames in {wall:.1f} s ({summary['ms_per_frame']:.0f} ms/frame); "
          f"per frame (median): {summary['detected_median']:.0f} keypoints, "
          f"{summary['tracks_median']:.0f} tracks ({summary['tracked_median']:.0f} continued, "
          f"age {summary['track_age_median']:.0f} frames), stereo: "
          f"{summary['stereo_matched_median']:.0f} LightGlue matches -> "
          f"{summary['stereo_epipolar_median']:.0f} on the epipolar line -> "
          f"{summary['stereo_used_median']:.0f} used")
    return summary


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
    for name in ("dataset_path", "calib", "gt", "imu_intrinsics", "reuse_tracks"):
        value = getattr(a, name)
        if value and not Path(value).exists():
            raise SystemExit(f"--{name.replace('_', '-')}: {value} does not exist")
    return a


def run_sequence(args: argparse.Namespace) -> None:
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- stage 1: calibration, parameters, dataset folder ----------------------
    rig = load_rig(args.calib)
    max_angle = args.max_angle_deg or (62.0 if args.rig == "stereo" else 70.0)
    vr = build_virtual_rig(rig, args.rig, max_angle)
    print(describe(rig, vr))

    dataset = EurocDataset(args.dataset_path)
    if args.rig == "stereo" and not dataset.stereo:
        raise SystemExit(f"{dataset.root} has no cam1; use --rig mono")
    num_frames = len(dataset) if args.max_frames is None else min(args.max_frames, len(dataset))
    if num_frames < 10:
        raise SystemExit(f"only {num_frames} frames")
    stamps = dataset.image_t_ns[:num_frames]
    span_s = (dataset.image_t_ns[-1] - dataset.image_t_ns[0]) * 1e-9
    fps = (len(dataset) - 1) / span_s if span_s > 0 else 10.0
    print(f"sequence {dataset.root}: {len(dataset)} frames, {fps:.1f} fps, "
          f"{len(dataset.imu_t_ns)} IMU samples; using {num_frames} frames "
          f"({(stamps[-1] - stamps[0]) * 1e-9:.1f} s)")
    if dataset.imu_t_ns[0] > stamps[0] or dataset.imu_t_ns[-1] < stamps[-1]:
        print("WARNING: the IMU samples do not cover all frames")

    gyro, accel = dataset.gyro, dataset.accel
    if args.imu_intrinsics:
        M, bg, ba = load_imu_intrinsics(args.imu_intrinsics)
        gyro = np.ascontiguousarray(gyro @ M.T - bg)
        accel = np.ascontiguousarray(accel - ba)
        print(f"IMU intrinsics from {args.imu_intrinsics}: gyroscope bias "
              f"{np.round(np.degrees(bg), 3)} deg/s, accelerometer bias {np.round(ba, 3)} m/s^2")
    else:
        print("IMU samples are used raw (no --imu-intrinsics): Kimera estimates the biases")

    gt = load_trajectory(args.gt, args.gt_format) if args.gt else None
    if args.init == "gt" and gt is None:
        raise SystemExit("--init gt needs a ground-truth trajectory")

    frontend_set = parse_overrides(args.frontend_set)
    backend_set = parse_overrides(args.backend_set)
    if args.kimera_ransac == "off":
        frontend_set.setdefault("useRANSAC", "0")
    if args.init == "gt":
        backend_set.setdefault("autoInitialize", "0")
    params_dir = out_dir / "params"
    changed = write_params(
        str(params_dir), args.params_template, vr, load_imu_noise(args.calib, args.imu_noise),
        fps, parallel=args.parallel, backend_type=args.backend_type,
        frontend_set=frontend_set, backend_set=backend_set,
        imu_set=parse_overrides(args.imu_set))
    args.frontend_values = changed["FrontendParams.yaml"]
    print("Kimera parameters changed from params/Euroc: "
          + "; ".join(f"{name.replace('Params.yaml', '')}: "
                      + ", ".join(f"{k}={v}" for k, v in values.items())
                      for name, values in changed.items()))

    with open(out_dir / "run_config.json", "w") as f:
        json.dump({"command": " ".join(shlex.quote(a) for a in sys.argv),
                   "options": {k: v for k, v in vars(args).items()},
                   "kimera_parameters_changed": changed,
                   "virtual_rig": {"mode": vr.mode, "size": vr.size, "focal": vr.focal,
                                   "center": vr.center, "baseline": vr.baseline,
                                   "max_angle_deg": vr.max_angle_deg,
                                   "T_imu_left": vr.T_imu_left.tolist(),
                                   "T_imu_right": vr.T_imu_right.tolist()}},
                  f, indent=2, default=str)

    dataset_dir = write_dataset(
        str(out_dir / "kimera_dataset"), stamps, dataset._paths[:num_frames],
        dataset.imu_t_ns, gyro, accel, gt=gt if args.init == "gt" else None)

    # --- stage 2: front end ------------------------------------------------------
    if args.reuse_tracks:
        tracks_dir = Path(args.reuse_tracks)
        if (tracks_dir / "tracks").is_dir():
            tracks_dir = tracks_dir / "tracks"
        missing = [int(t) for t in stamps if not (tracks_dir / f"{int(t)}.bin").is_file()]
        if missing:
            raise SystemExit(f"{tracks_dir} has no track file for {len(missing)} of the "
                             f"{num_frames} frames (first: {missing[0]})")
        print(f"front end skipped: tracks of {tracks_dir}")
        summary = {"frames": num_frames, "reused_tracks": str(tracks_dir)}
    else:
        tracks_dir = out_dir / "tracks"
        summary = run_frontend(args, dataset, rig, vr, num_frames, out_dir)
    with open(out_dir / "frontend_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    if args.frontend_only:
        print(f"--frontend-only: tracks in {tracks_dir}")
        return

    # --- stage 3: Kimera ---------------------------------------------------------
    binary = Path(args.kimera_bin)
    if not binary.is_file():
        raise SystemExit(f"{binary} not found: build Kimera with scripts/setup_pod.sh "
                         "(or give --kimera-bin)")
    log_dir = out_dir / "kimera_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    for old in log_dir.glob("*.csv"):
        old.unlink()
    cmd = kimera_command(
        str(binary), dataset_dir, str(params_dir), str(tracks_dir), str(log_dir), num_frames,
        str(Path(args.params_template) / "flags"),
        magsac=(args.kimera_ransac == "magsac"), magsac_px=args.magsac_px,
        extra=shlex.split(args.kimera_args))
    print("running: " + " ".join(shlex.quote(c) for c in cmd))
    timeout = 60.0 * args.kimera_timeout_min if args.kimera_timeout_min else None
    seconds = run_kimera(cmd, str(out_dir / "kimera.log"), timeout)

    est_t, est_p, est_q, values = read_trajectory(str(log_dir))
    covered = (est_t[-1] - est_t[0]) / max(int(stamps[-1] - stamps[0]), 1)
    print(f"Kimera: {seconds:.1f} s for {num_frames} frames ({1e3 * seconds / num_frames:.0f} "
          f"ms/frame); {len(est_t)} keyframe poses over {100 * covered:.0f} % of the time span")
    with open(out_dir / "estimate.txt", "w") as f:
        f.write("# timestamp[ns] tx ty tz qx qy qz qw (world from IMU, one row per keyframe)\n")
        for t, p, q in zip(est_t.tolist(), est_p.tolist(), est_q.tolist()):
            f.write(f"{t} {p[0]:.9f} {p[1]:.9f} {p[2]:.9f} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")
    with open(out_dir / "trajectory_tum.txt", "w") as f:
        for t, p, q in zip(est_t.tolist(), est_p.tolist(), est_q.tolist()):
            f.write(f"{t * 1e-9:.9f} {p[0]:.9f} {p[1]:.9f} {p[2]:.9f} "
                    f"{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")
    with open(out_dir / "states.csv", "w") as f:
        f.write("timestamp_ns,px,py,pz,qx,qy,qz,qw,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz\n")
        for t, p, q, v in zip(est_t.tolist(), est_p.tolist(), est_q.tolist(), values[:, 7:16].tolist()):
            f.write(",".join([str(t)] + [f"{x:.9f}" for x in (p + q + v)]) + "\n")
    kimera_info = {"wall_s": seconds, "keyframes": int(len(est_t)), "time_covered": float(covered)}
    summary["kimera"] = kimera_info
    with open(out_dir / "frontend_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    if covered < 0.9:
        print(f"WARNING: the trajectory covers only {100 * covered:.0f} % of the frames "
              f"(see {out_dir / 'kimera.log'})")

    # --- stage 4: evaluation against ground truth --------------------------------
    if gt is None:
        print("no ground truth: skipping metrics.csv and trajectory_plot.png")
        return
    est = Trajectory(est_t, est_p, est_q)

    def run_eval(sensor: str, align: str):
        return evaluate(est, gt, T_body_sensor=rig.T_imu_cam[0] if sensor == "cam0" else None,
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
        try:
            sim3 = run_eval(gt_sensor, "sim3")
            print(f"scale check (sim3): scale {sim3.scale:.4f}, ATE rmse "
                  f"{sim3.metrics['ATE']['rmse']:.4f} m (1.0 = the estimate has the metric scale)")
        except ValueError:
            pass

    from kosha_kimera.plotting import plot_trajectories

    lo, hi = max(est_t[0], gt.t_ns[0]), min(est_t[-1], gt.t_ns[-1])
    e_sel = (est_t >= lo) & (est_t <= hi)
    g_sel = (gt.t_ns >= lo) & (gt.t_ns <= hi)
    ate = result.metrics["ATE"]
    plot_trajectories(
        str(out_dir / "trajectory_plot.png"), result.est_aligned[e_sel], gt.pos[g_sel],
        title=(f"Kimera-VIO + DISK/LightGlue/MAGSAC++ vs ground truth ({args.align} aligned)  -  "
               f"ATE rmse {ate['rmse']:.3f} m, median {ate['median']:.3f} m"))
    print(f"results: {out_dir}")


def main() -> None:
    args = parse_args()
    tags = list(args.tags)
    if tags == ["all"]:
        tags = sorted(p.name for p in Path(args.data_root).iterdir()
                      if (p / "calibration.json").is_file())
    if not tags:
        run_sequence(resolve_paths(args, None))
        return
    if len(tags) > 1 and (args.dataset_path or args.output or args.reuse_tracks):
        raise SystemExit("--dataset-path, --output and --reuse-tracks work with one sequence only")
    failed = []
    for tag in tags:
        print(f"\n=== {tag} ===")
        try:
            run_sequence(resolve_paths(args, tag))
        except Exception as exc:  # keep going with the other sequences
            if len(tags) == 1:
                raise
            print(f"ERROR in {tag}: {type(exc).__name__}: {exc}")
            failed.append(tag)
    if failed:
        raise SystemExit("failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
