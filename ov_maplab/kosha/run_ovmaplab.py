#!/usr/bin/env python3
"""OpenVINS (the estimator of ov_maplab) with the Kosha front end on LaMAria.

    python run_ovmaplab.py R_01_easy --max-frames 1000
    python run_ovmaplab.py R_01_easy R_02_easy R_03_easy
    python run_ovmaplab.py --dataset-path <dir> --calib <json> --gt <poses> --output <dir>

Per sequence:
  1. calibration.json -> OpenVINS configuration (openvins_config/),
  2. front end: DISK + LightGlue + MAGSAC++ tracks of cam0 and cam1 -> tracks.bin,
  3. estimator: kosha_serial_msckf (OpenVINS MSCKF, C++) -> estimate.txt,
  4. comparison with the ground truth: metrics.csv, trajectory_plot.png.

Input:  <data-root>/<tag>/{cam0,cam1,imu0,calibration.json,gt/pose_gt.txt}
Output: <output-root>/<tag>/<run-name>/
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
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

KOSHA = Path(__file__).resolve().parent
sys.path.insert(0, str(KOSHA))

from kosha_ovmaplab.calibration import (  # noqa: E402
    ESTIMATOR_DEFAULTS, load_calibration, parse_override, write_openvins_config,
)
from kosha_ovmaplab.dataset import EurocDataset  # noqa: E402
from kosha_ovmaplab.evaluation import (  # noqa: E402
    Trajectory, evaluate, load_trajectory, write_metrics_csv,
)
from kosha_ovmaplab.tracks_io import TrackWriter, track_statistics  # noqa: E402

DEFAULT_DATA_ROOT = "/workspace/prateeth/lamaria/data/training"
DEFAULT_OUTPUT_ROOT = "/workspace/prateeth/lamaria/benchmark-vio-out/ov_maplab"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tags", nargs="*", help="sequence names under --data-root, e.g. R_01_easy")

    g = p.add_argument_group("paths")
    g.add_argument("--data-root", default=os.environ.get("DATA_ROOT", DEFAULT_DATA_ROOT))
    g.add_argument("--output-root", default=os.environ.get("OUTPUT_ROOT", DEFAULT_OUTPUT_ROOT))
    g.add_argument("--run-name", default=None, help="folder name of the run (default: date and time)")
    g.add_argument("--dataset-path", default=None, help="ASL folder (instead of a tag)")
    g.add_argument("--calib", default=None, help="LaMAria pinhole calibration or Basalt calibration JSON")
    g.add_argument("--gt", default=None, help="ground truth: timestamp tx ty tz qx qy qz qw")
    g.add_argument("--gt-format", choices=["auto", "tum", "euroc"], default="auto")
    g.add_argument("--output", default=None, help="output folder (instead of output-root/tag/run-name)")
    g.add_argument("--backend-binary", default=os.environ.get("KOSHA_OV_BINARY"),
                   help="kosha_serial_msckf (default: bin/kosha_serial_msckf, linked by scripts/setup_pod.sh)")

    g = p.add_argument_group("data")
    g.add_argument("--max-frames", type=int, default=0, help="process only the first N frames (0: all)")
    g.add_argument("--mono", action="store_true", help="use cam0 only")
    g.add_argument("--io-workers", type=int, default=16, help="threads reading images ahead")
    g.add_argument("--imu-intrinsics", default=None,
                   help="imu_intrinsics.json written by check_calibration.py of Basalt-VIO-Kosha: "
                        "corrects the raw IMU samples (gyroscope matrix, both biases)")

    g = p.add_argument_group("front end (DISK + LightGlue + MAGSAC++)")
    g.add_argument("--device", default=None, help="device for the networks (default: cuda if available)")
    g.add_argument("--max-detections", type=int, default=1024, help="DISK keypoints per image")
    g.add_argument("--grid-size", type=int, default=40, help="cell size [px] for new tracks")
    g.add_argument("--magsac-px", type=float, default=1.5, help="MAGSAC++ inlier threshold [px]")
    g.add_argument("--no-stereo", action="store_true",
                   help="do not link cam0 and cam1 tracks (two independent cameras)")
    g.add_argument("--reuse-tracks", default=None,
                   help="tracks.bin of an earlier run with the same frames: skip the front end")

    g = p.add_argument_group("estimator (OpenVINS)")
    g.add_argument("--imu-noise", choices=["tuned", "datasheet"], default="tuned",
                   help="IMU noise model: the one Basalt-VIO-Kosha uses, or the values of the calibration file")
    g.add_argument("--imu-noise-scale", type=float, default=1.0)
    g.add_argument("--ov-set", action="append", default=[], metavar="KEY=VALUE",
                   help="override an entry of estimator_config.yaml, e.g. --ov-set max_slam=75")
    g.add_argument("--skip-backend", action="store_true", help="front end only")

    g = p.add_argument_group("evaluation")
    g.add_argument("--align", choices=["se3", "sim3"], default="se3", help="alignment of the estimate to the GT")
    g.add_argument("--gt-sensor", choices=["auto", "cam0", "imu"], default="auto",
                   help="sensor the GT poses refer to")
    g.add_argument("--gt-max-gap-ms", type=float, default=200.0)
    g.add_argument("--relative-interval-s", type=float, default=1.0)
    args = p.parse_args()
    if not args.tags and not args.dataset_path:
        p.error("give a sequence name or --dataset-path")
    if args.tags and (args.dataset_path or args.output) and len(args.tags) > 1:
        p.error("--dataset-path / --output work with one sequence")
    return args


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
        raise ValueError(f"{path}: implausible IMU intrinsics (matrix {M.tolist()}, gyro bias "
                         f"{bg.tolist()}, accel bias {ba.tolist()})")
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
    if not args.calib:
        raise FileNotFoundError("--calib is required with --dataset-path")
    for name in ("dataset_path", "calib", "gt", "imu_intrinsics", "reuse_tracks"):
        value = getattr(args, name)
        if value and not Path(value).exists():
            raise FileNotFoundError(f"--{name.replace('_', '-')}: {value} does not exist")
    return args


def find_backend(args: argparse.Namespace) -> str:
    candidates = [args.backend_binary, str(KOSHA / "bin" / "kosha_serial_msckf")]
    for c in candidates:
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError(
        "the estimator binary kosha_serial_msckf was not found. Build it once with\n"
        f"  bash {KOSHA / 'scripts' / 'setup_pod.sh'}\n"
        "or pass --backend-binary / set KOSHA_OV_BINARY."
    )


# ------------------------------------------------------------------ stages --

def run_frontend(args, dataset, rig, num_frames: int, num_cams: int, out_dir: Path) -> dict:
    """Tracks of the first `num_frames` frames -> tracks.bin and frames.csv."""
    import cv2
    import torch
    from tqdm import tqdm

    from kosha_ovmaplab.frontend import FrontendConfig, LearnedFrontend

    torch.manual_seed(0)
    cfg = FrontendConfig(
        max_detections=args.max_detections, grid_size=args.grid_size,
        magsac_px_threshold=args.magsac_px, stereo=not args.no_stereo,
    )
    frontend = LearnedFrontend(rig.cameras[:num_cams], cfg, device=args.device)
    print(f"front end: DISK ({cfg.max_detections} keypoints) + LightGlue + MAGSAC++ "
          f"({cfg.magsac_px_threshold:g} px) on {frontend.device}, {num_cams} camera(s)"
          + (f", stereo baseline {100 * frontend.stereo_baseline_m:.1f} cm"
             if frontend.E_stereo is not None else ", no stereo links"))
    if frontend.device.type != "cuda":
        print("WARNING: no GPU is used; the front end will be slow")
    assert hasattr(cv2, "USAC_MAGSAC"), "this OpenCV has no MAGSAC++ (need >= 4.5)"

    cols = ["frame", "timestamp_ns"]
    for c in range(num_cams):
        cols += [f"cam{c}_{k}" for k in ("detected", "matched", "tracked", "new", "tracks", "track_age")]
    cols += ["stereo_matched", "stereo_verified", "stereo", "ms"]
    rows = []
    t_start = time.perf_counter()
    with TrackWriter(str(out_dir / "tracks.bin"), num_cams) as writer:
        frames = dataset.iter_images(range(num_frames), workers=args.io_workers)
        for i, images in tqdm(frames, total=num_frames, desc="front end", unit="frame",
                              mininterval=5.0, file=sys.stdout):
            t0 = time.perf_counter()
            obs = frontend.process(images[:num_cams])
            t_ns = int(dataset.image_t_ns[i])
            writer.write(t_ns, obs.ids, obs.points)
            row = [i, t_ns]
            for c in range(num_cams):
                age = obs.track_age[c]
                row += [obs.detected[c], obs.matched[c], obs.tracked[c], obs.new[c],
                        len(obs.ids[c]), "" if np.isnan(age) else f"{age:.0f}"]
            row += [obs.stereo_matched, obs.stereo_verified, obs.stereo,
                    f"{1e3 * (time.perf_counter() - t0):.1f}"]
            rows.append(row)
    seconds = time.perf_counter() - t_start

    with open(out_dir / "frames.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)

    def med(name, skip_first=True):
        k = cols.index(name)
        vals = [float(r[k]) for r in rows[1 if skip_first else 0:] if r[k] != ""]
        return float(np.median(vals)) if vals else float("nan")

    summary = {
        "frames": num_frames,
        "cameras": num_cams,
        "frontend_seconds": seconds,
        "frontend_fps": num_frames / max(seconds, 1e-9),
        "stage_seconds": {k: round(v, 2) for k, v in frontend.timings.items()},
        "stereo_per_frame_median": med("stereo") if num_cams > 1 else 0.0,
        "stereo_verified_per_frame_median": med("stereo_verified") if num_cams > 1 else 0.0,
    }
    for c in range(num_cams):
        for k in ("detected", "matched", "tracked", "new", "tracks", "track_age"):
            summary[f"cam{c}_{k}_median"] = med(f"cam{c}_{k}")
    return summary


def write_imu_csv(dataset, t_first_ns: int, t_last_ns: int, path: Path) -> int:
    """IMU samples from 5 s before the first to 1 s after the last frame, in
    the ASL column order (gyroscope first)."""
    sel = (dataset.imu_t_ns >= t_first_ns - 5_000_000_000) & (dataset.imu_t_ns <= t_last_ns + 1_000_000_000)
    t, g, a = dataset.imu_t_ns[sel], dataset.gyro[sel], dataset.accel[sel]
    with open(path, "w") as f:
        f.write("#timestamp [ns],w_x [rad/s],w_y,w_z,a_x [m/s^2],a_y,a_z\n")
        for k in range(len(t)):
            f.write(f"{int(t[k])},{g[k, 0]:.9g},{g[k, 1]:.9g},{g[k, 2]:.9g},"
                    f"{a[k, 0]:.9g},{a[k, 1]:.9g},{a[k, 2]:.9g}\n")
    return int(len(t))


def run_backend(binary: str, out_dir: Path) -> dict:
    """Run kosha_serial_msckf; its output goes to backend.log, the lines of
    the runner itself ("[kosha]: ...") also to the console."""
    cmd = [binary, str(out_dir / "openvins_config" / "estimator_config.yaml"),
           str(out_dir / "tracks.bin"), str(out_dir / "imu.csv"), str(out_dir)]
    print("estimator: " + " ".join(cmd))
    with open(out_dir / "backend.log", "w") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace", bufsize=1)
        for line in proc.stdout:
            log.write(line)
            if line.startswith("[kosha]") or line.startswith("ERROR"):
                print(line.rstrip())
        code = proc.wait()
    info = {"return_code": code}
    summary = out_dir / "backend_summary.txt"
    if summary.is_file():
        for line in summary.read_text().splitlines():
            if " = " in line:
                k, v = line.split(" = ", 1)
                info[k.strip()] = v.strip()
    if code not in (0, 3):
        tail = (out_dir / "backend.log").read_text(errors="replace").splitlines()[-25:]
        print("\n".join(tail))
        raise RuntimeError(f"kosha_serial_msckf stopped with code {code} (log: {out_dir / 'backend.log'})")
    if code == 3:
        print("WARNING: the estimate diverged; the poses up to that frame are evaluated")
    return info


def evaluate_run(args, rig, out_dir: Path):
    """estimate.txt against the ground truth -> metrics.csv, trajectory_plot.png."""
    from kosha_ovmaplab.plotting import plot_trajectories

    est = load_trajectory(str(out_dir / "estimate.txt"), "tum")
    with open(out_dir / "trajectory_tum.txt", "w") as f:
        for t, p, q in zip(est.t_ns, est.pos, est.quat):
            f.write(f"{t * 1e-9:.9f} {p[0]:.9f} {p[1]:.9f} {p[2]:.9f} "
                    f"{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")
    if not args.gt:
        print("no ground truth given: skipping metrics.csv and trajectory_plot.png")
        return None
    gt = load_trajectory(args.gt, args.gt_format)
    T_i_c0 = rig.cameras[0].T_imu_cam

    def run_eval(sensor: str, align: str):
        return evaluate(
            est, gt,
            T_body_sensor=T_i_c0 if sensor == "cam0" else None,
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
    for name, s in result.metrics.items():
        print(f"{name:13s} [{result.units[name]:3s}] rmse {s['rmse']:.4f}  "
              f"mean {s['mean']:.4f}  median {s['median']:.4f}")
    print(f"alignment: {args.align}, scale {result.scale:.4f}, {result.num_matched} GT poses evaluated")
    if args.align == "se3":
        # the scale a similarity alignment would choose: 1 for a metric estimate
        sim3 = run_eval(gt_sensor, "sim3")
        print(f"scale check (sim3): scale {sim3.scale:.4f}, ATE rmse {sim3.metrics['ATE']['rmse']:.4f} m")

    lo, hi = max(est.t_ns[0], gt.t_ns[0]), min(est.t_ns[-1], gt.t_ns[-1])
    e_sel = (est.t_ns >= lo) & (est.t_ns <= hi)
    g_sel = (gt.t_ns >= lo) & (gt.t_ns <= hi)
    ate = result.metrics["ATE"]
    plot_trajectories(
        str(out_dir / "trajectory_plot.png"),
        result.est_aligned[e_sel],
        gt.pos[g_sel],
        title=(f"ov_maplab (OpenVINS) + DISK/LightGlue/MAGSAC++ vs ground truth ({args.align} aligned)"
               f"  -  ATE rmse {ate['rmse']:.3f} m, median {ate['median']:.3f} m"),
    )
    return result


# ---------------------------------------------------------------- sequence --

def run_sequence(args: argparse.Namespace) -> None:
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"output folder: {out_dir}")
    with open(out_dir / "run_config.json", "w") as f:
        json.dump({"command": " ".join(sys.argv), "options": dict(sorted(vars(args).items()))},
                  f, indent=2, default=str)
    binary = None if args.skip_backend else find_backend(args)  # fail before the long part

    # --- calibration -> OpenVINS configuration -------------------------------
    rig = load_calibration(args.calib, args.imu_noise, args.imu_noise_scale)
    for note in rig.notes:
        print("WARNING: " + note)
    num_cams = 1 if args.mono else min(2, len(rig.cameras))
    overrides = dict(parse_override(text, ESTIMATOR_DEFAULTS) for text in args.ov_set)
    settings = write_openvins_config(rig, str(out_dir / "openvins_config"), overrides, num_cams)
    n = rig.imu_noise
    print(f"calibration {args.calib} -> {out_dir / 'openvins_config'}")
    for c, cam in enumerate(rig.cameras[:num_cams]):
        print(f"  cam{c}: {cam.width} x {cam.height}, focal {cam.focal:.1f} px")
    print(f"  IMU noise ({args.imu_noise}, x{args.imu_noise_scale:g}): accelerometer "
          f"{n['accelerometer_noise_density']:.2e}, gyroscope {n['gyroscope_noise_density']:.2e}, "
          f"bias random walks {n['accelerometer_random_walk']:.2e} / {n['gyroscope_random_walk']:.2e}")
    if overrides:
        print("  estimator overrides: " + ", ".join(f"{k}={v}" for k, v in overrides.items()))

    # --- data ----------------------------------------------------------------
    dataset = EurocDataset(args.dataset_path)
    if num_cams == 2 and not dataset.stereo:
        raise ValueError(f"{args.dataset_path} has no cam1 folder; run with --mono")
    num_frames = len(dataset) if args.max_frames <= 0 else min(len(dataset), args.max_frames)
    t_first, t_last = int(dataset.image_t_ns[0]), int(dataset.image_t_ns[num_frames - 1])
    rate = (num_frames - 1) / max((t_last - t_first) * 1e-9, 1e-9)
    print(f"sequence {dataset.root}: {num_frames} of {len(dataset)} frames "
          f"({(t_last - t_first) * 1e-9:.1f} s at {rate:.1f} Hz), {len(dataset.imu_t_ns)} IMU samples")
    if args.imu_intrinsics:
        M, bg, ba = load_imu_intrinsics(args.imu_intrinsics)
        dataset.gyro = np.ascontiguousarray(dataset.gyro @ M.T - bg)
        dataset.accel = np.ascontiguousarray(dataset.accel - ba)
        print(f"IMU intrinsics from {args.imu_intrinsics}: gyroscope bias "
              f"{np.round(np.degrees(bg), 3)} deg/s, scale {np.round(np.diag(M), 4)}, "
              f"accelerometer bias {np.round(ba, 3)} m/s^2")
    else:
        print("IMU samples are used raw (no --imu-intrinsics): the estimator estimates the biases")

    # --- front end -------------------------------------------------------------
    summary = {"frontend": "DISK + LightGlue (kornia) + MAGSAC++"}
    tracks_path = out_dir / "tracks.bin"
    if args.reuse_tracks:
        if Path(args.reuse_tracks).resolve() != tracks_path.resolve():
            import shutil
            shutil.copyfile(args.reuse_tracks, tracks_path)
        print(f"front end skipped: tracks from {args.reuse_tracks}")
        summary["reused_tracks"] = str(args.reuse_tracks)
    else:
        summary.update(run_frontend(args, dataset, rig, num_frames, num_cams, out_dir))
    stats = track_statistics(str(tracks_path))
    summary.update(stats)
    if args.reuse_tracks and stats["frames"] != num_frames:
        print(f"note: the reused track file holds {stats['frames']} frames; these are processed")
    with open(out_dir / "frontend_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    if "frontend_fps" in summary:
        print(f"front end: {summary['frontend_fps']:.1f} frames/s; per frame (median) cam0 "
              f"{summary['cam0_tracks_median']:.0f} tracks, {summary['cam0_tracked_median']:.0f} continued "
              f"of {summary['cam0_matched_median']:.0f} LightGlue matches, "
              f"{summary['stereo_per_frame_median']:.0f} stereo")
    if stats["tracks"]:
        print(f"tracks: {stats['tracks']} in {stats['frames']} frames, length mean "
              f"{stats['track_length_mean']:.1f} / median {stats['track_length_median']:.0f} / "
              f"90 % {stats['track_length_p90']:.0f} frames, "
              f"{stats['tracks_in_several_cameras']} seen by both cameras")
    if args.skip_backend:
        print("--skip-backend: stopping after the front end")
        return

    # --- estimator -------------------------------------------------------------
    num_imu = write_imu_csv(dataset, t_first, t_last, out_dir / "imu.csv")
    if num_imu < 10:
        raise ValueError("no IMU samples in the time span of the images; do both use the same clock?")
    info = run_backend(binary, out_dir)
    summary["backend"] = info
    with open(out_dir / "frontend_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"estimator: {info.get('poses', '?')} poses for {info.get('frames', '?')} frames, "
          f"initialized at frame {info.get('init_frame', '?')}, "
          f"{info.get('zero_velocity_updates', '?')} zero-velocity updates, "
          f"camera-IMU time offset {float(info.get('cam_imu_dt_s', 'nan')) * 1e3:.2f} ms")

    # --- evaluation against ground truth -----------------------------------------
    evaluate_run(args, rig, out_dir)
    print(f"results written to {out_dir.resolve()}")


def main() -> None:
    args = parse_args()
    args.run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    tags = args.tags or [None]
    failed = []
    for tag in tags:
        if tag:
            print(f"\n=== {tag}")
        try:
            run_sequence(resolve_paths(args, tag))
        except Exception:
            traceback.print_exc()
            failed.append(tag or args.dataset_path)
    if failed:
        print("FAILED: " + " ".join(str(t) for t in failed), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
