#!/usr/bin/env python3
"""PL-VIO with a learned point front end on LaMAria sequences.

    python run_plvio.py R_01_easy --frontend xfeat      Algorithm 1: XFeat + LighterGlue -> SupeRANSAC
    python run_plvio.py R_01_easy --frontend aliked     Algorithm 2: ALIKED + LightGlue  -> SupeRANSAC
    python run_plvio.py R_01_easy --frontend eloftr     Algorithm 3: Efficient LoFTR     -> SupeRANSAC
    python run_plvio.py R_01_easy --frontend klt        PL-VIO's own point tracker (baseline)
    python run_plvio.py R_01_easy R_02_easy             several sequences
    python run_plvio.py R_01_easy --max-frames 1000     first 1000 images

    reads   <data-root>/<tag>/{cam0,imu0,calibration.json,gt/pose_gt.txt}
    writes  <output-root>/<tag>/<run-name>/      results of this run
            <output-root>/<tag>/_features_*/     feature files (reused by later runs)

Explicit paths instead of a tag:

    python run_plvio.py --dataset-path <asl dir> --calib <calibration.json> \
        --gt <pose file> --output <dir>

Three stages; only the first differs between the algorithms:
  1. front end   points: one of the algorithms above; lines: LSD + LBD as in
                 PL-VIO. Written to a feature file.
  2. estimator   PL-VIO's sliding-window optimizer (C++, plvio_offline) reads
                 the feature file and the IMU samples.
  3. evaluate    ATE, APE rotation, RTE, RRE against the ground truth, with the
                 evaluation code of Basalt-VIO-Kosha.

Options may be written with '-' or '_' (--max-frames or --max_frames).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from kosha_plvio import extract  # noqa: E402
from kosha_plvio.calibration import (  # noqa: E402
    imu_noise, imu_rate_hz, load_calibration, write_plvio_config)
from kosha_plvio.dataset import EurocDataset  # noqa: E402
from kosha_plvio.evaluation import (  # noqa: E402
    Trajectory, evaluate, load_trajectory, write_metrics_csv)

DEFAULT_DATA_ROOT = "/workspace/prateeth/lamaria/data/training"
DEFAULT_OUTPUT_ROOT = "/workspace/prateeth/lamaria/benchmark-vio-out/plvio"
BINARY_CANDIDATES = [
    HERE / "bin" / "plvio_offline",  # link made by scripts/setup_pod.sh
    Path(__file__).resolve().parents[3] / "benchmark-vio-build/plvio/build/plvio_offline",
    Path("/workspace/prateeth/benchmark-vio-build/plvio/build/plvio_offline"),
    Path("/workspace/benchmark-vio-build/plvio/build/plvio_offline"),
]

# Messages of the estimator that explain a failed or late initialization.
EXIT_NOT_INITIALIZED = 3
# PL-VIO's configurations stop the sliding-window solver after 8 iterations to
# stay real time. Offline there is no such limit.
DEFAULT_ITERATIONS = 30
LEARNED = ("xfeat", "aliked", "eloftr", "disk")


class NotInitialized(RuntimeError):
    """The estimator processed the images but never produced a pose."""


INIT_MESSAGES = {
    "IMU excitation not enouth": "too little IMU excitation",
    "Not enough features or parallax": "too few features or too little parallax",
    "misalign visual structure with IMU": "visual-inertial alignment failed",
    "solve g failed": "gravity refinement failed",
}


def default_binary() -> str:
    env = os.environ.get("PLVIO_BIN")
    if env:
        return env
    for cand in BINARY_CANDIDATES:
        if cand.is_file():
            return str(cand)
    return str(BINARY_CANDIDATES[0])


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
    g.add_argument("--output", default=None,
                   help="result folder (instead of output-root/tag/run-name)")
    g.add_argument("--plvio-bin", default=default_binary(),
                   help="plvio_offline executable built by scripts/setup_pod.sh")
    g.add_argument("--features-dir", default=None,
                   help="folder of the feature file (default: <output-root>/<tag>/_features_...)")

    g = p.add_argument_group("run")
    g.add_argument("--max-frames", type=int, default=None, help="use only the first N images")
    g.add_argument("--stride", type=int, default=1, help="use every N-th image")
    g.add_argument("--features-only", action="store_true", help="stop after stage 1")
    g.add_argument("--no-reuse", action="store_true",
                   help="run the front end again even if a matching feature file exists")
    g.add_argument("--device", default=None, help="device of the networks (default: auto)")
    g.add_argument("--io-workers", type=int, default=16, help="threads reading images ahead")

    g = p.add_argument_group("front end")
    g.add_argument("--frontend", choices=["xfeat", "aliked", "eloftr", "disk", "klt"],
                   default="xfeat",
                   help="xfeat: XFeat + LighterGlue; aliked: ALIKED + LightGlue; eloftr: "
                        "Efficient LoFTR; disk: DISK + LightGlue (first front end); klt: "
                        "PL-VIO's own point tracker (KLT + RANSAC), for the baseline")
    g.add_argument("--ransac", choices=["superansac", "magsac"], default="superansac",
                   help="robust essential matrix that verifies the matches (not used by klt)")
    g.add_argument("--ransac-px", type=float, default=1.5,
                   help="inlier threshold of the robust estimator [px]")
    g.add_argument("--lines", choices=["lsd", "none"], default="lsd",
                   help="lsd: PL-VIO's line features (LSD + LBD); none: points only")
    g.add_argument("--max-detections", type=int, default=1024,
                   help="keypoints per image (xfeat, aliked, disk)")
    g.add_argument("--grid-size", type=int, default=40,
                   help="new tracks: one per empty cell of this size [px]")
    g.add_argument("--max-tracks", type=int, default=300,
                   help="no new tracks beyond this many points per image (0: no limit)")

    g = p.add_argument_group("estimator")
    g.add_argument("--imu-noise", choices=["kosha", "datasheet", "plvio"], default="kosha",
                   help="kosha: the noise model Basalt-VIO-Kosha uses, converted to PL-VIO's "
                        "per-sample values; datasheet: the densities of the calibration file, "
                        "converted; plvio: the values PL-VIO ships for EuRoC")
    g.add_argument("--imu-noise-scale", type=float, default=1.0,
                   help="multiplies the four IMU noise values")
    g.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS,
                   help="solver iterations per image of the sliding-window optimization "
                        "(max_num_iterations; PL-VIO's real-time configuration uses 8)")
    g.add_argument("--estimate-extrinsic", type=int, choices=[0, 1], default=1,
                   help="1: the estimator refines the camera pose in the IMU frame around the "
                        "calibrated value; 0: the calibrated value is kept fixed")
    g.add_argument("--imu-intrinsics", default="auto",
                   help="imu_intrinsics.json of Basalt-VIO-Kosha's check_calibration.py (gyroscope "
                        "matrix, both biases): corrects the raw IMU samples. auto: use the file "
                        "if one is found for the sequence; none: raw samples")
    g.add_argument("--imu-time-shift-ms", type=float, default=0.0,
                   help="added to the IMU timestamps (camera-IMU time offset)")
    g.add_argument("--plvio-set", action="append", default=[], metavar="KEY=VALUE",
                   help="override an estimator setting, e.g. --plvio-set keyframe_parallax=8 "
                        "(max_solver_time, max_num_iterations, keyframe_parallax, acc_n, gyr_n, "
                        "acc_w, gyr_w, g_norm, estimate_extrinsic); may be repeated")
    g.add_argument("--verbose-estimator", action="store_true",
                   help="keep the estimator's solver reports in plvio.log (large)")

    g = p.add_argument_group("evaluation")
    g.add_argument("--gt-format", choices=["auto", "tum", "euroc"], default="auto")
    g.add_argument("--gt-sensor", choices=["auto", "cam0", "imu"], default="auto",
                   help="sensor the GT poses refer to")
    g.add_argument("--align", choices=["se3", "sim3"], default="se3")
    g.add_argument("--gt-max-gap-ms", type=float, default=200.0)
    g.add_argument("--relative-interval-s", type=float, default=1.0)
    return p.parse_args([_normalize(a) for a in sys.argv[1:]])


def _normalize(arg: str) -> str:
    """--max_frames and --max-frames are the same option. Values are left alone."""
    if not arg.startswith("--") or " " in arg:
        return arg
    name, sep, value = arg.partition("=")
    return name.replace("_", "-") + sep + value


def parse_overrides(items):
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--plvio-set expects KEY=VALUE, got {item!r}")
        try:
            out[key.strip()] = float(value)
        except ValueError:
            raise SystemExit(f"--plvio-set {item!r}: the value is not a number")
    return out


# ----------------------------------------------------------------- stage 1 ----


def frontend_settings(args, calib, first_image_ns: int):
    """Everything the content of the feature file depends on."""
    from kosha_plvio.lines import LineConfig
    from kosha_plvio.ransac import RansacConfig

    ransac = RansacConfig(method=args.ransac, threshold_px=args.ransac_px)
    if args.frontend == "klt":
        from kosha_plvio.klt import KltConfig
        point_cfg = KltConfig()
    elif args.frontend == "eloftr":
        from kosha_plvio.frontend_eloftr import EloftrConfig
        point_cfg = EloftrConfig(grid_size=args.grid_size, max_tracks=args.max_tracks,
                                 ransac=ransac)
    else:
        from kosha_plvio.frontend import FrontendConfig
        point_cfg = FrontendConfig(
            detector=args.frontend, max_detections=args.max_detections,
            grid_size=args.grid_size, max_tracks=args.max_tracks, ransac=ransac)
    return {
        "frontend": args.frontend,
        "points": asdict(point_cfg),
        "lines": asdict(LineConfig()) if args.lines == "lsd" else None,
        "stride": args.stride,
        "first_image_ns": first_image_ns,
        "camera": [float(v) for v in calib.K] + [int(calib.size[0]), int(calib.size[1])],
    }, point_cfg


def features_dir(args, settings: dict, out_root_for_tag: Path) -> Path:
    if args.features_dir:
        return Path(args.features_dir)
    key = hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:8]
    lines = "lines" if settings["lines"] else "nolines"
    return out_root_for_tag / f"_features_{args.frontend}_{lines}_{key}"


def run_frontend(args, dataset, calib, indices, work_dir: Path, settings: dict, point_cfg) -> None:
    import cv2

    cv2.setRNGSeed(0)  # RANSAC sampling of OpenCV: repeatable runs
    if args.frontend == "klt":
        from kosha_plvio.klt import KltFrontend

        frontend = KltFrontend(calib, point_cfg)
        print(f"front end: {frontend.name}")
    else:
        import torch
        from kosha_plvio.ransac import superansac_available

        if args.ransac == "superansac" and not superansac_available():
            raise SystemExit(
                "SupeRANSAC (Python module pysuperansac) is not installed in this environment.\n"
                f"Install it with:  bash {HERE / 'scripts' / 'setup_pod.sh'}\n"
                "or run with --ransac magsac (MAGSAC++ of OpenCV).")
        torch.manual_seed(0)
        if args.frontend == "eloftr":
            from kosha_plvio.frontend_eloftr import EloftrFrontend

            frontend = EloftrFrontend(calib, point_cfg, args.device)
        else:
            from kosha_plvio.frontend import LearnedFrontend

            frontend = LearnedFrontend(calib, point_cfg, args.device)
        print(f"front end: {frontend.name} on {frontend.device}")
        if frontend.device.type != "cuda":
            print("WARNING: no GPU visible to torch; the networks run on the CPU (slow)")
    tracker = None
    if args.lines == "lsd":
        from kosha_plvio.lines import LineTracker

        tracker = LineTracker()
    meta = extract.extract_features(
        dataset, calib, str(work_dir), indices, frontend, tracker, settings,
        io_workers=args.io_workers)
    print(f"front end: {meta['frames']} images in {meta['seconds']:.1f} s "
          f"({meta['frames'] / max(meta['seconds'], 1e-9):.1f} fps) -> {work_dir / extract.FEATURES}")


# ------------------------------------------------------------ IMU samples ----


def find_imu_intrinsics(args) -> str:
    """Path of the imu_intrinsics.json to apply, or "" for none."""
    choice = args.imu_intrinsics
    if choice in ("none", ""):
        return ""
    if choice != "auto":
        if not Path(choice).is_file():
            raise SystemExit(f"--imu-intrinsics: {choice} does not exist")
        return choice
    candidates = []
    if args.dataset_path:
        candidates.append(Path(args.dataset_path) / "imu_intrinsics.json")
    if args.tag:
        candidates.append(Path(args.output_root) / args.tag / "imu_intrinsics.json")
        # where check_calibration.py of Basalt-VIO-Kosha writes it
        kosha_out = Path(args.output_root).parent.parent / "basalt-vio-out"
        if kosha_out.is_dir():
            candidates += sorted(kosha_out.glob(f"*/{args.tag}/*/imu_intrinsics.json"), reverse=True)
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return ""


def load_imu_intrinsics(path: str):
    """imu_intrinsics.json -> (gyro matrix 3x3, gyro bias, accel bias), as in
    Basalt-VIO-Kosha: gyro = M @ gyro_raw - gyro_bias; accel = accel_raw - accel_bias."""
    with open(path) as f:
        d = json.load(f)
    M = np.asarray(d.get("gyro_matrix", np.eye(3)), dtype=np.float64).reshape(3, 3)
    bg = np.asarray(d.get("gyro_bias", [0, 0, 0]), dtype=np.float64).reshape(3)
    ba = np.asarray(d.get("accel_bias", [0, 0, 0]), dtype=np.float64).reshape(3)
    if not (np.isfinite(M).all() and np.isfinite(bg).all() and np.isfinite(ba).all()):
        raise SystemExit(f"{path}: values are not finite")
    if np.abs(M - np.eye(3)).max() > 0.1 or np.abs(bg).max() > 0.2 or np.abs(ba).max() > 3.0:
        raise SystemExit(f"{path}: implausible IMU intrinsics (matrix {M.tolist()}, gyro bias "
                         f"{bg.tolist()}, accel bias {ba.tolist()})")
    return M, bg, ba


def prepare_imu(args, dataset, out_dir: Path, summary: dict) -> Path:
    """The IMU file given to the estimator: the sequence's own imu0/data.csv,
    or a corrected copy in the result folder."""
    raw = dataset.root / "imu0" / "data.csv"
    intr = find_imu_intrinsics(args)
    shift_ns = int(round(args.imu_time_shift_ms * 1e6))
    summary.update(imu_intrinsics=intr or None, imu_time_shift_ms=args.imu_time_shift_ms)
    if not intr and shift_ns == 0:
        print("IMU samples are used raw (no imu_intrinsics.json found or given): the LaMAria "
              "ASL folders hold samples without the factory rectification; the estimator has "
              "to absorb the difference in its biases")
        return raw
    gyro, accel = dataset.gyro, dataset.accel
    if intr:
        M, bg, ba = load_imu_intrinsics(intr)
        gyro = gyro @ M.T - bg
        accel = accel - ba
        print(f"IMU intrinsics from {intr}: gyroscope bias {np.round(np.degrees(bg), 3)} deg/s, "
              f"scale {np.round(np.diag(M), 4)}, accelerometer bias {np.round(ba, 3)} m/s^2")
    if shift_ns:
        print(f"IMU timestamps shifted by {args.imu_time_shift_ms:+.2f} ms")
    path = out_dir / "imu_corrected.csv"
    with open(path, "w") as f:
        f.write("#timestamp [ns],w_x [rad/s],w_y,w_z,a_x [m/s^2],a_y,a_z\n")
        for t, w, a in zip(dataset.imu_t_ns + shift_ns, gyro, accel):
            f.write(f"{int(t)},{w[0]:.9f},{w[1]:.9f},{w[2]:.9f},{a[0]:.9f},{a[1]:.9f},{a[2]:.9f}\n")
    return path


def extrinsics_change(path: Path):
    """plvio_extrinsics.txt -> (rotation [deg], translation [mm]) between the
    calibrated and the estimated camera pose in the IMU frame, or None."""
    from scipy.spatial.transform import Rotation

    rows = {}
    try:
        with open(path) as f:
            for line in f:
                tok = line.split()
                if len(tok) == 8 and not line.startswith("#"):
                    rows[tok[0]] = np.array([float(v) for v in tok[1:]])
    except OSError:
        return None
    if "calibrated" not in rows or "estimated" not in rows:
        return None
    c, e = rows["calibrated"], rows["estimated"]
    d = Rotation.from_quat(c[:4]).inv() * Rotation.from_quat(e[:4])
    return float(np.degrees(d.magnitude())), float(1e3 * np.linalg.norm(e[4:] - c[4:]))


# ----------------------------------------------------------------- stage 2 ----


def run_estimator(cmd, log_path: Path):
    env = dict(os.environ)
    env.setdefault("PLVIO_LOG", "2")  # info: initialization messages go to the log
    print("running: " + " ".join(shlex.quote(c) for c in cmd))
    t0 = time.perf_counter()
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                env=env, text=True, errors="replace")
        for line in proc.stdout:
            log.write(line)
            if line.startswith("[plvio]") or line.startswith("[FATAL]") or line.startswith("[ERROR]"):
                print("  " + line.rstrip(), flush=True)
        code = proc.wait()
    return code, time.perf_counter() - t0


def read_estimator_frames(path: Path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    # a crash can cut the last line short
    return [r for r in rows if r.get("solve_ms") not in (None, "")]


def pose_segments(rows):
    """Runs of consecutive images with a pose that belong to one world frame
    (between two restarts of the estimator). Returns a list of index arrays."""
    segments, current, key = [], [], None
    for i, r in enumerate(rows):
        if r["status"] != "1":
            continue
        if key is not None and r["segment"] != key and current:
            segments.append(np.asarray(current))
            current = []
        key = r["segment"]
        current.append(i)
    if current:
        segments.append(np.asarray(current))
    return segments


def log_message_counts(log_path: Path) -> dict:
    counts = {v: 0 for v in INIT_MESSAGES.values()}
    try:
        with open(log_path, errors="replace") as f:
            for line in f:
                for needle, label in INIT_MESSAGES.items():
                    if needle in line:
                        counts[label] += 1
    except OSError:
        pass
    return counts


# ---------------------------------------------------------------- sequence ----


def resolve_paths(args: argparse.Namespace, tag):
    a = argparse.Namespace(**vars(args))
    a.tag = tag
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
    summary = {"frontend": args.frontend, "ransac": args.ransac if args.frontend in LEARNED else None,
               "lines": args.lines, "imu_noise": args.imu_noise}

    def save_summary():
        with open(out_dir / "run_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    calib = load_calibration(args.calib)
    dataset = EurocDataset(args.dataset_path)
    if args.stride < 1:
        raise SystemExit("--stride must be at least 1")
    indices = list(range(0, len(dataset), args.stride))
    if args.max_frames is not None:
        indices = indices[: max(args.max_frames, 0)]
    if len(indices) < 20:
        raise SystemExit(f"only {len(indices)} images: too few for PL-VIO's initialization")
    num_frames = len(indices)
    span_s = (dataset.image_t_ns[indices[-1]] - dataset.image_t_ns[indices[0]]) * 1e-9
    fps = (num_frames - 1) / span_s if span_s > 0 else 0.0
    rate = imu_rate_hz(dataset.imu_t_ns)
    print(f"sequence {dataset.root}: {len(dataset)} images; using {num_frames} "
          f"({span_s:.1f} s, {fps:.1f} fps), IMU {rate:.0f} Hz")
    print(f"cam0 {calib.size[0]}x{calib.size[1]} px, focal {calib.focal:.1f} px "
          "(PL-VIO is monocular: cam1 is not used)")

    # --- configuration of the estimator --------------------------------------------
    noise = imu_noise(calib, args.imu_noise, rate, args.imu_noise_scale)
    config_path = out_dir / "plvio_config.yaml"
    overrides = {"max_num_iterations": float(args.iterations),
                 "estimate_extrinsic": float(args.estimate_extrinsic)}
    overrides.update(parse_overrides(args.plvio_set))
    settings_written = write_plvio_config(str(config_path), calib, noise, overrides)
    print(f"estimator: {int(settings_written['max_num_iterations'])} solver iterations per image "
          f"(PL-VIO real time: 8), camera-IMU extrinsics "
          + ("refined online around the calibration" if settings_written["estimate_extrinsic"]
             else "fixed to the calibration"))
    print(f"IMU noise ({args.imu_noise}, x{args.imu_noise_scale:g}, per sample at {rate:.0f} Hz): "
          f"acc_n {settings_written['acc_n']:.4g}, gyr_n {settings_written['gyr_n']:.4g}, "
          f"acc_w {settings_written['acc_w']:.4g}, gyr_w {settings_written['gyr_w']:.4g}")
    summary.update(frames=num_frames, fps=round(fps, 2), imu_rate_hz=round(rate, 1),
                   estimator_settings=settings_written)

    # --- 1. front end ----------------------------------------------------------------
    settings, point_cfg = frontend_settings(args, calib, int(dataset.image_t_ns[0]))
    tag_root = Path(args.output_root) / args.tag if args.tag else out_dir
    work_dir = features_dir(args, settings, tag_root)
    if not args.no_reuse and extract.reusable(str(work_dir), settings, num_frames):
        print(f"front end: reusing {work_dir / extract.FEATURES}")
    else:
        run_frontend(args, dataset, calib, indices, work_dir, settings, point_cfg)
    rows = extract.read_frame_stats(str(work_dir), num_frames)
    info = extract.describe(rows)
    summary["front_end"] = info
    summary["features_dir"] = str(work_dir)
    with open(out_dir / "frontend_frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"points per image: median {info['points_median']:.0f} (min {info['points_min']:.0f}), "
          f"{info['tracked_median']:.0f} tracked from the previous image "
          f"(of {info['matched_median']:.0f} matches); median track age "
          f"{info['track_age_median']:.0f} images")
    if args.frontend in LEARNED:
        print(f"outlier rejection: {'SupeRANSAC' if args.ransac == 'superansac' else 'MAGSAC++'} "
              f"on {info['magsac_frames']} of {max(num_frames - 1, 1)} image pairs")
    if args.lines == "lsd":
        print(f"lines per image: median {info['lines_median']:.0f}, "
              f"{info['lines_tracked_median']:.0f} tracked from the previous image")
    save_summary()
    if args.features_only:
        print(f"feature file: {work_dir / extract.FEATURES}")
        return

    # --- 2. PL-VIO estimator -------------------------------------------------------------
    binary = Path(args.plvio_bin)
    if not binary.is_file():
        raise SystemExit(f"plvio_offline executable not found: {binary}\n"
                         f"build it with:  bash {HERE / 'scripts' / 'setup_pod.sh'}")
    frames_csv = out_dir / "plvio_frames.csv"
    if frames_csv.exists():
        frames_csv.unlink()
    imu_path = prepare_imu(args, dataset, out_dir, summary)
    cmd = [str(binary), "--config", str(config_path),
           "--features", str(work_dir / extract.FEATURES),
           "--imu", str(imu_path),
           "--output-dir", str(out_dir), "--max-frames", str(num_frames)]
    if args.lines == "none":
        cmd.append("--no-lines")
    if args.verbose_estimator:
        cmd.append("--verbose")
    code, seconds = run_estimator(cmd, out_dir / "plvio.log")
    print(f"plvio_offline: exit code {code}, {seconds:.1f} s "
          f"({num_frames / max(seconds, 1e-9):.1f} images per second)")
    summary.update(estimator_exit_code=code, estimator_seconds=round(seconds, 1))
    if not frames_csv.is_file():
        save_summary()
        raise RuntimeError(f"plvio_offline wrote no poses (log: {out_dir / 'plvio.log'})")

    est_rows = read_estimator_frames(frames_csv)
    segments = pose_segments(est_rows)
    num_poses = int(sum(len(s) for s in segments))
    restarts = max((int(r["segment"]) for r in est_rows), default=0)
    first_pose = next((i for i, r in enumerate(est_rows) if r["status"] == "1"), None)
    messages = log_message_counts(out_dir / "plvio.log")
    summary.update(estimator_frames=len(est_rows), poses=num_poses, restarts=restarts,
                   segments=len(segments), first_pose_frame=first_pose,
                   initialization_messages=messages)
    print(f"estimator: {len(est_rows)} images, {num_poses} with a pose "
          f"({100.0 * num_poses / max(num_frames, 1):.1f} %), first pose at image "
          f"{first_pose if first_pose is not None else '-'}, {restarts} restarts")
    change = extrinsics_change(out_dir / "plvio_extrinsics.txt")
    if change is not None and settings_written["estimate_extrinsic"]:
        summary.update(extrinsic_rotation_change_deg=round(change[0], 4),
                       extrinsic_translation_change_mm=round(change[1], 3))
        print(f"camera-IMU extrinsics, estimated against calibrated: rotation {change[0]:.3f} deg, "
              f"translation {change[1]:.1f} mm")
    if any(messages.values()):
        print("initialization attempts that failed: "
              + ", ".join(f"{k}: {v}" for k, v in messages.items() if v))

    def crashed():
        if code != 0:
            raise RuntimeError(
                f"plvio_offline stopped with exit code {code} after {len(est_rows)} of "
                f"{num_frames} images (log: {out_dir / 'plvio.log'}); the results above "
                "cover the part before that")

    if num_poses < 3:
        save_summary()
        crashed()
        raise NotInitialized(
            "PL-VIO never initialized: no poses to evaluate (see 'initialization attempts' "
            f"above and {out_dir / 'plvio.log'})")

    # --- trajectories: world from IMU, as Basalt-VIO-Kosha writes them -------------------
    def column(names, sel):
        return np.array([[float(est_rows[i][n]) for n in names] for i in sel], dtype=np.float64)

    all_sel = np.concatenate(segments)
    t_all = np.array([int(est_rows[i]["timestamp_ns"]) for i in all_sel], dtype=np.int64)
    p_all = column(("px", "py", "pz"), all_sel)
    q_all = column(("qx", "qy", "qz", "qw"), all_sel)
    seg_all = np.concatenate([np.full(len(s), k) for k, s in enumerate(segments)])
    with open(out_dir / "estimate_all_segments.txt", "w") as f:
        f.write("# timestamp[ns] tx ty tz qx qy qz qw segment (world from IMU; every segment "
                "has its own world frame)\n")
        for t, p, q, s in zip(t_all, p_all, q_all, seg_all):
            f.write(f"{t} " + " ".join(f"{v:.9f}" for v in list(p) + list(q)) + f" {s}\n")

    # Every restart of the estimator starts a new world frame, so only one
    # segment can be aligned to the ground truth: the longest.
    longest = int(np.argmax([len(s) for s in segments]))
    sel = seg_all == longest
    est_t, est_p, est_q = t_all[sel], p_all[sel], q_all[sel]
    coverage = len(est_t) / max(num_frames, 1)
    summary.update(evaluated_segment=longest, evaluated_poses=int(len(est_t)),
                   coverage=round(coverage, 4))
    if len(segments) > 1:
        print(f"WARNING: the estimator restarted; {len(segments)} trajectory segments with "
              "unrelated world frames: " + ", ".join(str(len(s)) for s in segments) + " poses. "
              f"Only the longest ({len(est_t)} poses, {100 * coverage:.1f} % of the images) is "
              "written to estimate.txt and evaluated.")
    with open(out_dir / "estimate.txt", "w") as f:
        f.write("# timestamp[ns] tx ty tz qx qy qz qw (world from IMU)\n")
        for t, p, q in zip(est_t, est_p, est_q):
            f.write(f"{t} " + " ".join(f"{v:.9f}" for v in list(p) + list(q)) + "\n")
    with open(out_dir / "trajectory_tum.txt", "w") as f:
        for t, p, q in zip(est_t, est_p, est_q):
            f.write(f"{t * 1e-9:.9f} " + " ".join(f"{v:.9f}" for v in list(p) + list(q)) + "\n")
    path_len = float(np.linalg.norm(np.diff(est_p, axis=0), axis=1).sum())
    summary["path_length_m"] = round(path_len, 2)
    print(f"estimate.txt: {len(est_t)} poses, path length {path_len:.1f} m")

    # --- 3. evaluation against ground truth ------------------------------------------------
    if not args.gt:
        print("no --gt given: skipping metrics.csv and trajectory_plot.png")
        save_summary()
        crashed()
        print(f"results written to {out_dir.resolve()}")
        return
    gt = load_trajectory(args.gt, args.gt_format)
    est = Trajectory(est_t, est_p, est_q)
    T_i_c0 = calib.T_imu_cam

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
    summary["metrics"] = {k: {m: v[m] for m in ("rmse", "mean", "median")}
                          for k, v in result.metrics.items()}
    summary.update(alignment=args.align, gt_sensor=gt_sensor,
                   evaluated_gt_poses=int(result.num_matched))
    if args.align == "se3":
        # The scale a similarity alignment would choose: 1 = metric estimate.
        # A monocular VIO gets its scale from the IMU alone.
        sim = run_eval(gt_sensor, "sim3")
        print(f"scale check (sim3): scale {sim.scale:.4f}, ATE rmse "
              f"{sim.metrics['ATE']['rmse']:.4f} m")
        summary.update(sim3_scale=round(float(sim.scale), 5),
                       sim3_ate_rmse=round(float(sim.metrics["ATE"]["rmse"]), 5))

    from kosha_plvio.plotting import plot_trajectories

    lo, hi = max(est_t[0], gt.t_ns[0]), min(est_t[-1], gt.t_ns[-1])
    e_sel = (est_t >= lo) & (est_t <= hi)
    g_sel = (gt.t_ns >= lo) & (gt.t_ns <= hi)
    ate = result.metrics["ATE"]
    plot_trajectories(
        str(out_dir / "trajectory_plot.png"), result.est_aligned[e_sel], gt.pos[g_sel],
        title=(f"PL-VIO, point front end {args.frontend}, lines {args.lines}: estimate vs "
               f"ground truth ({args.align} aligned)  -  ATE rmse {ate['rmse']:.3f} m, "
               f"median {ate['median']:.3f} m"))
    save_summary()
    crashed()
    print(f"results written to {out_dir.resolve()}")


def main() -> None:
    args = parse_args()
    tags = list(args.tags)
    if tags == ["all"]:
        root = Path(args.data_root)
        tags = sorted(d.name for d in root.iterdir() if (d / "cam0").is_dir() or (d / "aria").is_dir())
    if not tags:
        tags = [None]
    if len(tags) > 1 and (args.dataset_path or args.calib or args.gt or args.output
                          or args.features_dir):
        raise SystemExit("explicit paths work with one sequence only")
    if args.run_name is None and tags != [None]:
        args.run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    failed = []
    for tag in tags:
        if tag is not None:
            print(f"=== {tag}")
        try:
            run_sequence(resolve_paths(args, tag))
        except (Exception, SystemExit) as exc:  # one sequence must not stop the others
            if len(tags) == 1:
                if isinstance(exc, NotInitialized):
                    print(f"FAILED: {exc}", file=sys.stderr)
                    sys.exit(EXIT_NOT_INITIALIZED)
                raise
            import traceback
            traceback.print_exc()
            print(f"{tag} FAILED: {exc}")
            failed.append(tag)
    if failed:
        raise SystemExit("FAILED: " + " ".join(failed))


if __name__ == "__main__":
    main()
