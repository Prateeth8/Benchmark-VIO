#!/usr/bin/env python3
"""Run OpenVIO with the Kosha learned front end (DISK + LightGlue + MAGSAC++)
on a stereo + IMU sequence (LaMAria ASL folder) and compare the trajectory
with the ground truth.

Usage (sequence names are folders under --data-root):
    python run_openvio.py R_01_easy                     one sequence
    python run_openvio.py R_01_easy --max-frames 1000   the first 1000 frames
    python run_openvio.py R_01_easy R_02_easy R_03_easy several sequences
    python run_openvio.py R_01_easy --frontend klt      OpenVIO's own tracker (baseline)

    reads   <data-root>/<tag>/{cam0,cam1,imu0,calibration.json,gt/pose_gt.txt}
    writes  <output-root>/<tag>/<run-name>/   (run-name: date_time unless
                                               --run-name is given)

Explicit paths instead of a tag:
    python run_openvio.py --dataset-path <dir with cam0,cam1,imu0> \
        --calib <calibration.json> --gt <pose file> --output <dir>

Three stages per sequence:
  1. the front end runs over the images (GPU) and writes one track file per
     image: tracks/<image name>.bin;
  2. `vio odometry --tracks_path tracks ...` (the OpenVIO estimator, C++, one
     CPU thread) reads the IMU, the images and the track files;
  3. the trajectory is compared with the ground truth, with the evaluation of
     Basalt-VIO-Kosha.

Outputs:
    openvio_config.yaml      the configuration `vio` ran with (calibration + method)
    dataset/                 the sequence as `vio` reads it (links, time stamps, IMU)
    tracks/                  track files; tracks.json: settings and statistics
    frame_stats.csv          front end per frame: track counts, time per stage
    openvio.log              output of `vio`
    frames.csv               estimator per image: counts, position, velocity, biases
    trajectory_tum.txt       time[s] tx ty tz qx qy qz qw (world_from_imu), from `vio`
    estimate.txt             the same poses, time stamps in ns
    metrics.csv              ATE, APE rotation, RTE, RRE (rmse/mean/median/...)
    trajectory_plot.png      x-z, y-z, x-y and 3D: estimate vs ground truth
    run_info.json            options and the numbers printed at the end
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OPENVIO = HERE.parent

# RunPod layout
DEFAULT_DATA_ROOT = "/workspace/prateeth/lamaria/data/training"
DEFAULT_OUTPUT_ROOT = "/workspace/prateeth/lamaria/benchmark-vio-out/openvio"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="OpenVIO with the DISK + LightGlue + MAGSAC++ front end of Basalt-VIO-Kosha")
    p.add_argument("tags", nargs="*", metavar="TAG",
                   help="sequence name(s) under --data-root, e.g. R_01_easy")
    p.add_argument("--data-root", default=os.environ.get("DATA_ROOT", DEFAULT_DATA_ROOT))
    p.add_argument("--output-root", default=os.environ.get("OUTPUT_ROOT", DEFAULT_OUTPUT_ROOT))
    p.add_argument("--dataset-path", default=None,
                   help="folder with cam0, cam1, imu0 (default: <data-root>/<tag>)")
    p.add_argument("--calib", default=None,
                   help="LaMAria pinhole calibration JSON, or a calibration JSON written by "
                        "Basalt-VIO-Kosha (default: <data-root>/<tag>/calibration.json)")
    p.add_argument("--run-name", default=None,
                   help="results go to <output-root>/<tag>/<run-name> (default: date_time)")
    p.add_argument("--output", default=None, help="exact output folder (one sequence)")
    p.add_argument("--max-frames", type=int, default=0, help="0 = all frames")

    g = p.add_argument_group("ground truth / evaluation (as in Basalt-VIO-Kosha)")
    g.add_argument("--gt", default=None,
                   help="ground-truth trajectory (default: <data-root>/<tag>/gt/pose_gt.txt)")
    g.add_argument("--gt-format", choices=["auto", "tum", "euroc"], default="auto")
    g.add_argument("--gt-sensor", choices=["auto", "cam0", "imu"], default="auto",
                   help="sensor the GT poses refer to; auto picks the one whose "
                        "orientation agrees with the estimate")
    g.add_argument("--align", choices=["se3", "sim3"], default="se3")
    g.add_argument("--gt-max-gap-ms", type=float, default=200.0,
                   help="GT poses inside a gap of the estimate longer than this are skipped")
    g.add_argument("--relative-interval-s", type=float, default=1.0,
                   help="time interval for the relative errors (RTE, RRE)")

    g = p.add_argument_group("front end")
    g.add_argument("--frontend", choices=["disk", "klt"], default="disk",
                   help="disk: DISK + LightGlue + MAGSAC++ tracks; klt: OpenVIO's own "
                        "optical-flow tracker (the baseline, no GPU)")
    g.add_argument("--device", default=None, help="cuda / cuda:0 / cpu (default: cuda when available)")
    g.add_argument("--require-cuda", action="store_true",
                   help="stop instead of running the front end on the CPU")
    g.add_argument("--stereo", choices=["both", "sgbm", "lightglue", "none"], default="both",
                   help="camera-1 pixels of the tracks. disk: both = LightGlue matches, and dense "
                        "stereo (rectification + SGBM) for the tracks LightGlue misses; sgbm / "
                        "lightglue: one of the two. klt: anything but none = OpenVIO's own stereo "
                        "match. none: monocular")
    g.add_argument("--max-detections", type=int, default=1024, help="DISK keypoints per image")
    g.add_argument("--grid-size", type=int, default=40,
                   help="new tracks: at most one per empty cell of this size [px]")
    g.add_argument("--magsac-px", type=float, default=1.5, help="MAGSAC++ inlier threshold [px]")
    g.add_argument("--no-klt", action="store_true",
                   help="do not continue the tracks LightGlue does not match with optical flow "
                        "(the front end of Basalt-VIO-Kosha versions 1-2)")
    g.add_argument("--klt-max-age", type=int, default=10,
                   help="frames in a row a track may live on optical flow alone")
    g.add_argument("--no-preprocess", action="store_true",
                   help="feed the raw images to DISK (no CLAHE, bilateral filter, unsharp mask)")
    g.add_argument("--no-clahe", action="store_true")
    g.add_argument("--no-bilateral", action="store_true")
    g.add_argument("--no-unsharp", action="store_true")
    g.add_argument("--io-workers", type=int, default=16,
                   help="threads that read images ahead of the front end; 1 = off")
    g.add_argument("--tracks-from", default=None,
                   help="run folder of an earlier run of the same sequence: reuse its track "
                        "files instead of running the front end again")

    g = p.add_argument_group("OpenVIO")
    g.add_argument("--vio", default=os.environ.get("OPENVIO_BIN", str(OPENVIO / "build" / "bin" / "vio")),
                   help="the vio executable")
    g.add_argument("--config", default=str(HERE / "configs" / "lamaria.yaml"),
                   help="method settings (feature_tracker, landmark_tracker, initializer, estimator)")
    g.add_argument("--imu-noise", choices=["openvio", "kosha", "datasheet"], default="openvio",
                   help="openvio: the noise model OpenVIO ships for a hand-held consumer IMU "
                        "(config/tum_vi.yaml); kosha: the model of Basalt-VIO-Kosha; datasheet: "
                        "the densities of the calibration file")
    g.add_argument("--imu-noise-scale", type=float, default=1.0)
    g.add_argument("--imu-intrinsics", default=None,
                   help="imu_intrinsics.json written by check_calibration.py of Basalt-VIO-Kosha: "
                        "corrects the raw IMU samples (gyroscope matrix, both biases)")
    g.add_argument("--pixel-sigma", type=float, default=None,
                   help="pixel noise of the estimator and the initializer [px] (default: 1.5 with "
                        "--frontend disk, whose keypoints are less precise than sub-pixel optical "
                        "flow; the value of --config, 1.0, with klt)")
    g.add_argument("--border-margin", type=int, default=10,
                   help="tracks closer than this to the image edge are not used [px]")
    g.add_argument("--vio-set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                   help="override an option of the OpenVIO configuration, e.g. "
                        "--vio-set estimator.max_landmarks=100 (may be repeated)")
    args = p.parse_args()

    args.run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    args.command = " ".join(shlex.quote(a) for a in sys.argv)
    explicit = args.dataset_path or args.calib or args.output or args.gt or args.tracks_from
    if len(args.tags) > 1 and explicit:
        p.error("--dataset-path/--calib/--gt/--output/--tracks-from apply to a single sequence")
    if not args.tags and not (args.dataset_path and args.calib):
        p.error("give a sequence name (e.g. R_01_easy), or both --dataset-path and --calib")
    if args.tracks_from and args.frontend != "disk":
        p.error("--tracks-from needs --frontend disk")
    for item in args.vio_set:
        if not re.fullmatch(r"[a-z0-9_]+(\.[a-z0-9_]+)+=.+", item):
            p.error(f"--vio-set {item!r}: expected SECTION.KEY=VALUE")
    return args


def resolve_paths(args: argparse.Namespace, tag) -> argparse.Namespace:
    """Fill dataset / calibration / GT / output paths for one sequence."""
    args = copy.copy(args)
    args.tag = tag
    if tag:
        seq = Path(args.data_root) / tag
        args.dataset_path = args.dataset_path or str(seq)
        args.calib = args.calib or str(seq / "calibration.json")
        if args.gt is None and (seq / "gt" / "pose_gt.txt").is_file():
            args.gt = str(seq / "gt" / "pose_gt.txt")
        args.output = args.output or str(Path(args.output_root) / tag / args.run_name)
    args.output = args.output or "results"
    for name in ("dataset_path", "calib", "gt", "imu_intrinsics", "config", "tracks_from"):
        value = getattr(args, name)
        if value and not Path(value).exists():
            raise FileNotFoundError(f"--{name.replace('_', '-')}: {value} does not exist")
    return args


def usable_cpu_count() -> int:
    """CPUs this process may really use (a pod sees the machine's cores but is
    limited to its vCPU quota; from Basalt-VIO-Kosha)."""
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


def _seconds(t_ns: int) -> str:
    t_ns = int(t_ns)
    return f"{t_ns // 1_000_000_000}.{t_ns % 1_000_000_000:09d}"


def _link(link: Path, target: Path) -> None:
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(target)


def prepare_dataset(dataset, num_frames: int, out: Path, with_camera1: bool):
    """Write the sequence in the folder format `vio` reads (doc/datasets.md):
    images/, images1/, cam_timestamps.txt, imu_data.csv. Returns the image
    names (without extension) of the first `num_frames` frames, which are the
    names of their track files.

    `vio` processes the PNG files of images/ in the order of their names and
    pairs them with the lines of cam_timestamps.txt, and a camera-1 image with
    the camera-0 image of the same name. When the ASL folder is already like
    that, images/ and images1/ are links to cam0/data and cam1/data. Otherwise
    (names not in time order, other files in the folder, another image format)
    every image gets its own link, or is converted to PNG.
    """
    out.mkdir(parents=True, exist_ok=True)
    paths = dataset._paths
    cam0 = [p[0] for p in paths]
    names = [p.name for p in cam0]
    folder = cam0[0].parent
    regular = (
        all(p.suffix == ".png" and p.parent == folder for p in cam0)
        and names == sorted(names)
        and sorted(q.name for q in folder.glob("*.png")) == names
    )
    if regular and with_camera1:
        folder1 = paths[0][1].parent
        regular = all(p[1].name == p[0].name and p[1].parent == folder1 for p in paths)

    for name in ("images", "images1"):
        target = out / name
        if target.is_symlink():
            target.unlink()
        elif target.is_dir():
            shutil.rmtree(target)

    if regular:
        _link(out / "images", folder.resolve())
        if with_camera1:
            _link(out / "images1", paths[0][1].parent.resolve())
        listed = len(paths)
        stems = [Path(n).stem for n in names[:num_frames]]
        how = "links to the image folders"
    else:
        import cv2

        cams = [(0, "images")] + ([(1, "images1")] if with_camera1 else [])
        stems = [f"{int(t):019d}" for t in dataset.image_t_ns[:num_frames]]
        converted = 0
        for cam, name in cams:
            (out / name).mkdir()
            for stem, p in zip(stems, paths):
                source = p[cam]
                if source.suffix == ".png":
                    (out / name / f"{stem}.png").symlink_to(source.resolve())
                else:
                    image = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
                    if image is None or not cv2.imwrite(str(out / name / f"{stem}.png"), image):
                        raise OSError(f"could not convert {source} to PNG")
                    converted += 1
        listed = num_frames
        how = "one link per image" + (f", {converted} converted to PNG" if converted else "")

    (out / "cam_timestamps.txt").write_text(
        "".join(_seconds(t) + "\n" for t in dataset.image_t_ns[:listed]))

    # timestamp [s], accel [m/s^2], gyro [rad/s]
    with open(out / "imu_data.csv", "w") as f:
        f.write("timestamp,ax,ay,az,gx,gy,gz\n")
        for t, a, g in zip(dataset.imu_t_ns, dataset.accel, dataset.gyro):
            f.write(f"{_seconds(t)},{a[0]!r},{a[1]!r},{a[2]!r},{g[0]!r},{g[1]!r},{g[2]!r}\n")
    print(f"dataset for vio: {out} ({how}; {listed} images, {len(dataset.imu_t_ns)} IMU samples)")
    return stems


def _to_gray_tensor(img, device):
    """uint8 / uint16 / float image (H,W) or (H,W,3) -> (1,1,H,W) in [0,1]
    (from Basalt-VIO-Kosha, kosha_vio/pipeline.py)."""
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


def _num(value: float, digits: int = 3) -> str:
    """CSV cell: empty for NaN."""
    return f"{value:.{digits}f}" if np.isfinite(value) else ""


def run_frontend(args, dataset, rig, num_frames: int, stems, out_dir: Path) -> dict:
    """DISK + LightGlue + MAGSAC++ over the first `num_frames` frames; writes
    tracks/<name>.bin, frame_stats.csv and tracks.json. Returns the summary."""
    import cv2
    import kornia
    import torch
    from tqdm import tqdm

    from kosha_openvio.frontend import FrontendConfig, LearnedFrontend
    from kosha_openvio.preprocess import ImagePreprocessor, PreprocessConfig
    from kosha_openvio.stereo import StereoConfig
    from kosha_openvio.tracks_io import write_tracks

    if args.require_cuda and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available (torch.cuda.is_available() is False); "
                         "without --require-cuda the front end runs on the CPU")
    torch.manual_seed(0)
    cpus = usable_cpu_count()
    torch.set_num_threads(cpus)
    cv2.setNumThreads(cpus)

    cfg = FrontendConfig(
        max_detections=args.max_detections, grid_size=args.grid_size,
        magsac_px_threshold=args.magsac_px,
        klt_fallback=not args.no_klt, klt_max_age=args.klt_max_age,
    )
    pre_cfg = PreprocessConfig(
        enable=not args.no_preprocess, clahe=not args.no_clahe,
        bilateral=not args.no_bilateral, unsharp=not args.no_unsharp,
    )
    stereo = args.stereo != "none" and rig.num_cams > 1
    frontend = LearnedFrontend(
        rig if stereo else rig.monocular(), cfg, args.device,
        StereoConfig(mode=args.stereo) if stereo else None,
    )
    preprocessor = ImagePreprocessor(pre_cfg)
    device = frontend.device
    steps = [name for name, on in (("CLAHE", pre_cfg.clahe), ("bilateral", pre_cfg.bilateral),
                                   ("unsharp mask", pre_cfg.unsharp)) if on and pre_cfg.enable]
    print(f"front end: DISK + LightGlue + MAGSAC++ on {device} "
          f"(usable CPUs: {cpus}), frames: {num_frames}")
    print("preprocessing: " + (" -> ".join(steps) if steps else "off"))
    print(f"stereo: {frontend.stereo_note if stereo else 'off (monocular)'}")
    print("tracks without a match followed by optical flow: "
          + (f"on (up to {cfg.klt_max_age} frames)" if cfg.klt_fallback else "off"))
    if device.type != "cuda":
        print("WARNING: the front end runs on the CPU; this is slow")

    tracks_dir = out_dir / "tracks"
    if tracks_dir.exists():
        shutil.rmtree(tracks_dir)
    tracks_dir.mkdir(parents=True)

    imu_t = dataset.imu_t_ns
    stage_names = ["image_load", "preprocess"] + list(frontend.timings)
    totals = {"image_load": 0.0, "preprocess": 0.0}
    prev_stage = {k: 0.0 for k in stage_names}
    sums = np.zeros(8)  # detected, matched, tracked, klt, new, tracks, stereo LightGlue, stereo dense
    ages, agree, depth = [], [], []
    num_sudden, records = 0, 0
    prev_t = None
    started = time.perf_counter()
    loader = dataset.iter_images(range(num_frames), workers=args.io_workers)
    with open(out_dir / "frame_stats.csv", "w", buffering=1) as stats:
        stats.write("frame,t_ns,detected,tracked,matched,klt,track_age,new,tracks,stereo,stereo_lightglue,"
                    "stereo_dense,stereo_agree_px,stereo_depth_m,noise_sigma,sudden_motion,peak_gyro_rate,"
                    + ",".join(f"{k}_ms" for k in stage_names) + ",total_ms\n")
        # in a log file (no terminal) one progress line every few seconds is enough
        progress = tqdm(range(num_frames), unit="frame",
                        mininterval=0.5 if sys.stderr.isatty() else 10.0)
        for i in progress:
            t_ns = int(dataset.image_t_ns[i])
            t_frame = time.perf_counter()
            _, images = next(loader)  # read ahead by background threads
            totals["image_load"] += time.perf_counter() - t_frame

            # gyroscope samples since the previous frame (sudden-motion flag)
            gyro = None
            if prev_t is not None:
                lo, hi = np.searchsorted(imu_t, [prev_t, t_ns], side="right")
                gyro = dataset.gyro[lo:hi]
            prev_t = t_ns

            t0 = time.perf_counter()
            tensors = [_to_gray_tensor(img, device) for img in (images if stereo else images[:1])]
            pre = preprocessor(tensors, gyro)
            totals["preprocess"] += time.perf_counter() - t0
            obs = frontend.process(pre.images, sudden_motion=pre.sudden_motion)
            records += write_tracks(tracks_dir, stems[i], obs.ids, obs.points)

            num_sudden += int(pre.sudden_motion)
            sums += [obs.num_detected, obs.num_matched, obs.num_tracked, obs.num_klt, obs.num_new,
                     len(obs.ids[0]), obs.num_stereo_lightglue, obs.num_stereo_dense]
            if np.isfinite(obs.track_age):
                ages.append(obs.track_age)
            if np.isfinite(obs.stereo_agree_px):
                agree.append(obs.stereo_agree_px)
            if np.isfinite(obs.stereo_depth_m):
                depth.append(obs.stereo_depth_m)
            total = {**totals, **frontend.timings}
            ms = {k: 1000.0 * (total[k] - prev_stage[k]) for k in stage_names}
            prev_stage = total
            stats.write(
                f"{i},{t_ns},{obs.num_detected},{obs.num_tracked},{obs.num_matched},{obs.num_klt},"
                f"{_num(obs.track_age, 1)},{obs.num_new},{len(obs.ids[0])},{obs.num_stereo},"
                f"{obs.num_stereo_lightglue},{obs.num_stereo_dense},{_num(obs.stereo_agree_px)},"
                f"{_num(obs.stereo_depth_m)},{pre.noise_sigma[0]:.5f},{int(pre.sudden_motion)},"
                f"{pre.peak_gyro_rate:.3f},"
                + ",".join(f"{ms[k]:.1f}" for k in stage_names)
                + f",{1000.0 * (time.perf_counter() - t_frame):.1f}\n")
            progress.set_postfix(tracked=obs.num_tracked, klt=obs.num_klt, new=obs.num_new,
                                 stereo=obs.num_stereo, sudden=num_sudden, refresh=False)
    loader.close()
    elapsed = time.perf_counter() - started

    n = max(num_frames, 1)
    total = {**totals, **frontend.timings}
    summary = {
        "frontend": "DISK + LightGlue + MAGSAC++" + (" + optical-flow continuation" if cfg.klt_fallback else ""),
        "frames": num_frames,
        "names": [stems[0], stems[num_frames - 1]],
        "records": records,
        "device": str(device),
        "stereo": frontend.stereo_note if stereo else "off",
        "config": asdict(cfg),
        "preprocess": asdict(pre_cfg),
        "versions": {"torch": torch.__version__, "kornia": kornia.__version__,
                     "opencv": cv2.__version__, "numpy": np.__version__},
        "mean_per_frame": {
            "detected": sums[0] / n, "lightglue_matches": sums[1] / n, "tracked": sums[2] / n,
            "optical_flow": sums[3] / n, "new": sums[4] / n, "tracks": sums[5] / n,
            "stereo_lightglue": sums[6] / n, "stereo_dense": sums[7] / n,
        },
        "median_track_age_frames": float(np.median(ages)) if ages else None,
        "stereo_agree_px_median": float(np.median(agree)) if agree else None,
        "stereo_agree_frames": len(agree),
        "stereo_depth_m_median": float(np.median(depth)) if depth else None,
        "sudden_motion_frames": num_sudden,
        "wall_s": elapsed,
        "frames_per_s": num_frames / max(elapsed, 1e-9),
        "mean_stage_ms": {k: 1000.0 * v / n for k, v in total.items()},
    }
    with open(out_dir / "tracks.json", "w") as f:
        json.dump(summary, f, indent=2)

    m = summary["mean_per_frame"]
    print(f"front end: {num_frames} frames in {elapsed:.1f}s ({summary['frames_per_s']:.1f} fps), "
          f"sudden-motion frames: {num_sudden}")
    print("time per frame [ms]: " + ", ".join(f"{k} {v:.1f}" for k, v in summary["mean_stage_ms"].items()))
    print(f"tracks per frame: {m['tracks']:.1f} ({m['tracked']:.1f} continued: "
          f"{m['lightglue_matches']:.1f} LightGlue matches before MAGSAC++, "
          f"{m['optical_flow']:.1f} by optical flow; {m['new']:.1f} new); "
          f"median track age {summary['median_track_age_frames']} frames")
    if stereo:
        line = (f"stereo matches per frame: LightGlue {m['stereo_lightglue']:.1f}, "
                f"added by dense stereo {m['stereo_dense']:.1f}")
        if depth:
            line += f"; median depth of the dense matches {np.median(depth):.2f} m"
        print(line)
        if agree:
            print(f"dense stereo vs LightGlue on the same tracks: median difference "
                  f"{np.median(agree):.2f} px ({len(agree)} frames)")

    # give the GPU memory back before the estimator runs
    del frontend, preprocessor
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def reuse_tracks(source: Path, stems, num_frames: int, out_dir: Path) -> dict:
    """Use the track files of an earlier run (same sequence, same image names)."""
    with open(source / "tracks.json") as f:
        summary = json.load(f)
    missing = [s for s in stems[:num_frames] if not (source / "tracks" / f"{s}.bin").is_file()]
    if missing:
        raise FileNotFoundError(
            f"{source}/tracks has no track file for {len(missing)} of the {num_frames} frames "
            f"(first: {missing[0]}.bin); it was made for {summary.get('frames')} frames")
    link = out_dir / "tracks"
    if link.is_symlink():
        link.unlink()
    elif link.is_dir():
        shutil.rmtree(link)
    link.symlink_to((source / "tracks").resolve())
    summary["reused_from"] = str(source)
    with open(out_dir / "tracks.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"front end: reusing the track files of {source}")
    return summary


def run_vio(args, dataset_dir: Path, config_path: Path, out_dir: Path, num_frames: int,
            tracks: bool, overrides) -> dict:
    """Run `vio odometry`; its output goes to the terminal and to openvio.log."""
    trajectory = out_dir / "trajectory_tum.txt"
    for stale in (trajectory, out_dir / "frames.csv"):
        if stale.exists():
            stale.unlink()
    cmd = [args.vio, "odometry", "--dataset_path", str(dataset_dir), "--config_path", str(config_path),
           "--output_path", str(trajectory), "--frames_path", str(out_dir / "frames.csv"),
           "--max_images", str(num_frames)]
    if tracks:
        cmd += ["--tracks_path", str(out_dir / "tracks")]
    cmd += [f"--{item}" for item in overrides]
    print("running: " + " ".join(shlex.quote(c) for c in cmd), flush=True)

    info = {"command": cmd, "initialized_image": None, "stopped": None, "external_tracks": None}
    started = time.perf_counter()
    with open(out_dir / "openvio.log", "w") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                errors="replace", bufsize=1)
        for line in proc.stdout:
            log.write(line)
            sys.stdout.write(line)
            m = re.search(r"Initialized \((.*?)\) at image (\d+)", line)
            if m and info["initialized_image"] is None:
                info["initialized_image"] = int(m.group(2))
                info["initialization"] = m.group(1)
            m = re.search(r"Odometry stopped at image (\d+): (.*)", line)
            if m:
                info["stopped"] = {"image": int(m.group(1)), "reason": m.group(2).strip()}
            m = re.search(r"External tracks: (.*)", line)
            if m:
                info["external_tracks"] = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", m.group(1))}
            m = re.search(r"Calibration: time_offset=(\S+)", line)
            if m:
                info["time_offset_s"] = float(m.group(1))
        info["returncode"] = proc.wait()
    info["wall_s"] = time.perf_counter() - started
    sys.stdout.flush()
    return info


def evaluate_run(args, rig, out_dir: Path, num_frames: int, dataset) -> dict:
    """Compare trajectory_tum.txt with the ground truth (as run_vio.py of
    Basalt-VIO-Kosha): metrics.csv, trajectory_plot.png, estimate.txt."""
    from kosha_openvio.evaluation import Trajectory, evaluate, load_trajectory, write_metrics_csv
    from kosha_openvio.plotting import plot_trajectories

    est = load_trajectory(str(out_dir / "trajectory_tum.txt"), "tum")
    with open(out_dir / "estimate.txt", "w") as f:
        f.write("# timestamp[ns] tx ty tz qx qy qz qw (world_from_imu)\n")
        for t, p, q in zip(est.t_ns, est.pos, est.quat):
            f.write(f"{int(t)} " + " ".join(f"{v:.9f}" for v in (*p, *q)) + "\n")

    span_ns = int(dataset.image_t_ns[num_frames - 1] - dataset.image_t_ns[0])
    covered = float((est.t_ns[-1] - est.t_ns[0]) / span_ns) if span_ns > 0 else float("nan")
    steps = np.linalg.norm(np.diff(est.pos, axis=0), axis=1)
    out = {"poses": len(est), "frames": num_frames, "covered_fraction": covered,
           "path_length_m": float(steps.sum())}
    print(f"trajectory: {len(est)} poses for {num_frames} frames, "
          f"{100.0 * covered:.1f} % of the sequence time, path length {out['path_length_m']:.1f} m")

    if not args.gt:
        print("no --gt given: skipping metrics.csv and trajectory_plot.png")
        return out
    gt = load_trajectory(args.gt, args.gt_format)
    T_i_c0 = rig.T_i_c(0)

    def run_eval(sensor: str):
        return evaluate(
            Trajectory(est.t_ns, est.pos, est.quat), gt,
            T_body_sensor=T_i_c0 if sensor == "cam0" else None,
            align=args.align, max_gap_ns=int(args.gt_max_gap_ms * 1e6),
            delta_s=args.relative_interval_s,
        )

    gt_sensor = args.gt_sensor
    try:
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
    except ValueError as exc:  # too few poses, or no overlap in time with the GT
        print(f"no comparison with the ground truth: {exc}")
        out["evaluation_error"] = str(exc)
        return out
    result.info["gt_sensor"] = gt_sensor
    write_metrics_csv(result, str(out_dir / "metrics.csv"))
    for name, s in result.metrics.items():
        print(f"{name:13s} [{result.units[name]:3s}] rmse {s['rmse']:.4f}  "
              f"mean {s['mean']:.4f}  median {s['median']:.4f}")
    in_span = int(((gt.t_ns >= dataset.image_t_ns[0]) & (gt.t_ns <= dataset.image_t_ns[num_frames - 1])).sum())
    print(f"alignment: {args.align}, scale {result.scale:.4f}, {result.num_matched} GT poses evaluated "
          f"of {in_span} in the processed part of the sequence")

    # plot only the time span covered by both trajectories
    lo, hi = max(est.t_ns[0], gt.t_ns[0]), min(est.t_ns[-1], gt.t_ns[-1])
    e_sel = (est.t_ns >= lo) & (est.t_ns <= hi)
    g_sel = (gt.t_ns >= lo) & (gt.t_ns <= hi)
    ate = result.metrics["ATE"]
    plot_trajectories(
        str(out_dir / "trajectory_plot.png"), result.est_aligned[e_sel], gt.pos[g_sel],
        title=(f"Estimate vs ground truth ({args.align} aligned)  -  "
               f"ATE rmse {ate['rmse']:.3f} m, median {ate['median']:.3f} m"),
    )
    out.update({
        "metrics": result.metrics, "gt_sensor": gt_sensor, "alignment": args.align,
        "alignment_scale": result.scale, "evaluated_gt_poses": result.num_matched,
        "gt_poses_in_span": in_span,
    })
    return out


def run_sequence(args: argparse.Namespace) -> bool:
    """One sequence. Returns False when OpenVIO did not finish the sequence
    (the trajectory it wrote is still evaluated)."""
    from kosha_openvio.calibration import imu_noise, load_rig, write_openvio_config
    from kosha_openvio.dataset import EurocDataset

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"output folder: {out_dir}")
    info = {"options": {k: v for k, v in sorted(vars(args).items())}}

    def save_info():
        with open(out_dir / "run_info.json", "w") as f:
            json.dump(info, f, indent=2, default=str)

    save_info()
    if not Path(args.vio).is_file():
        raise SystemExit(f"{args.vio} does not exist. Build OpenVIO once with:\n"
                         f"  bash {HERE / 'scripts' / 'setup_pod.sh'}")

    # --- calibration -> OpenVIO configuration -----------------------------------
    rig = load_rig(args.calib)
    stereo = args.stereo != "none" and rig.num_cams > 1
    if args.stereo != "none" and rig.num_cams < 2:
        print(f"note: {args.calib} has one camera; running monocular")
    noise = imu_noise(rig, args.imu_noise, args.imu_noise_scale)
    config_path = out_dir / "openvio_config.yaml"
    write_openvio_config(
        str(config_path), rig if stereo else rig.monocular(), noise, args.config,
        border_margin=args.border_margin,
        comment=f"Written by kosha/run_openvio.py for {args.tag or args.dataset_path}.",
    )
    for cam in range(rig.num_cams if stereo else 1):
        fx, fy, cx, cy = rig.K[cam]
        print(f"camera {cam}: pinhole {rig.size[cam][0]} x {rig.size[cam][1]}, "
              f"fx {fx:.2f} fy {fy:.2f} cx {cx:.2f} cy {cy:.2f}")
    if stereo:
        print(f"stereo rig: baseline {100 * rig.baseline():.1f} cm, "
              f"{rig.axes_angle_deg():.0f} deg between the optical axes")
    print(f"IMU noise model ({args.imu_noise}, x{args.imu_noise_scale:g}): gyroscope "
          f"{noise['gyro_noise']:.2e}, accelerometer {noise['accel_noise']:.2e}, bias random walks "
          f"{noise['gyro_walk']:.2e} / {noise['accel_walk']:.2e}")
    print(f"OpenVIO configuration: {config_path}")

    # --- data ---------------------------------------------------------------------
    dataset = EurocDataset(args.dataset_path)
    if stereo and not dataset.stereo:
        raise FileNotFoundError(f"{dataset.root} has no cam1 folder; use --stereo none")
    num_frames = len(dataset) if args.max_frames <= 0 else min(len(dataset), args.max_frames)
    if args.imu_intrinsics:
        M, bg, ba = load_imu_intrinsics(args.imu_intrinsics)
        dataset.gyro = np.ascontiguousarray(dataset.gyro @ M.T - bg)
        dataset.accel = np.ascontiguousarray(dataset.accel - ba)
        print(f"IMU intrinsics from {args.imu_intrinsics}: gyroscope bias "
              f"{np.round(np.degrees(bg), 3)} deg/s, scale {np.round(np.diag(M), 4)}, "
              f"accelerometer bias {np.round(ba, 3)} m/s^2")
    else:
        print("IMU samples are used raw (no --imu-intrinsics): OpenVIO estimates the biases")
    duration = (dataset.image_t_ns[num_frames - 1] - dataset.image_t_ns[0]) / 1e9
    print(f"data: {dataset.root}, {num_frames} of {len(dataset)} frames ({duration:.1f} s)")
    stems = prepare_dataset(dataset, num_frames, out_dir / "dataset",
                            with_camera1=stereo and args.frontend == "klt")

    # --- front end ----------------------------------------------------------------
    overrides = []
    if args.frontend == "disk":
        if args.tracks_from:
            info["frontend"] = reuse_tracks(Path(args.tracks_from), stems, num_frames, out_dir)
        else:
            info["frontend"] = run_frontend(args, dataset, rig, num_frames, stems, out_dir)
        save_info()
        pixel_sigma = 1.5 if args.pixel_sigma is None else args.pixel_sigma
        overrides += ["feature_tracker.min_features_per_cell=0"]
    else:
        info["frontend"] = {"frontend": "OpenVIO feature tracker (optical flow)"}
        pixel_sigma = args.pixel_sigma
        print("front end: OpenVIO's own feature tracker (optical flow)"
              + (", stereo match by optical flow" if stereo else ", monocular"))
    if pixel_sigma is not None:
        overrides += [f"estimator.pixel_sigma={pixel_sigma}", f"initializer.pixel_sigma={pixel_sigma}"]
    overrides += args.vio_set  # the user's overrides come last and win

    # --- estimator ----------------------------------------------------------------
    vio = run_vio(args, out_dir / "dataset", config_path, out_dir, num_frames,
                  tracks=args.frontend == "disk", overrides=overrides)
    info["openvio"] = vio
    save_info()
    init = vio["initialized_image"]
    print(f"vio: exit code {vio['returncode']} after {vio['wall_s']:.1f}s"
          + (f" ({num_frames / vio['wall_s']:.1f} frames per second)" if vio["wall_s"] > 0 else "")
          + (f", initialized at image {init}" if init is not None else ", NOT initialized"))
    if vio["stopped"]:
        print(f"vio stopped at image {vio['stopped']['image']}: {vio['stopped']['reason']}")
    ext = vio["external_tracks"]
    if ext:
        used = ext.get("used", 0) / max(ext.get("images", 1), 1)
        print(f"tracks used by OpenVIO per image: {used:.1f} of {ext.get('camera0', 0) / max(ext.get('images', 1), 1):.1f} "
              f"given; camera-1 pixels accepted: {ext.get('camera1_used', 0)} of {ext.get('camera1', 0)}")

    trajectory = out_dir / "trajectory_tum.txt"
    if not trajectory.is_file() or trajectory.stat().st_size == 0:
        raise RuntimeError(f"OpenVIO wrote no poses (see {out_dir / 'openvio.log'})")

    # --- evaluation -----------------------------------------------------------------
    info["result"] = evaluate_run(args, rig, out_dir, num_frames, dataset)
    save_info()
    print(f"results written to {out_dir.resolve()}")
    return vio["returncode"] == 0


def main() -> None:
    args = parse_args()
    failed = []
    for tag in args.tags or [None]:
        if tag:
            print(f"\n=== {tag}")
        try:
            if not run_sequence(resolve_paths(args, tag)):
                failed.append(tag or "sequence")
        except Exception:
            if len(args.tags) <= 1:
                raise
            traceback.print_exc()
            failed.append(tag)
    if failed:
        raise SystemExit(f"FAILED (OpenVIO did not finish): {' '.join(failed)}")


if __name__ == "__main__":
    main()
