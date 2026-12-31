#!/usr/bin/env python3
"""Run OpenVIO with one of six front ends on a sequence of the benchmark and
compare the trajectory with the ground truth.

    python run_openvio.py --dataset lamaria R_01_easy --frontend disk_magsac
    python run_openvio.py --dataset tumvi corridor1 corridor2 --frontend eloftr_oanet
    python run_openvio.py --dataset euroc --frontend klt            all sequences of the dataset
    python run_openvio.py --dataset lamaria R_01_easy --max-frames 1000

Front ends (--frontend):
    klt           a) OpenVIO's own optical-flow tracker (the original baseline, no GPU)
    disk          b) DISK + LightGlue (kornia), no outlier rejection
    eloftr        c) Efficient LoFTR (Hugging Face port, as in Basalt-VIO-Kosha), no outlier rejection
    disk_magsac   d) DISK + LightGlue + MAGSAC++
    eloftr_oanet  e) Efficient LoFTR + OANet
    disk_raft     f) DISK keypoints tracked by RAFT optical flow (authors' repository)

Datasets (--dataset, see kosha_openvio/datasets.py and prepare_data.py):
    lamaria (R_01_easy, R_03_easy), tumvi (corridor1-6), euroc (MH_01-05),
    euroc_calib (the EuRoC calibration sequences with IMU), ego4d (prepared clips).
    TUM-VI and EuRoC sequences are read from the bag / zip when a run needs them
    (images are cached on the local disk, $DATA_CACHE); nothing has to be prepared.

Explicit paths instead of a dataset:
    python run_openvio.py --dataset-path <dir with cam0,cam1,imu0> \
        --calib <LaMAria calibration.json> | --openvio-config <OpenVIO yaml> [--gt <pose file>] --output <dir>

Three stages per sequence:
  1. the front end runs over the images (GPU) and writes one track file per
     image: tracks/<image name>.bin (not for klt);
  2. `vio odometry --tracks_path tracks ...` (the OpenVIO estimator, C++, one
     CPU thread) reads the IMU, the images and the track files;
  3. the trajectory is compared with the ground truth, with the evaluation of
     Basalt-VIO-Kosha.

Results: <output-root>/<run-name>/<dataset>/<sequence>/<frontend>/
    metrics.csv              ATE, APE rotation, RTE, RRE (rmse/mean/median/std/min/max)
    imu_report.csv           gyroscope / accelerometer bias over the run, and the online
    imu_bias_plot.png        corrections: camera-IMU time offset, extrinsic rotation and translation
    trajectory_plot.png      x-z, y-z, x-y and 3D: estimate vs ground truth
    reconstruction.ply       points of the tracks OpenVIO used and of its landmarks, colored
                             with the image intensity (world frame of the estimate)
    latency.csv              ms per frame of every module, its share, CPU cores and GPU in use
    openvio_config.yaml      the configuration `vio` ran with
    dataset/                 the sequence as `vio` reads it (links, time stamps, IMU)
    tracks/, tracks.json     track files; settings and statistics of the front end
    frame_stats.csv          front end per frame: track counts, time per stage
    openvio.log, frames.csv  output of `vio`; estimator per image (counts, position, velocity, biases)
    trajectory_tum.txt       time[s] tx ty tz qx qy qz qw (world_from_imu), from `vio`
    estimate.txt             the same poses, time stamps in ns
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

# RunPod layout (the sources of the datasets are in kosha_openvio/datasets.py)
DEFAULT_OUTPUT_ROOT = "/workspace/prateeth/benchmark-vio-out/openvio"

FRONTENDS = {
    "klt": "a) OpenVIO feature tracker (optical flow), the original baseline",
    "disk": "b) DISK + LightGlue",
    "eloftr": "c) Efficient LoFTR",
    "disk_magsac": "d) DISK + LightGlue + MAGSAC++",
    "eloftr_oanet": "e) Efficient LoFTR + OANet",
    "disk_raft": "f) DISK + RAFT",
}


def parse_args() -> argparse.Namespace:
    from kosha_openvio import datasets

    p = argparse.ArgumentParser(
        description="OpenVIO with six front ends on LaMAria, TUM-VI, EuRoC and Ego4D",
        epilog="front ends: " + "; ".join(f"{k}: {v}" for k, v in FRONTENDS.items()))
    p.add_argument("tags", nargs="*", metavar="SEQUENCE",
                   help="sequence name(s) of --dataset, e.g. R_01_easy (default: all of the dataset)")
    p.add_argument("--dataset", choices=datasets.DATASETS, default="lamaria")
    p.add_argument("--output-root", default=os.environ.get("OUTPUT_ROOT", DEFAULT_OUTPUT_ROOT))
    p.add_argument("--run-name", default=None,
                   help="results go to <output-root>/<run-name>/<dataset>/<sequence>/<frontend> "
                        "(default: date_time)")
    p.add_argument("--dataset-path", default=None,
                   help="explicit sequence: folder with cam0, cam1, imu0 (with --calib or --openvio-config)")
    p.add_argument("--calib", default=None,
                   help="explicit sequence: LaMAria pinhole calibration JSON (or a basalt_calib.json)")
    p.add_argument("--openvio-config", default=None,
                   help="explicit sequence: complete OpenVIO configuration (camera, imu, rig, method)")
    p.add_argument("--output", default=None, help="exact output folder (one sequence)")
    p.add_argument("--max-frames", type=int, default=0, help="0 = all frames")
    p.add_argument("--refresh-data", action="store_true",
                   help="tumvi, euroc: extract the sequence from its bag / zip again (default: reuse the cache "
                        "in $DATA_CACHE when it holds enough frames)")

    g = p.add_argument_group("ground truth / evaluation (as in Basalt-VIO-Kosha)")
    g.add_argument("--gt", default=None, help="ground-truth trajectory (default: the one of the dataset)")
    g.add_argument("--gt-format", choices=["auto", "tum", "euroc"], default=None)
    g.add_argument("--gt-sensor", choices=["auto", "cam0", "imu"], default="auto",
                   help="sensor the GT poses refer to; auto picks the one whose "
                        "orientation agrees with the estimate")
    g.add_argument("--align", choices=["se3", "sim3"], default="se3")
    g.add_argument("--gt-max-gap-ms", type=float, default=200.0,
                   help="GT poses inside a gap of the estimate longer than this are skipped")
    g.add_argument("--relative-interval-s", type=float, default=1.0,
                   help="time interval for the relative errors (RTE, RRE)")

    g = p.add_argument_group("front end")
    g.add_argument("--frontend", choices=list(FRONTENDS), default="disk_magsac")
    g.add_argument("--device", default=None, help="cuda / cuda:0 / cpu (default: cuda when available)")
    g.add_argument("--require-cuda", action="store_true",
                   help="stop instead of running the front end on the CPU")
    g.add_argument("--stereo", choices=["both", "sgbm", "lightglue", "none"], default="both",
                   help="camera-1 pixels of the tracks. disk, disk_magsac: both = LightGlue matches, and dense "
                        "stereo (rectification + SGBM) for the tracks LightGlue misses; sgbm / lightglue: one "
                        "of the two. eloftr*, disk_raft: dense stereo. klt: OpenVIO's own stereo match. "
                        "none: monocular")
    g.add_argument("--max-detections", type=int, default=1024, help="DISK keypoints per image")
    g.add_argument("--grid-size", type=int, default=40,
                   help="new tracks: at most one per empty cell of this size [px]")
    g.add_argument("--magsac-px", type=float, default=1.5,
                   help="inlier threshold of MAGSAC++ (disk_magsac) and of the OANet front end [px]")
    g.add_argument("--raft-iters", type=int, default=12, help="disk_raft: RAFT refinement iterations")
    g.add_argument("--eloftr-backend", choices=["hf", "repo"], default=os.environ.get("ELOFTR_BACKEND", "hf"),
                   help="eloftr*: Efficient LoFTR from Hugging Face transformers, as in Basalt-VIO-Kosha "
                        "(default), or from the authors' repository in third_party/")
    g.add_argument("--no-klt", action="store_true",
                   help="disk*, eloftr*: do not continue unmatched tracks with optical flow")
    g.add_argument("--klt-max-age", type=int, default=10,
                   help="frames in a row a track may live on optical flow alone")
    g.add_argument("--no-preprocess", action="store_true",
                   help="feed the raw images to the networks (no CLAHE, bilateral filter, unsharp mask)")
    g.add_argument("--no-clahe", action="store_true")
    g.add_argument("--no-bilateral", action="store_true")
    g.add_argument("--no-unsharp", action="store_true")
    g.add_argument("--io-workers", type=int, default=16,
                   help="threads that read images ahead of the front end; 1 = off")
    g.add_argument("--tracks-from", default=None,
                   help="result folder of an earlier run of the same sequence and front end: reuse its "
                        "track files instead of running the front end again")

    g = p.add_argument_group("OpenVIO")
    g.add_argument("--vio", default=os.environ.get("OPENVIO_BIN", str(OPENVIO / "build" / "bin" / "vio")),
                   help="the vio executable")
    g.add_argument("--config", default=str(HERE / "configs" / "lamaria.yaml"),
                   help="LaMAria (--calib): method settings (feature_tracker ... estimator)")
    g.add_argument("--imu-noise", choices=["openvio", "kosha", "datasheet"], default="openvio",
                   help="LaMAria (--calib) only; the other datasets use the IMU noise of their OpenVIO "
                        "configuration. openvio: the model OpenVIO ships for a hand-held consumer IMU "
                        "(config/tum_vi.yaml); kosha: the model of Basalt-VIO-Kosha; datasheet: the "
                        "densities of the calibration file")
    g.add_argument("--imu-noise-scale", type=float, default=1.0)
    g.add_argument("--imu-intrinsics", default=None,
                   help="imu_intrinsics.json written by check_calibration.py of Basalt-VIO-Kosha: "
                        "corrects the raw IMU samples (gyroscope matrix, both biases)")
    g.add_argument("--pixel-sigma", type=float, default=None,
                   help="pixel noise of the estimator and the initializer [px] (default: 1.5 with a "
                        "learned front end; the value of the configuration, 1.0, with klt)")
    g.add_argument("--border-margin", type=int, default=10,
                   help="LaMAria (--calib): tracks closer than this to the image edge are not used [px]")
    g.add_argument("--vio-set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                   help="override an option of the OpenVIO configuration, e.g. "
                        "--vio-set estimator.max_landmarks=100 (may be repeated)")
    args = p.parse_args()

    os.environ["ELOFTR_BACKEND"] = args.eloftr_backend
    args.run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    args.command = " ".join(shlex.quote(a) for a in sys.argv)
    args.explicit = bool(args.dataset_path)
    if args.explicit:
        if args.tags:
            p.error("--dataset-path is one sequence; give no sequence names")
        if bool(args.calib) == bool(args.openvio_config):
            p.error("--dataset-path needs exactly one of --calib and --openvio-config")
    elif args.calib or args.openvio_config:
        p.error("--calib / --openvio-config need --dataset-path")
    else:
        args.tags = args.tags or datasets.sequences(args.dataset)
        if not args.tags:
            p.error(f"no sequences of {args.dataset} were found (see kosha_openvio/datasets.py for the paths)")
    if (args.output or args.gt or args.tracks_from) and len(args.tags) > 1:
        p.error("--gt/--output/--tracks-from apply to a single sequence")
    if args.tracks_from and args.frontend == "klt":
        p.error("--tracks-from needs a learned front end")
    for item in args.vio_set:
        if not re.fullmatch(r"[a-z0-9_]+(\.[a-z0-9_]+)+=.+", item):
            p.error(f"--vio-set {item!r}: expected SECTION.KEY=VALUE")
    return args


def resolve_paths(args: argparse.Namespace, tag) -> argparse.Namespace:
    """The sequence (args.spec) and the output folder of one run."""
    from kosha_openvio import datasets

    args = copy.copy(args)
    if args.explicit:
        gt = Path(args.gt) if args.gt else None
        args.spec = datasets.SequenceSpec(
            "custom", Path(args.dataset_path).name, Path(args.dataset_path),
            Path(args.openvio_config) if args.openvio_config else None,
            Path(args.calib) if args.calib else None, gt, args.gt_format or "auto")
        args.output = args.output or "results"
    else:
        spec = datasets.resolve(args.dataset, tag, args.max_frames, args.refresh_data)
        if args.gt:
            spec.gt = Path(args.gt)
        if args.gt_format:
            spec.gt_format = args.gt_format
        args.spec = spec
        args.output = args.output or str(
            Path(args.output_root) / args.run_name / args.dataset / tag / args.frontend)
    args.tag = args.spec.name
    for name, value in (("dataset", args.spec.path), ("calibration", args.spec.calib),
                        ("configuration", args.spec.config), ("ground truth", args.spec.gt),
                        ("--imu-intrinsics", args.imu_intrinsics), ("--config", args.config),
                        ("--tracks-from", args.tracks_from)):
        if value and not Path(value).exists():
            raise FileNotFoundError(f"{name}: {value} does not exist")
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
            # float(): the repr of a numpy scalar is "np.float64(...)" from numpy 2 on, which vio cannot read
            f.write(_seconds(t) + "," + ",".join(repr(float(v)) for v in (*a, *g)) + "\n")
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


def build_frontend(args, rig, stereo: bool):
    """The front end of --frontend on the rig (cameras.CameraRig). Returns
    (front end, its configuration as a dictionary, description)."""
    from kosha_openvio.stereo import StereoConfig

    calib = rig if stereo else rig.monocular()
    name = args.frontend
    if name in ("disk", "disk_magsac"):
        from kosha_openvio.frontend import FrontendConfig, LearnedFrontend

        cfg = FrontendConfig(
            max_detections=args.max_detections, grid_size=args.grid_size,
            magsac=name == "disk_magsac", magsac_px_threshold=args.magsac_px,
            klt_fallback=not args.no_klt, klt_max_age=args.klt_max_age,
        )
        frontend = LearnedFrontend(calib, cfg, args.device,
                                   StereoConfig(mode=args.stereo) if stereo else None)
        text = ("DISK + LightGlue" + (" + MAGSAC++" if cfg.magsac else " (no outlier rejection)")
                + (f", unmatched tracks followed by optical flow for up to {cfg.klt_max_age} frames"
                   if cfg.klt_fallback else ""))
    elif name in ("eloftr", "eloftr_oanet"):
        from kosha_openvio.frontend_loftr import SemiDenseConfig, SemiDenseFrontend

        cfg = SemiDenseConfig(
            grid_size=args.grid_size, verifier="oanet" if name == "eloftr_oanet" else "none",
            klt_fallback=not args.no_klt, klt_max_age=args.klt_max_age,
            inlier_px_threshold=args.magsac_px,
        )
        frontend = SemiDenseFrontend(calib, cfg, args.device, StereoConfig(mode="sgbm") if stereo else None)
        text = ("Efficient LoFTR matches, tracks refined by optical flow"
                + (", OANet outlier rejection" if name == "eloftr_oanet" else " (no outlier rejection)"))
    elif name == "disk_raft":
        from kosha_openvio.frontend_raft import RaftConfig, RaftFrontend

        cfg = RaftConfig(max_detections=args.max_detections, grid_size=args.grid_size,
                         raft_iters=args.raft_iters)
        frontend = RaftFrontend(calib, cfg, args.device, StereoConfig(mode="sgbm") if stereo else None)
        text = f"DISK keypoints tracked by RAFT ({cfg.raft_iters} iterations, forward-backward check)"
    else:
        raise ValueError(f"no Python front end for {name!r}")
    return frontend, asdict(cfg), text


def run_frontend(args, dataset, rig, num_frames: int, stems, out_dir: Path) -> dict:
    """The learned front end over the first `num_frames` frames; writes
    tracks/<name>.bin, frame_stats.csv and tracks.json. Returns the summary."""
    import cv2
    import torch
    from tqdm import tqdm

    from kosha_openvio.preprocess import ImagePreprocessor, PreprocessConfig
    from kosha_openvio.reports import ResourceMonitor
    from kosha_openvio.tracks_io import write_tracks

    if args.require_cuda and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available (torch.cuda.is_available() is False); "
                         "without --require-cuda the front end runs on the CPU")
    torch.manual_seed(0)
    cpus = usable_cpu_count()
    torch.set_num_threads(cpus)
    cv2.setNumThreads(cpus)

    pre_cfg = PreprocessConfig(
        enable=not args.no_preprocess, clahe=not args.no_clahe,
        bilateral=not args.no_bilateral, unsharp=not args.no_unsharp,
    )
    stereo = args.stereo != "none" and rig.num_cams > 1
    frontend, cfg_dict, description = build_frontend(args, rig, stereo)
    preprocessor = ImagePreprocessor(pre_cfg)
    device = frontend.device
    steps = [name for name, on in (("CLAHE", pre_cfg.clahe), ("bilateral", pre_cfg.bilateral),
                                   ("unsharp mask", pre_cfg.unsharp)) if on and pre_cfg.enable]
    print(f"front end: {FRONTENDS[args.frontend]}: {description}")
    print(f"device: {device} (usable CPUs: {cpus}), frames: {num_frames}")
    print("preprocessing: " + (" -> ".join(steps) if steps else "off"))
    print(f"stereo: {frontend.stereo_note if stereo else 'off (monocular)'}")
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
    monitor = ResourceMonitor()
    with monitor, open(out_dir / "frame_stats.csv", "w", buffering=1) as stats:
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
        "frontend": FRONTENDS[args.frontend],
        "description": description,
        "matcher": getattr(frontend, "matcher_note", None),
        "outlier_rejection": frontend.verify_summary() if hasattr(frontend, "verify_summary") else None,
        "utilization": monitor.summary(),
        "frames": num_frames,
        "names": [stems[0], stems[num_frames - 1]],
        "records": records,
        "device": str(device),
        "stereo": frontend.stereo_note if stereo else "off",
        "config": cfg_dict,
        "preprocess": asdict(pre_cfg),
        "versions": {"torch": torch.__version__, "opencv": cv2.__version__, "numpy": np.__version__},
        "mean_per_frame": {
            "detected": sums[0] / n, "matched": sums[1] / n, "tracked": sums[2] / n,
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
    print(f"tracks per frame: {m['tracks']:.1f} ({m['tracked']:.1f} continued, of them "
          f"{m['optical_flow']:.1f} by plain optical flow; {m['new']:.1f} new); "
          f"median track age {summary['median_track_age_frames']} frames")
    if summary["matcher"]:
        print("matcher: " + summary["matcher"])
    if summary["outlier_rejection"]:
        print(summary["outlier_rejection"])
    u = summary["utilization"]
    if u["samples"]:
        print(f"utilization: {u['cpu_cores_mean']:.1f} CPU cores (max {u['cpu_cores_max']:.1f})"
              + (f", GPU {u['gpu_util_mean']:.0f} % (max {u['gpu_util_max']:.0f} %), "
                 f"{u['gpu_mem_max_mb']:.0f} MB" if u["gpu_util_mean"] is not None else ""))
    if stereo:
        line = (f"stereo matches per frame: LightGlue {m['stereo_lightglue']:.1f}, "
                f"dense stereo {m['stereo_dense']:.1f}")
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
    from kosha_openvio.reports import ResourceMonitor, parse_stage_times

    trajectory = out_dir / "trajectory_tum.txt"
    for stale in (trajectory, out_dir / "frames.csv", out_dir / "reconstruction.ply"):
        if stale.exists():
            stale.unlink()
    cmd = [args.vio, "odometry", "--dataset_path", str(dataset_dir), "--config_path", str(config_path),
           "--output_path", str(trajectory), "--frames_path", str(out_dir / "frames.csv"),
           "--map_path", str(out_dir / "reconstruction.ply"), "--max_images", str(num_frames)]
    if tracks:
        cmd += ["--tracks_path", str(out_dir / "tracks")]
    cmd += [f"--{item}" for item in overrides]
    print("running: " + " ".join(shlex.quote(c) for c in cmd), flush=True)

    info = {"command": cmd, "initialized_image": None, "stopped": None, "external_tracks": None,
            "map_points": None}
    started = time.perf_counter()
    monitor = ResourceMonitor(gpu=False)  # the estimator does not use the GPU
    with monitor, open(out_dir / "openvio.log", "w") as log:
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
            m = re.search(r"Map: (\d+) points", line)
            if m:
                info["map_points"] = int(m.group(1))
        info["returncode"] = proc.wait()
    info["wall_s"] = time.perf_counter() - started
    info["utilization"] = monitor.summary()
    info["stage_ms"] = parse_stage_times((out_dir / "openvio.log").read_text(errors="replace"))
    sys.stdout.flush()
    return info


def evaluate_run(args, rig, out_dir: Path, num_frames: int, dataset) -> dict:
    """Compare trajectory_tum.txt with the ground truth (as run_vio.py of
    Basalt-VIO-Kosha): metrics.csv, trajectory_plot.png, estimate.txt."""
    from kosha_openvio.evaluation import Trajectory, evaluate, load_trajectory, write_metrics_csv
    from kosha_openvio.plotting import plot_trajectories

    spec = args.spec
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

    if not spec.gt:
        print("no ground truth for this sequence: no metrics.csv; trajectory_plot.png shows the estimate only"
              + (f" ({spec.note})" if spec.note else ""))
        plot_trajectories(str(out_dir / "trajectory_plot.png"), est.pos, est.pos[:1],
                          title="Estimate (no ground truth for this sequence; world frame of the estimate)")
        return out
    gt = load_trajectory(str(spec.gt), spec.gt_format)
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
          f"of {in_span} in the processed part of the sequence" + (f" ({spec.note})" if spec.note else ""))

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


def write_config(args, out_dir: Path, stereo_wanted: bool):
    """openvio_config.yaml of the run. Returns (path, rig for the front end,
    stereo: the configuration has two cameras)."""
    from kosha_openvio.calibration import imu_noise, load_rig, write_openvio_config
    from kosha_openvio.cameras import rig_from_openvio_yaml, write_monocular_config

    spec = args.spec
    config_path = out_dir / "openvio_config.yaml"
    if spec.config is None:
        # LaMAria: camera, imu and rig from calibration.json, the method settings from --config
        pinhole = load_rig(str(spec.calib))
        stereo = stereo_wanted and pinhole.num_cams > 1
        noise = imu_noise(pinhole, args.imu_noise, args.imu_noise_scale)
        write_openvio_config(
            str(config_path), pinhole if stereo else pinhole.monocular(), noise, args.config,
            border_margin=args.border_margin,
            comment=f"Written by kosha/run_openvio.py for {spec.dataset} {spec.name}.",
        )
        print(f"IMU noise model ({args.imu_noise}, x{args.imu_noise_scale:g}): gyroscope "
              f"{noise['gyro_noise']:.2e}, accelerometer {noise['accel_noise']:.2e}, bias random walks "
              f"{noise['gyro_walk']:.2e} / {noise['accel_walk']:.2e}")
    else:
        # EuRoC, TUM-VI: the configuration OpenVIO ships (the dataset's own calibration); Ego4D: the clip's own
        full = rig_from_openvio_yaml(str(spec.config))
        stereo = stereo_wanted and full.num_cams > 1
        if full.num_cams > 1 and not stereo:
            write_monocular_config(str(spec.config), str(config_path))
        else:
            shutil.copyfile(spec.config, config_path)
        print(f"configuration from {spec.config}" + ("" if stereo or full.num_cams == 1 else " (camera 0 only)"))
    rig = rig_from_openvio_yaml(str(config_path))
    if rig.num_cams != (2 if stereo else 1):
        raise RuntimeError(f"{config_path} has {rig.num_cams} cameras, expected {2 if stereo else 1}")
    for cam in range(rig.num_cams):
        c = rig.cameras[cam]
        print(f"camera {cam}: {c.model} {c.width} x {c.height}, fx {c.params[0]:.2f} fy {c.params[1]:.2f} "
              f"cx {c.params[2]:.2f} cy {c.params[3]:.2f}")
    if stereo:
        print(f"stereo rig: baseline {100 * rig.baseline():.1f} cm, "
              f"{rig.axes_angle_deg():.0f} deg between the optical axes")
    print(f"OpenVIO configuration: {config_path}")
    return config_path, rig, stereo


def run_sequence(args: argparse.Namespace) -> bool:
    """One sequence. Returns False when OpenVIO did not finish the sequence
    (the trajectory it wrote is still evaluated)."""
    from kosha_openvio import reports
    from kosha_openvio.dataset import EurocDataset

    spec = args.spec
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"dataset {spec.dataset}, sequence {spec.name}, front end {FRONTENDS[args.frontend]}")
    print(f"output folder: {out_dir}")
    info = {"dataset": spec.dataset, "sequence": spec.name, "frontend_key": args.frontend,
            "options": {k: v for k, v in sorted(vars(args).items())}, "machine": reports.machine()}

    def save_info():
        with open(out_dir / "run_info.json", "w") as f:
            json.dump(info, f, indent=2, default=str)

    save_info()
    if not Path(args.vio).is_file():
        raise SystemExit(f"{args.vio} does not exist. Build OpenVIO once with:\n"
                         f"  bash {HERE / 'scripts' / 'setup_pod.sh'}")

    # --- data ---------------------------------------------------------------------
    dataset = EurocDataset(str(spec.path))
    config_path, rig, stereo = write_config(args, out_dir, args.stereo != "none" and dataset.stereo)
    num_frames = len(dataset) if args.max_frames <= 0 else min(len(dataset), args.max_frames)
    if args.imu_intrinsics:
        M, bg, ba = load_imu_intrinsics(args.imu_intrinsics)
        dataset.gyro = np.ascontiguousarray(dataset.gyro @ M.T - bg)
        dataset.accel = np.ascontiguousarray(dataset.accel - ba)
        print(f"IMU intrinsics from {args.imu_intrinsics}: gyroscope bias "
              f"{np.round(np.degrees(bg), 3)} deg/s, scale {np.round(np.diag(M), 4)}, "
              f"accelerometer bias {np.round(ba, 3)} m/s^2")
    duration = (dataset.image_t_ns[num_frames - 1] - dataset.image_t_ns[0]) / 1e9
    print(f"data: {dataset.root}, {num_frames} of {len(dataset)} frames ({duration:.1f} s)")
    stems = prepare_dataset(dataset, num_frames, out_dir / "dataset",
                            with_camera1=stereo and args.frontend == "klt")

    # --- front end ----------------------------------------------------------------
    overrides = []
    learned = args.frontend != "klt"
    if learned:
        if args.tracks_from:
            info["frontend"] = reuse_tracks(Path(args.tracks_from), stems, num_frames, out_dir)
        else:
            info["frontend"] = run_frontend(args, dataset, rig, num_frames, stems, out_dir)
        save_info()
        pixel_sigma = 1.5 if args.pixel_sigma is None else args.pixel_sigma
        # a fixed cap per cell: every track of the front end is used
        overrides += ["feature_tracker.min_features_per_cell=0"]
    else:
        info["frontend"] = {"frontend": FRONTENDS["klt"]}
        pixel_sigma = args.pixel_sigma
        print("front end: OpenVIO's own feature tracker (optical flow)"
              + (", stereo match by optical flow" if stereo else ", monocular"))
    if pixel_sigma is not None:
        overrides += [f"estimator.pixel_sigma={pixel_sigma}", f"initializer.pixel_sigma={pixel_sigma}"]
    overrides += args.vio_set  # the user's overrides come last and win

    # --- estimator ----------------------------------------------------------------
    vio = run_vio(args, out_dir / "dataset", config_path, out_dir, num_frames,
                  tracks=learned, overrides=overrides)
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
        images = max(ext.get("images", 1), 1)
        print(f"tracks used by OpenVIO per image: {ext.get('used', 0) / images:.1f} of "
              f"{ext.get('camera0', 0) / images:.1f} given; camera-1 pixels accepted: "
              f"{ext.get('camera1_used', 0)} of {ext.get('camera1', 0)}")
    if vio["map_points"] is not None:
        print(f"reconstruction.ply: {vio['map_points']} points with intensity colors")

    # --- latency table (also for a run without a trajectory) -----------------------
    front = info["frontend"]
    rows = reports.write_latency(
        out_dir / "latency.csv", num_frames, front.get("mean_stage_ms") or {}, vio["stage_ms"],
        vio["wall_s"], front.get("utilization"), vio["utilization"], info["machine"]["cpu_count"])
    reports.print_latency(rows)

    trajectory = out_dir / "trajectory_tum.txt"
    if not trajectory.is_file() or trajectory.stat().st_size == 0:
        raise RuntimeError(f"OpenVIO wrote no poses (see {out_dir / 'openvio.log'})")

    # --- IMU biases and corrections ---------------------------------------------------
    imu = reports.imu_report(out_dir / "frames.csv", out_dir / "openvio.log", out_dir)
    info["imu"] = imu
    if imu:
        c = imu["corrections"]
        print(f"IMU: gyroscope bias {imu['gyro_bias_norm']['last']:.4f} deg/s (change over the run "
              f"{imu['gyro_bias_norm']['change']:+.4f}), accelerometer bias {imu['accel_bias_norm']['last']:.4f} "
              f"m/s^2 ({imu['accel_bias_norm']['change']:+.4f}); time offset {imu['time_offset_ms']['last']:.3f} ms"
              + (f"; extrinsics corrected by {np.linalg.norm(c['extrinsic_rotation_deg']):.4f} deg, "
                 f"{np.linalg.norm(c['extrinsic_translation_cm']):.4f} cm"
                 if "extrinsic_rotation_deg" in c and "extrinsic_translation_cm" in c else ""))

    # --- evaluation -----------------------------------------------------------------
    info["result"] = evaluate_run(args, rig, out_dir, num_frames, dataset)
    save_info()
    print(f"results written to {out_dir.resolve()}")
    return vio["returncode"] == 0


def main() -> None:
    from kosha_openvio.datasets import SkipSequence

    args = parse_args()
    failed = []
    tags = [None] if args.explicit else args.tags
    for tag in tags:
        if tag:
            print(f"\n=== {args.dataset} {tag} {args.frontend}")
        try:
            if not run_sequence(resolve_paths(args, tag)):
                failed.append(tag or "sequence")
        except SkipSequence as skip:
            print(f"SKIPPED: {skip}")
        except Exception:
            if len(tags) <= 1:
                raise
            traceback.print_exc()
            failed.append(tag)
    if failed:
        raise SystemExit(f"FAILED: {' '.join(str(t) for t in failed)}")


if __name__ == "__main__":
    main()
