#!/usr/bin/env python3
"""DISK + LightGlue + MAGSAC++ front end over a prepared input folder.

    python scripts/make_tracks.py <run>/input <run>/tracks

Runs the first front end of Basalt-VIO-Kosha (kosha_frontend/frontend.py) on
the images of images.csv and writes what the estimators read:

    <tracks>/<timestamp_ns>.bin   track id, camera, pixel position per record
    <tracks>/frames.csv           per image: counts, relative camera motion
    <tracks>/summary.json         settings and statistics of this run

Needs a CUDA GPU for a usable speed (it runs on the CPU too, slowly).
A finished track folder for the same images and settings is kept (--force
recomputes it).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

import _paths  # noqa: F401
from kosha_frontend.calibration import Calibration, matrix_to_quat
from kosha_frontend.tracks_io import write_frames_csv, write_tracks


def read_images_csv(path):
    stamps, paths = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tok = [t.strip() for t in line.split(",")]
            stamps.append(int(tok[0]))
            paths.append([t for t in tok[1:] if t])
    return np.asarray(stamps, dtype=np.int64), paths


def read_imu_csv(path):
    data = np.loadtxt(path, delimiter=",", comments="#", ndmin=2, usecols=(1, 2, 3))
    with open(path) as f:
        stamps = [int(line.split(",", 1)[0]) for line in f if line[:1].isdigit()]
    return np.asarray(stamps, dtype=np.int64), data


def iter_images(paths, workers: int, lookahead: int = 48):
    """Yield the images of every frame in order while threads read ahead
    (image files sit on a network volume on the pod)."""
    import cv2

    def load(i):
        images = []
        for p in paths[i]:
            img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            if img is None:
                raise FileNotFoundError(f"could not read image {p}")
            images.append(img)
        return images

    if workers <= 1:
        for i in range(len(paths)):
            yield load(i)
        return
    pool = ThreadPoolExecutor(max_workers=workers)
    pending = deque()
    todo = iter(range(len(paths)))

    def fill():
        while len(pending) < lookahead:
            i = next(todo, None)
            if i is None:
                return
            pending.append(pool.submit(load, i))

    try:
        fill()
        while pending:
            images = pending.popleft().result()
            fill()
            yield images
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def to_gray_tensor(img, device):
    """uint8 / uint16 / float image (H,W) or (H,W,3) -> (1,1,H,W) in [0,1]."""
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


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="prepared input folder (scripts/prepare_sequence.py)")
    p.add_argument("tracks", help="track folder to write")
    p.add_argument("--device", default=None, help="device for the networks (default: cuda if available)")
    p.add_argument("--mono", action="store_true", help="camera 0 only: no stereo matches")
    p.add_argument("--max-detections", type=int, default=None, help="DISK keypoint budget per image (default 1024)")
    p.add_argument("--grid-size", type=int, default=None, help="cell size in pixels for new tracks (default 40)")
    p.add_argument("--magsac-px", type=float, default=None, help="MAGSAC++ threshold in pixels (default 1.5)")
    p.add_argument("--no-preprocess", action="store_true",
                   help="no noise-adaptive bilateral filter before the detector")
    p.add_argument("--io-workers", type=int, default=16, help="threads that read images ahead")
    p.add_argument("--force", action="store_true", help="recompute an existing track folder")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    inp, out = Path(args.input), Path(args.tracks)
    stamps, paths = read_images_csv(inp / "images.csv")
    calib = Calibration.load(inp / "calibration.json")
    if args.mono or min(len(p) for p in paths) < 2:
        calib.cameras = calib.cameras[:1]
    num_cams = calib.num_cams

    settings = {
        "frames": int(len(stamps)), "first_ns": int(stamps[0]), "last_ns": int(stamps[-1]),
        "cameras": num_cams, "max_detections": args.max_detections, "grid_size": args.grid_size,
        "magsac_px": args.magsac_px, "preprocess": not args.no_preprocess,
    }
    summary_path = out / "summary.json"
    if summary_path.is_file() and not args.force:
        try:
            old = json.loads(summary_path.read_text())
        except ValueError:
            old = {}
        if old.get("settings") == settings and old.get("complete"):
            print(f"tracks for these {len(stamps)} images exist already: {out} (--force recomputes)")
            return 0
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("*.bin"):
        stale.unlink()
    summary_path.unlink(missing_ok=True)

    # torch / kornia are imported here so that --help works without them
    import torch

    from kosha_frontend.frontend import FrontendConfig, LearnedFrontend
    from kosha_frontend.preprocess import ImagePreprocessor, PreprocessConfig

    torch.manual_seed(0)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type != "cuda":
        print("WARNING: no CUDA device, the networks run on the CPU (slow)", file=sys.stderr)

    cfg = FrontendConfig()
    if args.max_detections is not None:
        cfg.max_detections = args.max_detections
    if args.grid_size is not None:
        cfg.grid_size = args.grid_size
    if args.magsac_px is not None:
        cfg.magsac_px_threshold = args.magsac_px
    frontend = LearnedFrontend(calib, cfg, device)
    preprocessor = ImagePreprocessor(PreprocessConfig(enable=not args.no_preprocess))

    imu_t, gyro = read_imu_csv(inp / "imu.csv")

    try:
        from tqdm import tqdm
    except ImportError:  # progress bar only
        def tqdm(it, **_):
            return it

    rows, first_seen, ages = [], {}, []
    counts = {"cam0": [], "tracked": [], "stereo": [], "new": []}
    rel_valid = 0
    last_t = None
    t_start = time.time()
    frames = zip(stamps.tolist(), iter_images([p[:num_cams] for p in paths], args.io_workers))
    for index, (t_ns, images) in enumerate(tqdm(frames, total=len(stamps), unit="img", mininterval=2.0)):
        tensors = [to_gray_tensor(img, device) for img in images]
        if last_t is None:
            g = np.zeros((0, 3))
        else:
            lo, hi = np.searchsorted(imu_t, [last_t, t_ns], side="right")
            g = gyro[lo:hi]
        pre = preprocessor(tensors, g)
        obs = frontend.process(pre.images, sudden_motion=pre.sudden_motion)
        last_t = t_ns

        write_tracks(out, t_ns, obs.ids, obs.points)

        row = {
            "timestamp_ns": t_ns, "detected": obs.num_detected, "tracked": obs.num_tracked,
            "new": obs.num_new, "stereo": obs.num_stereo, "sudden_motion": int(pre.sudden_motion),
            "rel_valid": 0, "rel_inliers": 0, "rel_qx": 0.0, "rel_qy": 0.0, "rel_qz": 0.0,
            "rel_qw": 1.0, "rel_tx": 0.0, "rel_ty": 0.0, "rel_tz": 0.0,
        }
        if obs.rel_R is not None:
            q = matrix_to_quat(obs.rel_R)
            row.update(rel_valid=1, rel_inliers=obs.rel_inliers,
                       rel_qx=repr(float(q[0])), rel_qy=repr(float(q[1])), rel_qz=repr(float(q[2])),
                       rel_qw=repr(float(q[3])), rel_tx=repr(float(obs.rel_t[0])),
                       rel_ty=repr(float(obs.rel_t[1])), rel_tz=repr(float(obs.rel_t[2])))
            rel_valid += 1
        rows.append(row)

        ids0 = obs.ids[0]
        for i in ids0.tolist():
            first_seen.setdefault(i, index)
        ages.append(float(np.median([index - first_seen[i] for i in ids0.tolist()])) if len(ids0) else 0.0)
        counts["cam0"].append(len(ids0))
        counts["tracked"].append(obs.num_tracked)
        counts["stereo"].append(obs.num_stereo)
        counts["new"].append(obs.num_new)

    seconds = time.time() - t_start
    write_frames_csv(out / "frames.csv", rows)

    def med(values):
        return float(np.median(values)) if len(values) else 0.0

    stats = {
        "tracks_per_image_median": med(counts["cam0"]),
        "tracks_per_image_min": int(min(counts["cam0"])) if counts["cam0"] else 0,
        "tracked_per_image_median": med(counts["tracked"][1:]),
        "new_per_image_median": med(counts["new"][1:]),
        "stereo_per_image_median": med(counts["stereo"]),
        "track_age_median_frames": med(ages[len(ages) // 4:]),
        "tracks_total": len(first_seen),
        "relative_pose_valid": rel_valid,
        "seconds": seconds,
        "images_per_second": len(stamps) / max(seconds, 1e-9),
    }
    summary = {
        "complete": True, "settings": settings, "frontend_config": asdict(cfg),
        "device": str(device), "statistics": stats,
    }
    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"front end: {len(stamps)} images in {seconds:.1f} s ({stats['images_per_second']:.1f} per second, {device})")
    print(f"tracks per image: median {stats['tracks_per_image_median']:.0f} (min {stats['tracks_per_image_min']}), "
          f"continued {stats['tracked_per_image_median']:.0f}, new {stats['new_per_image_median']:.0f}, "
          f"stereo {stats['stereo_per_image_median']:.0f}; median track age {stats['track_age_median_frames']:.0f} images")
    print(f"relative pose from MAGSAC++ on {rel_valid} of {len(stamps) - 1} image pairs")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
