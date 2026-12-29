"""Stage 1: run the front end over a sequence and write the feature file the
offline estimator reads.

Feature file (text, see offline/plvio_offline.cpp):

    # comment
    frame <index> <timestamp_ns> <num_points> <num_lines>
    p <track_id> <x> <y>                 normalized image coordinates of cam0
    l <line_id> <xs> <ys> <xe> <ye>      normalized end points

Next to it: ``frontend_frames.csv`` (statistics per image) and
``features_meta.json`` (settings and number of frames; a later run with the
same settings reuses the file instead of running the networks again).
"""

from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np

from .calibration import Calibration

FEATURES = "features.txt"
FRAMES = "frontend_frames.csv"
META = "features_meta.json"
FORMAT_VERSION = 1

FRAME_COLUMNS = [
    "index", "timestamp_ns", "detected", "matched", "tracked", "new", "points",
    "track_age_median", "magsac", "lines_detected", "lines_tracked", "lines",
    "point_ms", "line_ms",
]


def to_gray_u8(image: np.ndarray) -> np.ndarray:
    """Image as read with IMREAD_UNCHANGED -> (H,W) uint8."""
    if image.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        image = cv2.cvtColor(image, code)
    if image.dtype == np.uint16:
        image = (image >> 8).astype(np.uint8)
    elif image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def write_frame(f, index: int, t_ns: int, point_ids, point_xy, line_ids, line_xyxy) -> None:
    f.write(f"frame {index} {t_ns} {len(point_ids)} {len(line_ids)}\n")
    for i, (x, y) in zip(point_ids, point_xy):
        f.write(f"p {int(i)} {x:.9f} {y:.9f}\n")
    for i, (xs, ys, xe, ye) in zip(line_ids, line_xyxy):
        f.write(f"l {int(i)} {xs:.9f} {ys:.9f} {xe:.9f} {ye:.9f}\n")


def reusable(work_dir: str, settings: Dict[str, Any], num_frames: int) -> bool:
    """True if `work_dir` holds a finished feature file made with the same
    settings that covers at least `num_frames` images."""
    d = Path(work_dir)
    try:
        with open(d / META) as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return False
    return (
        meta.get("format") == FORMAT_VERSION
        and meta.get("settings") == json.loads(json.dumps(settings))
        and int(meta.get("frames", 0)) >= num_frames
        and (d / FEATURES).is_file()
        and (d / FRAMES).is_file()
    )


def extract_features(
    dataset,
    calib: Calibration,
    work_dir: str,
    indices,
    point_frontend,
    line_tracker,
    settings: Dict[str, Any],
    io_workers: int = 16,
    progress: bool = True,
) -> Dict[str, Any]:
    """Run `point_frontend` (and `line_tracker`, may be None) on the images
    `indices` of `dataset`; write the feature file into `work_dir`."""
    d = Path(work_dir)
    d.mkdir(parents=True, exist_ok=True)
    indices = list(indices)
    for name in (META, FEATURES, FRAMES):
        if (d / name).exists():
            (d / name).unlink()
    tmp_features = d / (FEATURES + ".part")

    bar = None
    if progress:
        try:
            from tqdm import tqdm
            bar = tqdm(total=len(indices), unit="img", dynamic_ncols=True, mininterval=2.0)
        except ImportError:
            bar = None

    t_start = time.perf_counter()
    with open(tmp_features, "w") as ff, open(d / FRAMES, "w", newline="") as fc:
        ff.write("# PL-VIO feature file, format 1: points and line end points in normalized "
                 "image coordinates of cam0\n")
        ff.write(f"# point front end: {point_frontend.name}\n")
        writer = csv.writer(fc)
        writer.writerow(FRAME_COLUMNS)
        for k, (index, images) in enumerate(dataset.iter_images(indices, workers=io_workers)):
            gray = to_gray_u8(images[0])
            if (gray.shape[1], gray.shape[0]) != tuple(calib.size):
                raise ValueError(
                    f"image {index} is {gray.shape[1]}x{gray.shape[0]} px but the calibration "
                    f"is for {calib.size[0]}x{calib.size[1]} px"
                )
            t0 = time.perf_counter()
            pts = point_frontend.process(gray)
            t1 = time.perf_counter()
            if line_tracker is not None:
                lines = line_tracker.process(gray)
                line_ids, segments = lines.ids, lines.segments
                line_stats = (lines.num_detected, lines.num_tracked)
            else:
                line_ids, segments = np.zeros(0, np.int64), np.zeros((0, 4))
                line_stats = (0, 0)
            t2 = time.perf_counter()

            xy = calib.normalized(pts.points)
            ends = np.concatenate(
                [calib.normalized(segments[:, :2]), calib.normalized(segments[:, 2:])], axis=1
            ) if len(segments) else np.zeros((0, 4))
            t_ns = int(dataset.image_t_ns[index])
            write_frame(ff, k, t_ns, pts.ids, xy, line_ids, ends)
            writer.writerow([
                k, t_ns, pts.num_detected, pts.num_matched, pts.num_tracked, pts.num_new,
                len(pts.ids), f"{float(np.median(pts.ages)) if len(pts.ages) else 0:.1f}",
                int(pts.magsac_used), line_stats[0], line_stats[1], len(line_ids),
                f"{1e3 * (t1 - t0):.2f}", f"{1e3 * (t2 - t1):.2f}",
            ])
            if bar is not None:
                bar.update(1)
                if k % 50 == 0:
                    bar.set_postfix_str(f"{len(pts.ids)} points ({pts.num_tracked} tracked), "
                                        f"{len(line_ids)} lines")
    if bar is not None:
        bar.close()
    os.replace(tmp_features, d / FEATURES)
    seconds = time.perf_counter() - t_start
    meta = {
        "format": FORMAT_VERSION,
        "settings": settings,
        "frames": len(indices),
        "seconds": round(seconds, 2),
        "front_end": point_frontend.name,
    }
    with open(d / META, "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def read_frame_stats(work_dir: str, num_frames: Optional[int] = None):
    with open(Path(work_dir) / FRAMES, newline="") as f:
        rows = list(csv.DictReader(f))
    return rows if num_frames is None else rows[:num_frames]


def describe(rows) -> Dict[str, float]:
    """Summary of the per-image statistics of the front end."""
    def col(name, cast=float):
        return np.array([cast(r[name]) for r in rows]) if rows else np.zeros(0)

    later = rows[1:] if len(rows) > 1 else rows
    def med(name, source=rows):
        v = np.array([float(r[name]) for r in source])
        return float(np.median(v)) if len(v) else 0.0

    return {
        "frames": len(rows),
        "points_median": med("points"),
        "points_min": float(col("points").min()) if rows else 0.0,
        "tracked_median": med("tracked", later),
        "matched_median": med("matched", later),
        "track_age_median": med("track_age_median"),
        "magsac_frames": int(col("magsac").sum()) if rows else 0,
        "lines_median": med("lines"),
        "lines_tracked_median": med("lines_tracked", later),
        "point_ms_median": med("point_ms"),
        "line_ms_median": med("line_ms"),
    }
