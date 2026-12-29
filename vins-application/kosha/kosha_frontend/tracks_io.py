"""Track files exchanged with the native estimators.

``<tracks>/<timestamp_ns>.bin``, one file per image: little-endian records of
``int32 track id, int32 camera, float32 x, float32 y`` (16 bytes; pixel
coordinates, origin at the centre of the top-left pixel). A track id denotes
one landmark across frames and cameras. Records of camera 0 come first; a
camera-1 record always has a camera-0 record with the same id in the same file
(the stereo match of that track). This is the record layout the other modules
of Benchmark-VIO use.

``<tracks>/frames.csv``, one row per image in processing order::

    timestamp_ns,detected,tracked,new,stereo,sudden_motion,
    rel_valid,rel_inliers,rel_qx,rel_qy,rel_qz,rel_qw,rel_tx,rel_ty,rel_tz

``rel_*`` is the motion of camera 0 from the previous image to this one taken
from the MAGSAC++ essential matrix: a point p_prev in the previous camera
frame is ``R(rel_q) p_prev + s * rel_t`` in the current one, with ``rel_t`` a
unit vector (the scale s is not observable from one camera). ``rel_valid`` is
0 for the first image and where no model was found.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

RECORD = np.dtype([("id", "<i4"), ("cam", "<i4"), ("x", "<f4"), ("y", "<f4")])
MAX_ID = np.iinfo(np.int32).max

FRAME_COLUMNS = [
    "timestamp_ns", "detected", "tracked", "new", "stereo", "sudden_motion",
    "rel_valid", "rel_inliers", "rel_qx", "rel_qy", "rel_qz", "rel_qw",
    "rel_tx", "rel_ty", "rel_tz",
]


def pack_tracks(ids_per_cam: Sequence, points_per_cam: Sequence) -> np.ndarray:
    """Records of one image from per-camera ids (N,) and points (N,2)."""
    parts = []
    seen0 = None
    for cam, (ids, points) in enumerate(zip(ids_per_cam, points_per_cam)):
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if len(ids) != len(points):
            raise ValueError(f"camera {cam}: ids and points differ in length")
        if len(ids) and (ids.min() < 0 or ids.max() > MAX_ID):
            raise ValueError("track ids must fit a nonnegative int32")
        if len(np.unique(ids)) != len(ids):
            raise ValueError(f"camera {cam}: a track id may appear once per image")
        if not np.isfinite(points).all():
            raise ValueError("nonfinite track position")
        if cam == 0:
            seen0 = set(ids.tolist())
        elif not set(ids.tolist()) <= seen0:
            raise ValueError(f"camera {cam} holds a track that camera 0 does not")
        rec = np.zeros(len(ids), dtype=RECORD)
        rec["id"], rec["cam"] = ids, cam
        rec["x"], rec["y"] = points[:, 0], points[:, 1]
        parts.append(rec)
    return np.concatenate(parts) if parts else np.zeros(0, dtype=RECORD)


def track_path(directory, timestamp_ns: int) -> Path:
    return Path(directory) / f"{int(timestamp_ns)}.bin"


def write_tracks(directory, timestamp_ns: int, ids_per_cam, points_per_cam) -> int:
    """Write the tracks of one image; returns the number of records."""
    records = pack_tracks(ids_per_cam, points_per_cam)
    track_path(directory, timestamp_ns).write_bytes(records.tobytes())
    return len(records)


def read_tracks(path) -> np.ndarray:
    """Records of one track file as a structured array (id, cam, x, y)."""
    raw = Path(path).read_bytes()
    if len(raw) % RECORD.itemsize:
        raise ValueError(f"malformed track file: {path}")
    return np.frombuffer(raw, dtype=RECORD)


def write_frames_csv(path, rows: List[Dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FRAME_COLUMNS)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def read_frames_csv(path) -> List[Dict[str, float]]:
    with open(path, newline="") as f:
        rows = []
        for row in csv.DictReader(f):
            out = {k: float(v) for k, v in row.items() if k != "timestamp_ns"}
            out["timestamp_ns"] = int(row["timestamp_ns"])
            rows.append(out)
        return rows
