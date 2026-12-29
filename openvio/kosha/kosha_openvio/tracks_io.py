"""Track files read by `vio --tracks_path` (OdometryPipeline::SetTracksPath).

One file per image, ``<image name without extension>.bin``: little-endian
records of ``int32 track id, int32 camera, float32 x, float32 y`` (16 bytes).
A track id denotes one point across images and cameras; camera is 0, or 1 for
the pixel of the same point in the second camera of the stereo rig. The record
is the one the learned front end of anchorflow-vio in this repository writes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

RECORD = np.dtype([("id", "<i4"), ("cam", "<i4"), ("x", "<f4"), ("y", "<f4")])
MAX_ID = np.iinfo(np.int32).max


def pack_tracks(ids, points, cam: int = 0) -> np.ndarray:
    ids = np.asarray(ids, dtype=np.int64).reshape(-1)
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(ids) != len(points):
        raise ValueError("ids and points differ in length")
    if len(ids) and (ids.min() < 0 or ids.max() > MAX_ID):
        raise ValueError("track ids must fit a non-negative int32")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("a track id may appear once per image and camera")
    if not np.isfinite(points).all():
        raise ValueError("non-finite track position")
    records = np.zeros(len(ids), dtype=RECORD)
    records["id"], records["cam"] = ids, cam
    records["x"], records["y"] = points[:, 0], points[:, 1]
    return records


def write_tracks(directory, name: str, ids: Sequence, points: Sequence) -> int:
    """Write the tracks of one image: ids[c], points[c] for camera c (0, 1).
    Returns the number of records."""
    if len(ids) > 2 or len(ids) != len(points):
        raise ValueError("expected the tracks of one or two cameras")
    records = np.concatenate([pack_tracks(i, p, cam) for cam, (i, p) in enumerate(zip(ids, points))])
    (Path(directory) / f"{name}.bin").write_bytes(records.tobytes())
    return len(records)


def read_tracks(path) -> np.ndarray:
    """Records of one track file as a structured array (id, cam, x, y)."""
    raw = Path(path).read_bytes()
    if len(raw) % RECORD.itemsize:
        raise ValueError(f"malformed track file: {path}")
    return np.frombuffer(raw, dtype=RECORD)
