"""The tracks file exchanged between the Python front end and
okvis_app_kosha (little endian):

    char[4] "KTRK", uint32 version (1), uint32 number of cameras,
    uint32 number of frames, float32 keypoint size [px]
    per frame: int64 timestamp [ns], then per camera:
        uint32 n, n x (int32 track id, float32 x, float32 y)

The keypoint size follows OpenCV's cv::KeyPoint::size; OKVIS derives the
standard deviation of a keypoint measurement from it as 0.8 * size / 12 px.
"""

from __future__ import annotations

import struct
from typing import BinaryIO, List, Sequence, Tuple

import numpy as np

MAGIC = b"KTRK"
VERSION = 1
_HEADER = struct.Struct("<4sIIIf")
_RECORD = np.dtype([("id", "<i4"), ("x", "<f4"), ("y", "<f4")])


def sigma_to_size(sigma_px: float) -> float:
    return float(sigma_px) * 12.0 / 0.8


class TracksWriter:
    """Writes the frames one by one; the frame count is filled in on close."""

    def __init__(self, path: str, num_cams: int, keypoint_sigma_px: float):
        self.path = path
        self.num_cams = int(num_cams)
        self.size = sigma_to_size(keypoint_sigma_px)
        self.num_frames = 0
        self._f: BinaryIO = open(path, "wb")
        self._f.write(_HEADER.pack(MAGIC, VERSION, self.num_cams, 0, self.size))

    def add(self, t_ns: int, ids: Sequence[np.ndarray], points: Sequence[np.ndarray]) -> None:
        if len(ids) != self.num_cams or len(points) != self.num_cams:
            raise ValueError("one id and point array per camera is needed")
        self._f.write(struct.pack("<q", int(t_ns)))
        for cam_ids, cam_pts in zip(ids, points):
            rec = np.zeros(len(cam_ids), dtype=_RECORD)
            if len(cam_ids):
                if int(np.max(cam_ids)) >= 2**31:
                    raise ValueError("track id does not fit into 32 bits")
                rec["id"] = cam_ids
                rec["x"] = cam_pts[:, 0]
                rec["y"] = cam_pts[:, 1]
            self._f.write(struct.pack("<I", len(rec)))
            self._f.write(rec.tobytes())
        self.num_frames += 1

    def close(self) -> None:
        if self._f.closed:
            return
        self._f.seek(0)
        self._f.write(_HEADER.pack(MAGIC, VERSION, self.num_cams, self.num_frames, self.size))
        self._f.close()

    def __enter__(self) -> "TracksWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def read_header(path: str) -> Tuple[int, int, float]:
    """(number of cameras, number of frames, keypoint size)."""
    with open(path, "rb") as f:
        raw = f.read(_HEADER.size)
    if len(raw) != _HEADER.size:
        raise ValueError(f"{path} is not a tracks file")
    magic, version, num_cams, num_frames, size = _HEADER.unpack(raw)
    if magic != MAGIC or version != VERSION:
        raise ValueError(f"{path} is not a tracks file (version {VERSION})")
    return int(num_cams), int(num_frames), float(size)


def read_tracks(path: str, max_frames: int = 0):
    """Returns (timestamps [ns] (F,), frames), where frames[f][cam] is
    (ids (N,) int64, points (N,2) float64)."""
    num_cams, num_frames, _ = read_header(path)
    if max_frames:
        num_frames = min(num_frames, max_frames)
    stamps: List[int] = []
    frames: List[List[Tuple[np.ndarray, np.ndarray]]] = []
    with open(path, "rb") as f:
        f.seek(_HEADER.size)
        for _ in range(num_frames):
            (t_ns,) = struct.unpack("<q", f.read(8))
            cams = []
            for _ in range(num_cams):
                (n,) = struct.unpack("<I", f.read(4))
                rec = np.frombuffer(f.read(n * _RECORD.itemsize), dtype=_RECORD)
                cams.append((rec["id"].astype(np.int64),
                             np.stack([rec["x"], rec["y"]], axis=1).astype(np.float64)))
            stamps.append(t_ns)
            frames.append(cams)
    return np.asarray(stamps, dtype=np.int64), frames
