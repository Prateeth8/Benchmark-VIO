"""Track file exchanged with the LARVIO estimator (app/larvioTracks.cpp,
include/larvio/track_feed.h). Little-endian:

    header   char[8] "LVTRACK1", int32 image width, int32 image height,
             int64 number of frames
    frame    int64 timestamp [ns], int32 number of records n, int32 0
             n records: int32 track id, float32 x [px], float32 y [px]

A track id denotes one landmark over the images; x, y are pixels of the image
the front end saw. Frames are ordered by time.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Iterator, Tuple

import numpy as np

MAGIC = b"LVTRACK1"
HEADER = struct.Struct("<8siiq")
FRAME = struct.Struct("<qii")
RECORD = np.dtype([("id", "<i4"), ("x", "<f4"), ("y", "<f4")])
MAX_ID = np.iinfo(np.int32).max


class TrackWriter:
    """Writes the frames one by one; the frame count of the header is filled
    in by ``close``. A file that was not closed is rejected by the reader."""

    def __init__(self, path, width: int, height: int):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.width, self.height = int(width), int(height)
        self.frames = 0
        self.records = 0
        self._last_t = None
        self._file = open(self.path, "wb")
        # more frames than any file holds: the reader fails on an unfinished file
        self._file.write(HEADER.pack(MAGIC, self.width, self.height, 2**62))

    def add(self, t_ns: int, ids, points) -> int:
        """Tracks of one image: ids (N,), pixel positions (N,2)."""
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if len(ids) != len(points):
            raise ValueError("ids and points differ in length")
        if len(ids) and (ids.min() < 0 or ids.max() > MAX_ID):
            raise ValueError("track ids must fit a nonnegative int32")
        if len(np.unique(ids)) != len(ids):
            raise ValueError("a track id may appear once per image")
        if not np.isfinite(points).all():
            raise ValueError("nonfinite track position")
        t_ns = int(t_ns)
        if self._last_t is not None and t_ns <= self._last_t:
            raise ValueError("timestamps must increase")
        self._last_t = t_ns

        records = np.zeros(len(ids), dtype=RECORD)
        records["id"] = ids
        records["x"], records["y"] = points[:, 0], points[:, 1]
        self._file.write(FRAME.pack(t_ns, len(records), 0))
        self._file.write(records.tobytes())
        self.frames += 1
        self.records += len(records)
        return len(records)

    def close(self) -> None:
        if self._file is None:
            return
        self._file.seek(0)
        self._file.write(HEADER.pack(MAGIC, self.width, self.height, self.frames))
        self._file.close()
        self._file = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        # an interrupted run leaves the placeholder count: the file stays invalid
        if exc_type is None:
            self.close()
        elif self._file is not None:
            self._file.close()
            self._file = None


def read_header(path) -> Tuple[int, int, int]:
    """(image width, image height, number of frames) of a track file."""
    with open(path, "rb") as f:
        raw = f.read(HEADER.size)
    if len(raw) != HEADER.size:
        raise ValueError(f"{path}: not a track file")
    magic, width, height, frames = HEADER.unpack(raw)
    if magic != MAGIC:
        raise ValueError(f"{path}: not a track file")
    return width, height, frames


def read_tracks(path) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield (timestamp [ns], records) per frame; records is a structured
    array with the fields id, x, y."""
    _, _, frames = read_header(path)
    with open(path, "rb") as f:
        f.seek(HEADER.size)
        for _ in range(frames):
            raw = f.read(FRAME.size)
            if len(raw) != FRAME.size:
                raise ValueError(f"{path}: the file ends early")
            t_ns, n, _reserved = FRAME.unpack(raw)
            body = f.read(n * RECORD.itemsize)
            if len(body) != n * RECORD.itemsize:
                raise ValueError(f"{path}: the file ends early")
            yield t_ns, np.frombuffer(body, dtype=RECORD)
