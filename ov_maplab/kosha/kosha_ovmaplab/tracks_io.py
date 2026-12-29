"""Feature tracks on disk: the interface between the Python front end and the
C++ estimator (src/kosha/ExternalTracks.h reads this layout).

Little endian:
    char[8]  "KTRACKS1"
    uint32   number of cameras C
    uint32   reserved (0)
    per frame:
        int64  timestamp [ns]
        per camera (C times):
            uint32 number of observations N
            N times { uint64 track id, float32 u, float32 v }   pixels, raw image

One track id denotes one landmark in every camera and every frame.
"""

from __future__ import annotations

import struct
from typing import Iterator, List, Sequence, Tuple

import numpy as np

MAGIC = b"KTRACKS1"
OBS_DTYPE = np.dtype([("id", "<u8"), ("u", "<f4"), ("v", "<f4")])
assert OBS_DTYPE.itemsize == 16


class TrackWriter:
    def __init__(self, path: str, num_cams: int):
        self.num_cams = int(num_cams)
        self._f = open(path, "wb")
        self._f.write(MAGIC + struct.pack("<II", self.num_cams, 0))
        self._last_t = None
        self.num_frames = 0
        self.num_observations = 0

    def write(self, t_ns: int, ids: Sequence[np.ndarray], points: Sequence[np.ndarray]) -> None:
        """ids[c]: (N,) track ids, points[c]: (N,2) pixels, for every camera."""
        if len(ids) != self.num_cams or len(points) != self.num_cams:
            raise ValueError("one id / point array per camera is required")
        if self._last_t is not None and t_ns <= self._last_t:
            raise ValueError("frame timestamps must increase")
        self._last_t = int(t_ns)
        self._f.write(struct.pack("<q", int(t_ns)))
        for cam_ids, cam_pts in zip(ids, points):
            cam_ids = np.asarray(cam_ids)
            cam_pts = np.asarray(cam_pts, dtype=np.float64).reshape(-1, 2)
            if len(cam_ids) != len(cam_pts):
                raise ValueError("ids and points differ in length")
            if len(cam_ids) and (cam_ids.min() < 0 or len(np.unique(cam_ids)) != len(cam_ids)):
                raise ValueError("track ids must be non-negative and unique within a camera")
            obs = np.empty(len(cam_ids), dtype=OBS_DTYPE)
            obs["id"] = cam_ids
            obs["u"] = cam_pts[:, 0]
            obs["v"] = cam_pts[:, 1]
            self._f.write(struct.pack("<I", len(obs)))
            self._f.write(obs.tobytes())
            self.num_observations += len(obs)
        self.num_frames += 1

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def read_tracks(path: str) -> Iterator[Tuple[int, List[np.ndarray]]]:
    """Yield ``(timestamp_ns, [observations of cam0, cam1, ...])``; each entry
    is a structured array with the fields id, u, v."""
    with open(path, "rb") as f:
        head = f.read(16)
        if len(head) != 16 or head[:8] != MAGIC:
            raise ValueError(f"{path} is not a KTRACKS1 track file")
        num_cams = struct.unpack("<I", head[8:12])[0]
        while True:
            raw = f.read(8)
            if not raw:
                return
            if len(raw) != 8:
                raise ValueError(f"{path}: truncated frame header")
            t_ns = struct.unpack("<q", raw)[0]
            cams = []
            for _ in range(num_cams):
                raw = f.read(4)
                if len(raw) != 4:
                    raise ValueError(f"{path}: truncated frame")
                n = struct.unpack("<I", raw)[0]
                data = f.read(n * OBS_DTYPE.itemsize)
                if len(data) != n * OBS_DTYPE.itemsize:
                    raise ValueError(f"{path}: truncated frame")
                cams.append(np.frombuffer(data, dtype=OBS_DTYPE))
            yield t_ns, cams


def track_statistics(path: str) -> dict:
    """Length of the tracks in a file: how many frames a track id is seen in
    (in any camera), and how many ids are seen by more than one camera."""
    frames_of = {}
    cams_of = {}
    num_frames = 0
    for _, cams in read_tracks(path):
        num_frames += 1
        seen = np.unique(np.concatenate([c["id"] for c in cams])) if cams else np.zeros(0, np.uint64)
        for i in seen.tolist():
            frames_of[i] = frames_of.get(i, 0) + 1
        for c, obs in enumerate(cams):
            for i in obs["id"].tolist():
                cams_of[i] = cams_of.get(i, 0) | (1 << c)
    lengths = np.asarray(list(frames_of.values()), dtype=np.int64)
    multi = sum(1 for m in cams_of.values() if m & (m - 1))
    if lengths.size == 0:
        return {"frames": num_frames, "tracks": 0}
    return {
        "frames": num_frames,
        "tracks": int(lengths.size),
        "track_length_mean": float(lengths.mean()),
        "track_length_median": float(np.median(lengths)),
        "track_length_p90": float(np.percentile(lengths, 90)),
        "tracks_3_or_more_frames": int((lengths >= 3).sum()),
        "tracks_in_several_cameras": int(multi),
    }
