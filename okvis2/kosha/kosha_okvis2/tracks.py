"""Track ids and the tracks file read by OKVIS2 (okvis/ExternalTracks.hpp).

A track is one scene point followed over frames and over the two cameras.
Every keypoint first gets an id of its own or the id of the keypoint it was
matched to. Two tracks turn out to be the same point when

  * a track that was lost is found again a few frames later, or
  * a cam0 keypoint and a cam1 keypoint that already have ids are matched.

They are then joined (union-find), unless that would put the same track twice
into one image: OKVIS2 associates keypoints by id, so an id must be unique per
image.

Only numpy is used here.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

MAGIC = b"KOSHATRK"
VERSION = 1


class TrackTable:
    """Union-find over track ids that remembers in which frames of which
    camera a track was seen, as a short list of frame intervals."""

    def __init__(self, num_cams: int):
        self.num_cams = int(num_cams)
        self._parent: List[int] = []
        # per id (meaningful for roots only), per camera: [[first, last], ...]
        self._seen: List[List[List[List[int]]]] = []
        self.num_joined = 0
        self.num_refused = 0

    def __len__(self) -> int:
        return len(self._parent)

    def new(self, count: int) -> np.ndarray:
        """`count` new track ids."""
        start = len(self._parent)
        self._parent.extend(range(start, start + count))
        self._seen.extend([[] for _ in range(self.num_cams)] for _ in range(count))
        return np.arange(start, start + count, dtype=np.int64)

    def find(self, i: int) -> int:
        parent = self._parent
        root = i
        while parent[root] != root:
            root = parent[root]
        while parent[i] != root:  # path compression
            parent[i], i = root, parent[i]
        return root

    def observe(self, i: int, cam: int, frame: int) -> None:
        """Track `i` has a keypoint in image (frame, cam). Frames must be
        reported in increasing order."""
        spans = self._seen[self.find(i)][cam]
        if spans and spans[-1][1] >= frame - 1:
            spans[-1][1] = max(spans[-1][1], frame)
        else:
            spans.append([frame, frame])

    def seen_in(self, i: int, cam: int, frame: int) -> bool:
        spans = self._seen[self.find(i)][cam]
        return bool(spans) and spans[-1][0] <= frame <= spans[-1][1]

    @staticmethod
    def _overlap(a: List[List[int]], b: List[List[int]]) -> bool:
        return any(x[0] <= y[1] and y[0] <= x[1] for x in a for y in b)

    def join(self, i: int, j: int) -> bool:
        """Make `i` and `j` one track. Refused (False) if both were seen in
        the same image. True also if they already are one track."""
        a, b = self.find(i), self.find(j)
        if a == b:
            return True
        sa, sb = self._seen[a], self._seen[b]
        if any(self._overlap(sa[c], sb[c]) for c in range(self.num_cams)):
            self.num_refused += 1
            return False
        if a > b:  # keep the older id
            a, b, sa, sb = b, a, sb, sa
        self._parent[b] = a
        for c in range(self.num_cams):
            sa[c] = sorted(sa[c] + sb[c])
        self._seen[b] = []
        self.num_joined += 1
        return True

    def roots(self) -> np.ndarray:
        """Final id of every id."""
        return np.fromiter((self.find(i) for i in range(len(self._parent))),
                           dtype=np.int64, count=len(self._parent))


class TrackStore:
    """Keypoints and (provisional) ids of all frames, kept until the ids are
    final."""

    def __init__(self, num_cams: int):
        self.num_cams = int(num_cams)
        self.t_ns: List[int] = []
        self.points: List[List[np.ndarray]] = []  # [frame][cam] (N,2) float32
        self.ids: List[List[np.ndarray]] = []  # [frame][cam] (N,) int64

    def __len__(self) -> int:
        return len(self.t_ns)

    def add(self, t_ns: int, points: Sequence[np.ndarray], ids: Sequence[np.ndarray]) -> None:
        if len(points) != self.num_cams or len(ids) != self.num_cams:
            raise ValueError("one keypoint array and one id array per camera are needed")
        self.t_ns.append(int(t_ns))
        self.points.append([np.ascontiguousarray(p, dtype=np.float32).reshape(-1, 2) for p in points])
        self.ids.append([np.ascontiguousarray(i, dtype=np.int64).reshape(-1) for i in ids])

    def finalize(self, table: TrackTable) -> Dict[str, float]:
        """Replace every id by the final id of its track. Returns statistics
        of the tracks (length in frames, share seen by both cameras)."""
        roots = table.roots()
        first = np.full(len(roots), -1, dtype=np.int64)
        last = np.full(len(roots), -1, dtype=np.int64)
        cams = np.zeros(len(roots), dtype=np.int64)  # bit per camera
        num_obs = 0
        duplicates = 0
        for f in range(len(self.t_ns)):
            for c in range(self.num_cams):
                ids = roots[self.ids[f][c]] if len(self.ids[f][c]) else self.ids[f][c]
                # an id must be unique per image (guaranteed by TrackTable.join;
                # checked here because OKVIS2 relies on it)
                uniq, index = np.unique(ids, return_index=True)
                if len(uniq) != len(ids):
                    duplicates += len(ids) - len(uniq)
                    keep = np.sort(index)
                    ids = ids[keep]
                    self.points[f][c] = self.points[f][c][keep]
                self.ids[f][c] = ids
                num_obs += len(ids)
                new = first[ids] < 0
                first[ids[new]] = f
                last[ids] = f
                cams[ids] |= 1 << c
        used = first >= 0
        length = (last - first + 1)[used]
        both = cams[used] == (1 << self.num_cams) - 1
        return {
            "frames": len(self.t_ns),
            "tracks": int(used.sum()),
            "observations": int(num_obs),
            "duplicates_removed": int(duplicates),
            "track_length_mean": float(length.mean()) if length.size else 0.0,
            "track_length_median": float(np.median(length)) if length.size else 0.0,
            "tracks_over_10_frames": int((length > 10).sum()),
            "tracks_in_all_cameras": int(both.sum()) if self.num_cams > 1 else 0,
            "ids_joined": int(table.num_joined),
            "joins_refused": int(table.num_refused),
        }

    def write(self, path: str, keypoint_size: float = 8.0) -> None:
        """Write the tracks file. Call finalize() first."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tmp = str(path) + ".part"
        with open(tmp, "wb") as f:
            f.write(MAGIC)
            f.write(struct.pack("<IIQfI", VERSION, self.num_cams, len(self.t_ns),
                                float(keypoint_size), 0))
            for t, points, ids in zip(self.t_ns, self.points, self.ids):
                f.write(struct.pack("<q", t))
                for p, i in zip(points, ids):
                    f.write(struct.pack("<I", len(i)))
                    f.write(p.astype("<f4").tobytes())
                    f.write(i.astype("<i8").tobytes())
        Path(tmp).replace(path)


def read_tracks(path: str) -> Tuple[np.ndarray, List[List[np.ndarray]], List[List[np.ndarray]], float]:
    """Read a tracks file: (timestamps [ns], points[frame][cam] (N,2),
    ids[frame][cam] (N,), keypoint size)."""
    data = Path(path).read_bytes()
    if data[:8] != MAGIC:
        raise ValueError(f"{path} is not a tracks file")
    version, num_cams, num_frames, size, _ = struct.unpack_from("<IIQfI", data, 8)
    if version != VERSION:
        raise ValueError(f"{path}: version {version} is not supported")
    pos = 8 + struct.calcsize("<IIQfI")
    t_ns, points, ids = [], [], []
    for _ in range(num_frames):
        (t,) = struct.unpack_from("<q", data, pos)
        pos += 8
        fp, fi = [], []
        for _ in range(num_cams):
            (n,) = struct.unpack_from("<I", data, pos)
            pos += 4
            fp.append(np.frombuffer(data, dtype="<f4", count=2 * n, offset=pos).reshape(n, 2))
            pos += 8 * n
            fi.append(np.frombuffer(data, dtype="<i8", count=n, offset=pos))
            pos += 8 * n
        t_ns.append(t)
        points.append(fp)
        ids.append(fi)
    return np.asarray(t_ns, dtype=np.int64), points, ids, float(size)
