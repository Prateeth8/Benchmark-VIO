"""ASL-format stereo + IMU dataset reader.

Works for EuRoC (``mav0/cam0``, ``mav0/cam1``, ``mav0/imu0``) and for the
LaMAria ASL folders (``aria/cam0``, ``aria/cam1``, ``aria/imu0``). IMU rows are
``timestamp [ns], gyro xyz [rad/s], accel xyz [m/s^2]`` in both.

Copy of kosha_vio/dataset.py of Basalt-VIO-Kosha."""

from __future__ import annotations

import csv
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Tuple

import cv2
import numpy as np


def _read_image_csv(cam_dir: Path) -> Dict[int, Path]:
    """``timestamp [ns], filename`` rows; header lines are skipped."""
    out: Dict[int, Path] = {}
    with open(cam_dir / "data.csv", newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            stamp = row[0].strip()
            if not stamp.isdigit():
                continue  # header (with or without '#')
            name = row[1].strip() if len(row) > 1 and row[1].strip() else f"{stamp}.png"
            out[int(stamp)] = cam_dir / "data" / name
    return out


def _read_imu_csv(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Timestamps [ns] (N,) int64 and the six value columns (N,6).

    Timestamps are parsed as integers: float64 cannot hold ns precision.
    """
    stamps: List[int] = []
    values: List[List[float]] = []
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if len(row) < 7 or not row[0].strip().isdigit():
                continue  # header or incomplete line
            stamps.append(int(row[0]))
            values.append([float(v) for v in row[1:7]])
    if not stamps:
        raise ValueError(f"no IMU samples found in {path}")
    t = np.asarray(stamps, dtype=np.int64)
    v = np.asarray(values, dtype=np.float64)
    order = np.argsort(t, kind="stable")
    t, v = t[order], v[order]
    keep = np.concatenate(([True], np.diff(t) > 0))  # drop duplicated stamps
    return t[keep], v[keep]


class EurocDataset:
    def __init__(self, path: str):
        root = Path(path)
        if not (root / "cam0").is_dir():
            # mav0/ (EuRoC), aria/ (LaMAria) or one level deeper
            hits = sorted(root.glob("*/cam0")) or sorted(root.glob("*/*/cam0"))
            if not hits:
                raise FileNotFoundError(f"no cam0 folder under {root}")
            root = hits[0].parent
        self.root = root

        cam0 = _read_image_csv(root / "cam0")
        cam1_dir = root / "cam1"
        self.stereo = cam1_dir.is_dir()
        cam1 = _read_image_csv(cam1_dir) if self.stereo else {}

        stamps = sorted(set(cam0) & set(cam1)) if self.stereo else sorted(cam0)
        if not stamps:
            raise ValueError(f"no (common) image timestamps in {root}/cam0, cam1")
        self.image_t_ns = np.asarray(stamps, dtype=np.int64)
        self._paths: List[Tuple[Path, ...]] = [
            (cam0[t], cam1[t]) if self.stereo else (cam0[t],) for t in stamps
        ]

        # timestamp [ns], w_x, w_y, w_z [rad/s], a_x, a_y, a_z [m/s^2]
        imu_csv = root / "imu0" / "data.csv"
        self.imu_t_ns, values = _read_imu_csv(imu_csv)
        self.gyro = np.ascontiguousarray(values[:, 0:3])
        self.accel = np.ascontiguousarray(values[:, 3:6])

    def __len__(self) -> int:
        return len(self._paths)

    def load_images(self, index: int) -> List[np.ndarray]:
        images = []
        for p in self._paths[index]:
            img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if img is None:
                raise FileNotFoundError(f"could not read image {p}")
            images.append(img)
        return images

    def iter_images(
        self, indices: Iterable[int], workers: int = 16, lookahead: int = 48
    ) -> Iterator[Tuple[int, List[np.ndarray]]]:
        """Yield ``(index, images)`` in the given order while background
        threads read ahead.

        Reading image files one by one from a network volume costs a round
        trip per file; reading many at once hides that latency. Memory use is
        bounded by `lookahead` frames.
        """
        indices = list(indices)
        if workers <= 1:
            for i in indices:
                yield i, self.load_images(i)
            return

        pool = ThreadPoolExecutor(max_workers=workers)
        pending = deque()
        todo = iter(indices)

        def fill() -> None:
            while len(pending) < lookahead:
                i = next(todo, None)
                if i is None:
                    return
                pending.append((i, pool.submit(self.load_images, i)))

        try:
            fill()
            while pending:
                i, future = pending.popleft()
                images = future.result()
                fill()
                yield i, images
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def frames(self) -> Iterator[Tuple[int, List[np.ndarray]]]:
        for i, images in self.iter_images(range(len(self))):
            yield int(self.image_t_ns[i]), images
