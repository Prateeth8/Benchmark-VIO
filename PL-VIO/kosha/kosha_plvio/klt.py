"""PL-VIO's own point tracker, for the baseline runs (``--frontend klt``).

A port of ``feature_tracker/src/feature_tracker.cpp`` with the same OpenCV
calls and the settings of PL-VIO's EuRoC configuration: CLAHE, pyramidal KLT
optical flow (21x21 window, 3 levels) from the previous image, RANSAC
fundamental matrix (1 px at the virtual focal length 460), longest tracks
first with a minimum distance of 30 px, Shi-Tomasi corners to fill up to 150.

It has the interface of :class:`kosha_plvio.frontend.LearnedFrontend`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .calibration import Calibration
from .tracks import PointObservations

VIRTUAL_FOCAL = 460.0  # FOCAL_LENGTH of the feature tracker


@dataclass
class KltConfig:
    max_cnt: int = 150
    min_dist: int = 30
    f_threshold: float = 1.0
    equalize: bool = True
    quality_level: float = 0.1


class KltFrontend:
    name = "KLT + RANSAC fundamental matrix (PL-VIO's feature_tracker)"

    def __init__(self, calib: Calibration, cfg: Optional[KltConfig] = None):
        self.cfg = cfg or KltConfig()
        self.calib = calib
        self.clahe = cv2.createCLAHE(3.0, (8, 8))
        self._img: Optional[np.ndarray] = None
        self._pts = np.zeros((0, 2), dtype=np.float32)
        self._ids = np.zeros(0, dtype=np.int64)
        self._cnt = np.zeros(0, dtype=np.int64)
        self._next_id = 0

    def _reject_with_f(self, prev: np.ndarray, cur: np.ndarray) -> np.ndarray:
        if len(cur) < 8:
            return np.ones(len(cur), dtype=bool)
        w, h = self.calib.size
        centre = np.array([w / 2.0, h / 2.0])
        a = (VIRTUAL_FOCAL * self.calib.normalized(prev) + centre).astype(np.float32)
        b = (VIRTUAL_FOCAL * self.calib.normalized(cur) + centre).astype(np.float32)
        _, status = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, self.cfg.f_threshold, 0.99)
        if status is None:
            return np.ones(len(cur), dtype=bool)
        return status.ravel().astype(bool)

    def process(self, gray: np.ndarray) -> PointObservations:
        cfg = self.cfg
        img = self.clahe.apply(gray) if cfg.equalize else gray
        h, w = img.shape[:2]
        num_matched = num_tracked = 0

        pts, ids, cnt = self._pts, self._ids, self._cnt
        if self._img is not None and len(pts) > 0:
            nxt, status, _ = cv2.calcOpticalFlowPyrLK(
                self._img, img, pts.reshape(-1, 1, 2), None, winSize=(21, 21), maxLevel=3
            )
            nxt = nxt.reshape(-1, 2)
            xi, yi = np.rint(nxt[:, 0]), np.rint(nxt[:, 1])
            ok = status.ravel().astype(bool) & (xi >= 1) & (xi < w - 1) & (yi >= 1) & (yi < h - 1)
            num_matched = int(ok.sum())
            prev, nxt, ids, cnt = pts[ok], nxt[ok], ids[ok], cnt[ok]
            inl = self._reject_with_f(prev, nxt)
            pts, ids, cnt = nxt[inl], ids[inl], cnt[inl] + 1
            num_tracked = int(len(pts))
        else:
            pts = np.zeros((0, 2), dtype=np.float32)
            ids = np.zeros(0, dtype=np.int64)
            cnt = np.zeros(0, dtype=np.int64)

        # setMask(): longest tracks first, one per disc of radius min_dist
        mask = np.full((h, w), 255, dtype=np.uint8)
        keep = []
        for i in np.argsort(-cnt, kind="stable"):
            x, y = int(round(float(pts[i, 0]))), int(round(float(pts[i, 1])))
            if mask[y, x] == 255:
                keep.append(i)
                cv2.circle(mask, (x, y), cfg.min_dist, 0, -1)
        keep = np.asarray(keep, dtype=np.int64)
        pts, ids, cnt = pts[keep], ids[keep], cnt[keep]

        num_new = 0
        room = cfg.max_cnt - len(pts)
        if room > 0:
            corners = cv2.goodFeaturesToTrack(img, room, cfg.quality_level, cfg.min_dist, mask=mask)
            if corners is not None:
                corners = corners.reshape(-1, 2).astype(np.float32)
                num_new = len(corners)
                pts = np.concatenate([pts.astype(np.float32), corners])
                ids = np.concatenate([ids, np.arange(self._next_id, self._next_id + num_new)])
                cnt = np.concatenate([cnt, np.ones(num_new, dtype=np.int64)])
                self._next_id += num_new

        self._img, self._pts, self._ids, self._cnt = img, pts.astype(np.float32), ids, cnt
        return PointObservations(
            ids=ids.astype(np.int64).copy(),
            points=pts.astype(np.float64).copy(),
            ages=cnt.copy(),
            num_detected=num_new,
            num_matched=num_matched,
            num_tracked=num_tracked,
            num_new=num_new,
            magsac_used=False,
        )
