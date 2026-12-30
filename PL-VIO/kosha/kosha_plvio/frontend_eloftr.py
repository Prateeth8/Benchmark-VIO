"""Detector-free point front end for PL-VIO: Efficient LoFTR matches between
consecutive images, a robust essential matrix (SupeRANSAC), and tracks built
from the verified matches.

    Algorithm 3   Efficient LoFTR -> SupeRANSAC            (--frontend eloftr)

Efficient LoFTR gives matches between two images, not keypoints that persist,
so the tracks are kept here. Per image:

1. Efficient LoFTR matches the previous image to the current one
   (``eloftr.py``, the wrapper of Basalt-VIO-Kosha with its start-up self
   test). When the self test finds the positions exact only on the coarse grid
   of 8 px, the position in the current image is refined with optical flow
   started from the match (a 15 px window around a point that is already
   within a few pixels).
2. The essential matrix on these matches keeps the inliers.
3. Every active track takes the motion of the nearest inlier match (within
   `match_radius` px of its previous position) as the start of an optical-flow
   refinement of its own position, and continues if the result stays within
   `max_flow_correction` px of that start. A track without a match nearby ends.
4. New tracks start at the current positions of inlier matches in grid cells
   without a tracked point (highest match confidence per cell).

The class has the interface of :class:`kosha_plvio.frontend.LearnedFrontend`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
import torch

from .calibration import Calibration
from .eloftr import SemiDenseMatcher
from .ransac import RansacConfig, verify_matches
from .tracks import PointObservations, start_tracks_in_empty_cells


@dataclass
class EloftrConfig:
    positions: str = "auto"  # auto (decided by the self test), coarse or fine
    amp: bool = True
    border: int = 4

    # Track management
    grid_size: int = 40
    max_tracks: int = 300
    match_radius: float = 6.0  # px: a track follows a match that starts this close
    max_flow_correction: float = 4.0  # px: optical flow may move a start by this much
    lk_window: int = 15
    lk_levels: int = 2

    # Robust essential matrix
    ransac: RansacConfig = field(default_factory=RansacConfig)


def refine_with_flow(prev: np.ndarray, cur: np.ndarray, p_prev: np.ndarray, p_start: np.ndarray,
                     window: int, levels: int, max_correction: float, border: int):
    """Optical flow (pyramidal Lucas-Kanade) from `p_prev` in `prev` to `cur`,
    started at `p_start`. Returns (positions (N,2) float64, ok (N,))."""
    n = len(p_prev)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=bool)
    a = np.ascontiguousarray(p_prev, dtype=np.float32).reshape(-1, 1, 2)
    b = np.ascontiguousarray(p_start, dtype=np.float32).reshape(-1, 1, 2).copy()
    out, status, _ = cv2.calcOpticalFlowPyrLK(
        prev, cur, a, b, winSize=(window, window), maxLevel=levels,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    out = out.reshape(-1, 2).astype(np.float64)
    h, w = cur.shape[:2]
    ok = status.reshape(-1).astype(bool)
    ok &= np.linalg.norm(out - np.asarray(p_start, dtype=np.float64), axis=1) <= max_correction
    ok &= (out[:, 0] >= border) & (out[:, 0] <= w - 1 - border)
    ok &= (out[:, 1] >= border) & (out[:, 1] <= h - 1 - border)
    return out, ok


def nearest_match(points: np.ndarray, match_starts: np.ndarray, radius: float):
    """For every point the index of the nearest row of `match_starts` and
    whether it lies within `radius`."""
    if len(points) == 0 or len(match_starts) == 0:
        return np.zeros(len(points), dtype=np.int64), np.zeros(len(points), dtype=bool)
    d2 = ((points[:, None, :] - match_starts[None, :, :]) ** 2).sum(axis=2)
    j = np.argmin(d2, axis=1)
    return j, d2[np.arange(len(points)), j] <= radius * radius


class EloftrFrontend:
    def __init__(self, calib: Calibration, cfg: Optional[EloftrConfig] = None, device=None):
        self.cfg = cfg or EloftrConfig()
        self.calib = calib
        self.matcher = SemiDenseMatcher(
            device=device, amp=self.cfg.amp, positions=self.cfg.positions, border=self.cfg.border)
        self.device = self.matcher.device
        self._estimator = "SupeRANSAC" if self.cfg.ransac.method == "superansac" else "MAGSAC++"
        self.name = f"Efficient LoFTR + {self._estimator}"
        self._tested = False
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_tensor: Optional[torch.Tensor] = None
        self._pts = np.zeros((0, 2), dtype=np.float64)
        self._ids = np.zeros(0, dtype=np.int64)
        self._ages = np.zeros(0, dtype=np.int64)
        self._next_id = 0

    def _tensor(self, gray: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(gray.astype(np.float32) / 255.0)[None, None].to(self.device)

    def process(self, gray: np.ndarray) -> PointObservations:
        """gray: (H,W) uint8 image of cam0."""
        cfg = self.cfg
        h, w = gray.shape[:2]
        image = self._tensor(gray)
        if not self._tested:
            # measures on this image whether the fine positions can be used
            self.matcher.self_test(image)
            self.name = f"{self.matcher.describe()} + {self._estimator}"
            print("matcher: " + self.matcher.describe(), flush=True)
            self._tested = True

        num_detected = num_matched = num_tracked = num_new = 0
        verified = False
        if self._prev_gray is None:
            # first image: nothing to match; the tracks start with the second
            self._prev_gray, self._prev_tensor = gray, image
            return PointObservations(self._ids.copy(), self._pts.copy(), self._ages.copy())

        m = self.matcher.match([(self._prev_tensor, image)])[0]
        p0, p1, score = m.p0, m.p1, m.score
        num_detected = len(p0)
        if self.matcher.positions != "fine" and len(p0) > 0:
            p1, ok = refine_with_flow(self._prev_gray, gray, p0, p1, cfg.lk_window, cfg.lk_levels,
                                      8.0, cfg.border)
            p0, p1, score = p0[ok], p1[ok], score[ok]
        num_matched = len(p0)

        if len(p0) > 0:
            inl, verified = verify_matches(p0, p1, self.calib.camera_matrix, (w, h), cfg.ransac, score)
            p0, p1, score = p0[inl], p1[inl], score[inl]

        # --- continue the active tracks ----------------------------------------
        pts = np.zeros((0, 2), dtype=np.float64)
        ids = np.zeros(0, dtype=np.int64)
        ages = np.zeros(0, dtype=np.int64)
        if len(self._ids) > 0 and len(p0) > 0:
            j, near = nearest_match(self._pts, p0, cfg.match_radius)
            start = self._pts + (p1[j] - p0[j])  # motion of the nearest match
            new_pos, ok = refine_with_flow(self._prev_gray, gray, self._pts, start, cfg.lk_window,
                                           cfg.lk_levels, cfg.max_flow_correction, cfg.border)
            keep = near & ok
            pts, ids, ages = new_pos[keep], self._ids[keep], self._ages[keep] + 1
            num_tracked = int(keep.sum())

        # --- new tracks from matches in empty grid cells -------------------------
        if len(p1) > 0:
            cand = np.concatenate([pts, p1]) if len(pts) else p1
            cand_scores = np.concatenate([np.zeros(len(pts)), score])
            tracked = np.concatenate([np.ones(len(pts), dtype=bool), np.zeros(len(p1), dtype=bool)])
            max_new = None if cfg.max_tracks <= 0 else cfg.max_tracks - num_tracked
            new = start_tracks_in_empty_cells(cand, cand_scores, tracked, w, cfg.grid_size, max_new)
            num_new = int(new.size)
            if num_new:
                pts = np.concatenate([pts, cand[new]])
                ids = np.concatenate([ids, np.arange(self._next_id, self._next_id + num_new)])
                ages = np.concatenate([ages, np.ones(num_new, dtype=np.int64)])
                self._next_id += num_new

        self._pts, self._ids, self._ages = pts, ids.astype(np.int64), ages.astype(np.int64)
        self._prev_gray, self._prev_tensor = gray, image
        return PointObservations(
            ids=self._ids.copy(), points=self._pts.copy(), ages=self._ages.copy(),
            num_detected=num_detected, num_matched=num_matched, num_tracked=num_tracked,
            num_new=num_new, magsac_used=verified)
