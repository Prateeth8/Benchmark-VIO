"""Learned point front ends for PL-VIO with a detector: keypoints, LightGlue
matching and a robust essential matrix (SupeRANSAC, or MAGSAC++).

    Algorithm 1   XFeat  + LighterGlue  -> SupeRANSAC      (--frontend xfeat)
    Algorithm 2   ALIKED + LightGlue    -> SupeRANSAC      (--frontend aliked)
    earlier       DISK   + LightGlue    -> MAGSAC++        (--frontend disk --ransac magsac)

It replaces PL-VIO's ``feature_tracker`` node (Shi-Tomasi corners, KLT optical
flow, RANSAC fundamental matrix) and produces what that node publishes: for
every image a set of ``track id -> point``, where one id denotes one landmark
across frames. Everything after it is PL-VIO.

Track management (as in ``kosha_vio/frontend.py`` of Basalt-VIO-Kosha, without
its stereo part: PL-VIO is monocular):
  * temporal: the active tracks of the previous image are matched to the
    detections of the current image and verified with the essential matrix;
  * new tracks are started only in grid cells without a tracked point (best
    detector score per cell), so the landmarks stay bounded and evenly spread.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

from .backends import make_backend
from .calibration import Calibration
from .ransac import RansacConfig, verify_matches
from .tracks import PointObservations, start_tracks_in_empty_cells


@dataclass
class FrontendConfig:
    detector: str = "xfeat"  # xfeat, aliked or disk
    max_detections: int = 1024

    # Track management
    grid_size: int = 40  # new tracks: at most one per empty cell of this size
    max_tracks: int = 300  # no new tracks beyond this many per image (0: no limit)

    # Robust essential matrix
    ransac: RansacConfig = field(default_factory=RansacConfig)


@dataclass
class _ActiveTracks:
    kpts: torch.Tensor  # (N,2) on device
    desc: torch.Tensor  # (N,D) on device
    kpts_np: np.ndarray  # (N,2) float64
    ids: np.ndarray  # (N,) int64
    ages: np.ndarray  # (N,) int64


class LearnedFrontend:
    def __init__(self, calib: Calibration, cfg: Optional[FrontendConfig] = None, device=None):
        self.cfg = cfg or FrontendConfig()
        self.calib = calib
        self.backend = make_backend(self.cfg.detector, device, self.cfg.max_detections)
        self.device = self.backend.device
        estimator = "SupeRANSAC" if self.cfg.ransac.method == "superansac" else "MAGSAC++"
        self.name = f"{self.backend.name} + {estimator}"
        self._prev: Optional[_ActiveTracks] = None
        self._next_id = 0

    @torch.inference_mode()
    def process(self, gray: np.ndarray) -> PointObservations:
        """gray: (H,W) uint8 image of cam0."""
        cfg = self.cfg
        image = torch.from_numpy(gray.astype(np.float32) / 255.0)[None, None].to(self.device)
        h, w = gray.shape[:2]

        k0, d0, s0 = self.backend.detect(image)
        k0_np = k0.detach().cpu().numpy().astype(np.float64)
        n0 = k0.shape[0]

        ids0 = np.full(n0, -1, dtype=np.int64)
        ages0 = np.zeros(n0, dtype=np.int64)

        # --- temporal tracking ---------------------------------------------
        num_matched = num_tracked = 0
        verified = False
        if self._prev is not None and n0 > 0 and len(self._prev.ids) > 0:
            m, score = self.backend.match(self._prev.kpts, self._prev.desc, k0, d0, (w, h))
            pi = np.nonzero(m >= 0)[0]
            ci = m[pi]
            # one track per detection: keep the most confident match
            if ci.size > 0:
                order = np.argsort(-score[pi], kind="stable")
                _, first = np.unique(ci[order], return_index=True)
                sel = order[np.sort(first)]
                pi, ci = pi[sel], ci[sel]
            num_matched = int(pi.size)
            if pi.size > 0:
                inl, verified = verify_matches(
                    self._prev.kpts_np[pi], k0_np[ci], self.calib.camera_matrix, (w, h),
                    cfg.ransac, score[pi])
                ids0[ci[inl]] = self._prev.ids[pi[inl]]
                ages0[ci[inl]] = self._prev.ages[pi[inl]]
                num_tracked = int(inl.sum())

        # --- start new tracks in empty grid cells ---------------------------
        max_new = None if cfg.max_tracks <= 0 else cfg.max_tracks - num_tracked
        new = start_tracks_in_empty_cells(
            k0_np, s0.detach().cpu().numpy(), ids0 >= 0, w, cfg.grid_size, max_new)
        ids0[new] = np.arange(self._next_id, self._next_id + new.size)
        self._next_id += int(new.size)

        keep = np.nonzero(ids0 >= 0)[0]
        keep_t = torch.from_numpy(keep).to(self.device)
        active = _ActiveTracks(
            kpts=k0[keep_t],
            desc=d0[keep_t],
            kpts_np=k0_np[keep],
            ids=ids0[keep],
            ages=ages0[keep] + 1,
        )
        self._prev = active

        return PointObservations(
            ids=active.ids.copy(),
            points=active.kpts_np.copy(),
            ages=active.ages.copy(),
            num_detected=n0,
            num_matched=num_matched,
            num_tracked=num_tracked,
            num_new=int(new.size),
            magsac_used=verified,
        )
