"""Learned point front end for PL-VIO: DISK keypoints, LightGlue matching and
MAGSAC++ outlier rejection.

It is the first front end of Basalt-VIO-Kosha (``kosha_vio/frontend.py`` of
the commit "Add Kosha VIO") without its stereo part, because PL-VIO is
monocular. It replaces PL-VIO's ``feature_tracker`` node (Shi-Tomasi corners,
KLT optical flow, RANSAC fundamental matrix) and produces what that node
publishes: for every image a set of ``track id -> point``, where one id
denotes one landmark across frames.

Track management:
  * temporal: the active tracks of the previous image are matched to the
    detections of the current image (LightGlue) and verified with an essential
    matrix estimated by MAGSAC++ (pixel positions and the camera matrix);
  * new tracks are started only in grid cells without a tracked point (best
    DISK score per cell), so the landmarks stay bounded and evenly spread.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import kornia.feature as KF
import numpy as np
import torch

from .calibration import Calibration
from .tracks import PointObservations, magsac_inliers, start_tracks_in_empty_cells


@dataclass
class FrontendConfig:
    # DISK detector
    disk_weights: str = "depth"
    max_detections: int = 1024
    detection_window: int = 5
    score_threshold: float = 0.0
    border: int = 4  # discard detections closer than this to the image border
    amp: bool = True  # mixed precision for DISK on CUDA

    # Track management
    grid_size: int = 40  # new tracks: at most one per empty cell of this size
    max_tracks: int = 300  # no new tracks beyond this many per image (0: no limit)

    # LightGlue matcher
    lg_filter_threshold: float = 0.1
    lg_depth_confidence: float = 0.95
    lg_width_confidence: float = 0.99

    # MAGSAC++ (temporal verification)
    magsac_px_threshold: float = 1.5
    magsac_confidence: float = 0.999
    magsac_max_iters: int = 2000
    magsac_min_matches: int = 12


@dataclass
class _ActiveTracks:
    kpts: torch.Tensor  # (N,2) on device
    desc: torch.Tensor  # (N,D) on device
    kpts_np: np.ndarray  # (N,2) float64
    ids: np.ndarray  # (N,) int64
    ages: np.ndarray  # (N,) int64


def load_pretrained(build):
    """Build a kornia model with pretrained weights.

    The official DISK checkpoint is stored in PyTorch's pre-1.6 format, which
    newer PyTorch refuses to read with ``weights_only=True`` (what recent
    kornia versions request). If the normal load fails, retry with a full
    unpickle. The files come from the kornia / DISK authors' own repositories.
    """
    try:
        return build()
    except Exception as first_error:  # kornia wraps the unpickling error
        if "weights_only" not in str(first_error):
            raise
        original = torch.load

        def legacy_load(*args, **kwargs):
            kwargs["weights_only"] = False
            return original(*args, **kwargs)

        torch.load = legacy_load
        try:
            return build()
        finally:
            torch.load = original


class LearnedFrontend:
    name = "DISK + LightGlue + MAGSAC++"

    def __init__(self, calib: Calibration, cfg: Optional[FrontendConfig] = None, device=None):
        self.cfg = cfg or FrontendConfig()
        self.calib = calib
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.disk = load_pretrained(lambda: KF.DISK.from_pretrained(self.cfg.disk_weights))
        self.disk = self.disk.to(self.device).eval()
        self.matcher = (
            load_pretrained(
                lambda: KF.LightGlue(
                    "disk",
                    filter_threshold=self.cfg.lg_filter_threshold,
                    depth_confidence=self.cfg.lg_depth_confidence,
                    width_confidence=self.cfg.lg_width_confidence,
                )
            )
            .to(self.device)
            .eval()
        )
        self._prev: Optional[_ActiveTracks] = None
        self._next_id = 0

    # ------------------------------------------------------------ detection --

    def _detect(self, image: torch.Tensor):
        """image (1,1,H,W) -> keypoints (N,2), descriptors (N,D), scores (N,)."""
        cfg = self.cfg
        h, w = image.shape[-2:]
        rgb = image.repeat(1, 3, 1, 1)

        use_amp = cfg.amp and self.device.type == "cuda"
        with torch.autocast(device_type=self.device.type, enabled=use_amp):
            f = self.disk(
                rgb,
                n=cfg.max_detections,
                window_size=cfg.detection_window,
                score_threshold=cfg.score_threshold,
                pad_if_not_divisible=True,
            )[0]

        k = f.keypoints.float()
        d = f.descriptors.float()
        s = f.detection_scores.float()
        b = cfg.border
        keep = (
            (k[:, 0] >= b)
            & (k[:, 0] <= w - 1 - b)
            & (k[:, 1] >= b)
            & (k[:, 1] <= h - 1 - b)
        )
        return k[keep], d[keep], s[keep]

    # ------------------------------------------------------------- matching --

    def _match(self, k0, d0, k1, d1, size) -> np.ndarray:
        """LightGlue. Returns for each keypoint of image 0 the index of its
        match in image 1, or -1."""
        if k0.shape[0] == 0 or k1.shape[0] == 0:
            return np.full(k0.shape[0], -1, dtype=np.int64)
        out = self.matcher(
            {
                "image0": {"keypoints": k0[None], "descriptors": d0[None], "image_size": size},
                "image1": {"keypoints": k1[None], "descriptors": d1[None], "image_size": size},
            }
        )
        return out["matches0"][0].detach().cpu().numpy().astype(np.int64)

    # ---------------------------------------------------------------- frame --

    @torch.inference_mode()
    def process(self, gray: np.ndarray) -> PointObservations:
        """gray: (H,W) uint8 image of cam0."""
        cfg = self.cfg
        image = torch.from_numpy(gray.astype(np.float32) / 255.0)[None, None].to(self.device)
        h, w = gray.shape[:2]
        size = torch.tensor([[w, h]], device=self.device, dtype=torch.float32)

        k0, d0, s0 = self._detect(image)
        k0_np = k0.detach().cpu().numpy().astype(np.float64)
        n0 = k0.shape[0]

        ids0 = np.full(n0, -1, dtype=np.int64)
        ages0 = np.zeros(n0, dtype=np.int64)

        # --- temporal tracking ---------------------------------------------
        num_matched = num_tracked = 0
        magsac_used = False
        if self._prev is not None and n0 > 0 and len(self._prev.ids) > 0:
            m = self._match(self._prev.kpts, self._prev.desc, k0, d0, size)
            pi = np.nonzero(m >= 0)[0]
            ci = m[pi]
            num_matched = int(pi.size)
            if pi.size > 0:
                inl, magsac_used = magsac_inliers(
                    self._prev.kpts_np[pi],
                    k0_np[ci],
                    self.calib.camera_matrix,
                    cfg.magsac_px_threshold,
                    cfg.magsac_confidence,
                    cfg.magsac_max_iters,
                    cfg.magsac_min_matches,
                )
                ids0[ci[inl]] = self._prev.ids[pi[inl]]
                ages0[ci[inl]] = self._prev.ages[pi[inl]]
                num_tracked = int(inl.sum())

        # --- start new tracks in empty grid cells ---------------------------
        max_new = None if cfg.max_tracks <= 0 else cfg.max_tracks - num_tracked
        new = start_tracks_in_empty_cells(
            k0_np, s0.detach().cpu().numpy(), ids0 >= 0, w, cfg.grid_size, max_new
        )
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
            magsac_used=magsac_used,
        )
