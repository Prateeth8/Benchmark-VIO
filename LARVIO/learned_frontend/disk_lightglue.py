"""DISK keypoints, LightGlue matching and MAGSAC++ outlier rejection for one
camera. Port of the first ``LearnedFrontend`` of Basalt-VIO-Kosha
(kosha_vio/frontend.py) without its stereo part: LARVIO is monocular.

It replaces what LARVIO's ImageProcessor does (FAST corners, pyramidal
optical flow, ORB descriptor check, fundamental-matrix RANSAC) and produces,
per image, a map ``track id -> pixel position``:

  * the active tracks of the previous image are matched to the detections of
    the current image (LightGlue) and verified with an essential matrix
    estimated by MAGSAC++ on calibrated coordinates;
  * new tracks start only in grid cells without a tracked point, so the number
    of features stays bounded and evenly spread.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import cv2
import kornia.feature as KF
import numpy as np
import torch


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

    # LightGlue matcher
    lg_filter_threshold: float = 0.1
    lg_depth_confidence: float = 0.95
    lg_width_confidence: float = 0.99

    # MAGSAC++ (temporal verification)
    magsac_px_threshold: float = 1.5
    magsac_confidence: float = 0.999
    magsac_max_iters: int = 500  # bounds the worst case (low inlier ratio)
    magsac_min_matches: int = 12
    sudden_motion_relax: float = 2.0  # threshold multiplier on sudden motion


@dataclass
class PinholeCamera:
    """The LaMAria ASL images are undistorted to this model."""

    fx: float
    fy: float
    cx: float
    cy: float

    @property
    def focal(self) -> float:
        return 0.5 * (self.fx + self.fy)

    def normalize(self, px: np.ndarray) -> np.ndarray:
        """Pixels (N,2) -> calibrated coordinates (N,2) on the z = 1 plane."""
        px = np.asarray(px, dtype=np.float64).reshape(-1, 2)
        return np.stack(
            [(px[:, 0] - self.cx) / self.fx, (px[:, 1] - self.cy) / self.fy], axis=1
        )


@dataclass
class FrameTracks:
    ids: np.ndarray  # (N,) int64 track ids
    points: np.ndarray  # (N,2) float64 pixel positions
    num_detected: int = 0
    num_matched: int = 0  # LightGlue matches of the tracks, before MAGSAC++
    num_tracked: int = 0  # tracks continued from the previous image
    num_new: int = 0
    track_age: float = float("nan")  # median age [frames] of the tracked


@dataclass
class _ActiveTracks:
    kpts: torch.Tensor  # (N,2) on device
    desc: torch.Tensor  # (N,D) on device
    kpts_np: np.ndarray  # (N,2) float64
    ids: np.ndarray  # (N,) int64
    birth: np.ndarray  # (N,) int64 frame at which the track started


def _load_pretrained(build):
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


def to_gray_tensor(image, device) -> torch.Tensor:
    """uint8 / uint16 / float image (H,W) or (H,W,C) -> (1,1,H,W) in [0,1]."""
    a = np.asarray(image)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[:, :, 0]
    elif a.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if a.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        a = cv2.cvtColor(a, code)
    if a.dtype == np.uint16:
        scale = 65535.0
    elif np.issubdtype(a.dtype, np.integer):
        scale = 255.0
    else:
        scale = 1.0
    t = torch.from_numpy(a.astype(np.float32) / scale).to(device)
    return t[None, None]


class DiskLightGlueFrontend:
    def __init__(self, camera: PinholeCamera, cfg: Optional[FrontendConfig] = None, device=None):
        self.cfg = cfg or FrontendConfig()
        self.camera = camera
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.disk = _load_pretrained(
            lambda: KF.DISK.from_pretrained(self.cfg.disk_weights)
        )
        self.disk = self.disk.to(self.device).eval()
        self.matcher = (
            _load_pretrained(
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
        self._frame = 0
        self._next_id = 0
        # Wall time per stage [s], summed over all frames.
        self.timings = {"detect": 0.0, "match": 0.0, "magsac": 0.0}
        self.magsac_frames = 0  # frames on which MAGSAC++ estimated a model
        self.magsac_skipped = 0  # frames with too few matches for a model

    def _now(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)  # attribute GPU work correctly
        return time.perf_counter()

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

    def _magsac_inliers(self, px_a: np.ndarray, px_b: np.ndarray, threshold_px: float) -> np.ndarray:
        """Essential matrix with MAGSAC++ on calibrated coordinates.

        If no model can be estimated (too few matches), all matches are kept:
        the filter's chi-square gating deals with them."""
        cfg = self.cfg
        n = px_a.shape[0]
        if n < cfg.magsac_min_matches:
            self.magsac_skipped += 1
            return np.ones(n, dtype=bool)

        xa = np.ascontiguousarray(self.camera.normalize(px_a))
        xb = np.ascontiguousarray(self.camera.normalize(px_b))

        # same random samples on every run, so that results are repeatable
        cv2.setRNGSeed(0)
        try:
            E, mask = cv2.findEssentialMat(
                xa,
                xb,
                cameraMatrix=np.eye(3),
                method=cv2.USAC_MAGSAC,
                prob=cfg.magsac_confidence,
                threshold=threshold_px / self.camera.focal,
                maxIters=cfg.magsac_max_iters,
            )
        except cv2.error:
            E, mask = None, None
        if E is None or mask is None or len(mask) != n:
            self.magsac_skipped += 1
            return np.ones(n, dtype=bool)

        self.magsac_frames += 1
        return mask.ravel().astype(bool)

    # ---------------------------------------------------------------- frame --

    @torch.inference_mode()
    def process(self, image: torch.Tensor, sudden_motion: bool = False) -> FrameTracks:
        """image: preprocessed (1,1,H,W) image in [0,1]."""
        cfg = self.cfg
        image = image.to(self.device)
        h, w = image.shape[-2:]
        size = torch.tensor([[w, h]], device=self.device, dtype=torch.float32)

        t0 = self._now()
        k0, d0, s0 = self._detect(image)
        self.timings["detect"] += self._now() - t0
        k0_np = k0.detach().cpu().numpy().astype(np.float64)
        n0 = k0.shape[0]

        ids0 = np.full(n0, -1, dtype=np.int64)
        birth0 = np.full(n0, self._frame, dtype=np.int64)
        prev = self._prev

        # --- temporal tracking ---------------------------------------------
        num_tracked = num_matched = 0
        if prev is not None and len(prev.ids) > 0 and n0 > 0:
            t0 = self._now()
            m = self._match(prev.kpts, prev.desc, k0, d0, size)
            self.timings["match"] += self._now() - t0
            pi = np.nonzero(m >= 0)[0]
            ci = m[pi]
            num_matched = int(pi.size)

            if pi.size > 0:
                thr = cfg.magsac_px_threshold
                if sudden_motion:
                    thr *= cfg.sudden_motion_relax
                t0 = time.perf_counter()
                inl = self._magsac_inliers(prev.kpts_np[pi], k0_np[ci], thr)
                self.timings["magsac"] += time.perf_counter() - t0
                ids0[ci[inl]] = prev.ids[pi[inl]]
                birth0[ci[inl]] = prev.birth[pi[inl]]
                num_tracked = int(inl.sum())

        tracked = ids0 >= 0
        track_age = (
            float(np.median(self._frame - birth0[tracked])) if tracked.any() else float("nan")
        )

        # --- start new tracks in empty grid cells -------------------------
        cols = int(np.ceil(w / cfg.grid_size))
        cells = (k0_np[:, 1] // cfg.grid_size).astype(np.int64) * cols + (
            k0_np[:, 0] // cfg.grid_size
        ).astype(np.int64)
        occupied = np.unique(cells[tracked])

        cand = np.nonzero(~tracked)[0]
        num_new = 0
        if cand.size > 0:
            scores = s0.detach().cpu().numpy()
            cand = cand[np.argsort(-scores[cand], kind="stable")]
            # first occurrence per cell == best scoring candidate of that cell
            _, first = np.unique(cells[cand], return_index=True)
            best = cand[first]
            best = best[~np.isin(cells[best], occupied)]
            num_new = int(best.size)
            ids0[best] = np.arange(self._next_id, self._next_id + num_new)
            self._next_id += num_new

        keep = np.nonzero(ids0 >= 0)[0]
        keep_t = torch.from_numpy(keep).to(self.device)
        self._prev = _ActiveTracks(
            kpts=k0[keep_t],
            desc=d0[keep_t],
            kpts_np=k0_np[keep],
            ids=ids0[keep],
            birth=birth0[keep],
        )
        self._frame += 1

        return FrameTracks(
            ids=ids0[keep].copy(),
            points=k0_np[keep].copy(),
            num_detected=n0,
            num_matched=num_matched,
            num_tracked=num_tracked,
            num_new=num_new,
            track_age=track_age,
        )
