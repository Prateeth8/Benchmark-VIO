"""Learned visual front end for R-VIO: DISK keypoints, LightGlue matching and
MAGSAC++ outlier rejection, all on cam0 (R-VIO is monocular).

It replaces R-VIO's Tracker (Shi-Tomasi corners, KLT optical flow, 2-point
RANSAC with the gyroscope rotation) and produces what the filter consumes: for
every image a list ``track id -> pixel position``, where one id denotes one
landmark over consecutive images.

This is the temporal part of the first front end of Basalt-VIO-Kosha
(kosha_vio/frontend.py):
  * the active tracks of the previous image are matched to the detections of
    the current image (LightGlue) and verified with an essential matrix
    estimated by MAGSAC++ on calibrated coordinates;
  * new tracks are started only in grid cells without a tracked point, so the
    number of features stays bounded and evenly spread;
  * optionally (``klt_fallback``, off by default) the tracks LightGlue does
    not match are followed with optical flow and pass the same MAGSAC++ check.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import cv2
import kornia.feature as KF
import numpy as np
import torch

from .klt import merge_with_detections, track_points


@dataclass
class FrontendConfig:
    # DISK detector
    disk_weights: str = "depth"
    max_detections: int = 1024
    detection_window: int = 5
    score_threshold: float = 0.0
    border: int = 4  # discard detections closer than this to the image border
    amp: bool = True  # mixed precision for DISK on CUDA

    # Contrast-limited histogram equalization before the detector, with the
    # parameters of R-VIO's own Tracker.EnableEqualizer.
    clahe: bool = True
    clahe_clip_limit: float = 3.0
    clahe_grid: int = 5

    # Track management
    grid_size: int = 40  # new tracks: at most one per empty cell of this size
    max_tracks: int = 300  # tracks per image (Tracker.nFeatures of R-VIO)

    # Optical-flow continuation of the tracks LightGlue did not match
    klt_fallback: bool = False
    klt_max_age: int = 10  # frames in a row a track may live on optical flow
    klt_window: int = 21
    klt_levels: int = 3
    klt_fb_threshold_px: float = 0.7  # forward-backward check
    klt_snap_px: float = 1.5  # continue on a detection this close

    # LightGlue matcher
    lg_filter_threshold: float = 0.1
    lg_depth_confidence: float = 0.95
    lg_width_confidence: float = 0.99

    # MAGSAC++ (temporal verification)
    magsac_px_threshold: float = 1.5
    magsac_confidence: float = 0.999
    magsac_max_iters: int = 2000
    magsac_min_matches: int = 12
    sudden_motion_relax: float = 2.0  # threshold multiplier on sudden motion
    gyro_rate_thresh: float = 3.0  # rad/s: peak rate that counts as sudden motion


@dataclass
class FrameObservations:
    ids: np.ndarray  # (N,) int64 track ids
    points: np.ndarray  # (N,2) float64 pixel positions
    num_detected: int = 0
    num_matched: int = 0  # LightGlue matches of the tracks, before MAGSAC++
    num_tracked: int = 0  # tracks continued from the previous image
    num_klt: int = 0  # of the tracked: continued by optical flow
    num_new: int = 0
    track_age: float = float("nan")  # median age [frames] of the tracked
    magsac_ran: bool = False  # False: too few matches for a model, all kept
    sudden_motion: bool = False


@dataclass
class _ActiveTracks:
    kpts: torch.Tensor  # (N,2) on device
    desc: torch.Tensor  # (N,D) on device
    kpts_np: np.ndarray  # (N,2) float64
    ids: np.ndarray  # (N,) int64
    birth: np.ndarray  # (N,) int64 frame at which the track started
    klt_age: np.ndarray  # (N,) int64 frames since LightGlue last matched it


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


class LearnedFrontend:
    def __init__(self, calib, cfg: Optional[FrontendConfig] = None, device=None):
        """calib: object with ``fx``, ``fy`` and ``normalize(px) -> (N,2)``
        (kosha_rvio.calibration.Calibration)."""
        self.cfg = cfg or FrontendConfig()
        self.calib = calib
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

        # Mean focal length converts the pixel threshold to normalized units.
        self.focal = 0.5 * (float(calib.fx) + float(calib.fy))
        self._clahe = cv2.createCLAHE(
            clipLimit=float(self.cfg.clahe_clip_limit),
            tileGridSize=(int(self.cfg.clahe_grid), int(self.cfg.clahe_grid)),
        )

        self._prev: Optional[_ActiveTracks] = None
        self._prev_image: Optional[np.ndarray] = None  # uint8, as given to DISK
        self._frame = 0
        self._next_id = 0
        # Wall time per stage [s], summed over all frames.
        self.timings = {"detect": 0.0, "match": 0.0, "magsac": 0.0}
        if self.cfg.klt_fallback:
            self.timings["klt"] = 0.0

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

    def _magsac_inliers(self, px_a, px_b, threshold_px: float):
        """Essential matrix with MAGSAC++ on calibrated (normalized)
        coordinates. Returns (inlier mask, model was estimated).

        If no model can be estimated (too few matches), all matches are kept:
        the filter's Mahalanobis test deals with them."""
        cfg = self.cfg
        n = px_a.shape[0]
        if n < cfg.magsac_min_matches:
            return np.ones(n, dtype=bool), False

        xa = np.ascontiguousarray(self.calib.normalize(px_a))
        xb = np.ascontiguousarray(self.calib.normalize(px_b))

        # same random samples on every run, so that results are repeatable
        cv2.setRNGSeed(0)
        try:
            E, mask = cv2.findEssentialMat(
                xa,
                xb,
                cameraMatrix=np.eye(3),
                method=cv2.USAC_MAGSAC,
                prob=cfg.magsac_confidence,
                threshold=threshold_px / self.focal,
                maxIters=cfg.magsac_max_iters,
            )
        except cv2.error:
            E, mask = None, None
        if E is None or mask is None or len(mask) != n:
            return np.ones(n, dtype=bool), False
        return mask.ravel().astype(bool), True

    # ---------------------------------------------------------------- frame --

    @torch.inference_mode()
    def process(self, image_u8: np.ndarray, peak_gyro_rate: float = 0.0) -> FrameObservations:
        """image_u8: gray image (H,W) uint8. peak_gyro_rate: largest angular
        rate [rad/s] since the previous image (relaxes the MAGSAC++ threshold
        when the camera turns fast)."""
        cfg = self.cfg
        if cfg.clahe:
            image_u8 = self._clahe.apply(np.ascontiguousarray(image_u8))
        h, w = image_u8.shape[:2]
        image = torch.from_numpy(image_u8).to(self.device).float()[None, None] / 255.0
        size = torch.tensor([[w, h]], device=self.device, dtype=torch.float32)
        sudden_motion = peak_gyro_rate > cfg.gyro_rate_thresh

        t0 = self._now()
        k0, d0, s0 = self._detect(image)
        self.timings["detect"] += self._now() - t0
        k0_np = k0.detach().cpu().numpy().astype(np.float64)
        n0 = k0.shape[0]

        ids0 = np.full(n0, -1, dtype=np.int64)
        birth0 = np.full(n0, self._frame, dtype=np.int64)
        prev = self._prev

        # --- temporal tracking ---------------------------------------------
        num_tracked = num_matched = num_klt = 0
        magsac_ran = False
        # tracks continued at an optical-flow position (no detection there)
        flow_src = np.zeros(0, dtype=np.int64)  # index into prev
        flow_pts = np.zeros((0, 2), dtype=np.float64)
        if prev is not None and len(prev.ids) > 0:
            pi = ci = np.zeros(0, dtype=np.int64)
            if n0 > 0:
                t0 = self._now()
                m = self._match(prev.kpts, prev.desc, k0, d0, size)
                self.timings["match"] += self._now() - t0
                pi = np.nonzero(m >= 0)[0]
                ci = m[pi]
            num_matched = int(pi.size)

            # optical flow for the tracks LightGlue did not match
            ki = np.zeros(0, dtype=np.int64)
            kp = np.zeros((0, 2), dtype=np.float64)
            if cfg.klt_fallback and self._prev_image is not None:
                t0 = time.perf_counter()
                rest = np.setdiff1d(np.arange(len(prev.ids)), pi)
                rest = rest[prev.klt_age[rest] < cfg.klt_max_age]
                pts, ok = track_points(
                    self._prev_image, image_u8, prev.kpts_np[rest],
                    cfg.klt_window, cfg.klt_levels, cfg.klt_fb_threshold_px,
                    float(cfg.border),
                )
                ki, kp = rest[ok], pts[ok]
                self.timings["klt"] += time.perf_counter() - t0

            if pi.size + ki.size > 0:
                thr = cfg.magsac_px_threshold
                if sudden_motion:
                    thr *= cfg.sudden_motion_relax
                t0 = time.perf_counter()
                # one model for the matches and the optical-flow tracks
                inl, magsac_ran = self._magsac_inliers(
                    np.concatenate([prev.kpts_np[pi], prev.kpts_np[ki]]),
                    np.concatenate([k0_np[ci], kp]),
                    thr,
                )
                self.timings["magsac"] += time.perf_counter() - t0
                inl_m, inl_k = inl[: pi.size], inl[pi.size:]
                ids0[ci[inl_m]] = prev.ids[pi[inl_m]]
                birth0[ci[inl_m]] = prev.birth[pi[inl_m]]
                num_tracked = int(inl_m.sum())

                ki, kp = ki[inl_k], kp[inl_k]
                if ki.size > 0:
                    action, det = merge_with_detections(
                        kp, k0_np, ids0 >= 0, cfg.klt_snap_px
                    )
                    on_det = action == 1
                    ids0[det[on_det]] = prev.ids[ki[on_det]]
                    birth0[det[on_det]] = prev.birth[ki[on_det]]
                    free = action == 0
                    flow_src, flow_pts = ki[free], kp[free]
                    num_klt = int(on_det.sum() + free.sum())
                    num_tracked += num_klt

        tracked_birth = (
            np.concatenate([birth0[ids0 >= 0], prev.birth[flow_src]])
            if prev is not None else np.zeros(0, dtype=np.int64)
        )
        track_age = (
            float(np.median(self._frame - tracked_birth)) if tracked_birth.size else float("nan")
        )

        # --- start new tracks in empty grid cells ---------------------------
        cols = int(np.ceil(w / cfg.grid_size))

        def cell_of(px):
            return (px[:, 1] // cfg.grid_size).astype(np.int64) * cols + (
                px[:, 0] // cfg.grid_size
            ).astype(np.int64)

        cells = cell_of(k0_np)
        occupied = np.unique(np.concatenate([cells[ids0 >= 0], cell_of(flow_pts)]))

        cand = np.nonzero(ids0 < 0)[0]
        num_new = 0
        room = cfg.max_tracks - int((ids0 >= 0).sum()) - int(flow_src.size)
        if cand.size > 0 and room > 0:
            scores = s0.detach().cpu().numpy()
            cand = cand[np.argsort(-scores[cand], kind="stable")]
            # first occurrence per cell == best scoring candidate of that cell
            _, first = np.unique(cells[cand], return_index=True)
            best = cand[first]
            best = best[~np.isin(cells[best], occupied)]
            if best.size > room:
                # the strongest detections first
                best = best[np.argsort(-scores[best], kind="stable")[:room]]
            num_new = int(best.size)
            ids0[best] = np.arange(self._next_id, self._next_id + num_new)
            self._next_id += num_new

        keep = np.nonzero(ids0 >= 0)[0]
        keep_t = torch.from_numpy(keep).to(self.device)
        kpts, desc = k0[keep_t], d0[keep_t]
        kpts_np, ids, birth = k0_np[keep], ids0[keep], birth0[keep]
        klt_age = np.zeros(keep.size, dtype=np.int64)
        if flow_src.size > 0:
            # optical-flow tracks keep their last descriptor
            src_t = torch.from_numpy(flow_src).to(self.device)
            flow_t = torch.from_numpy(flow_pts.astype(np.float32)).to(self.device)
            kpts = torch.cat([kpts, flow_t.to(kpts.dtype)], dim=0)
            desc = torch.cat([desc, prev.desc[src_t].to(desc.dtype)], dim=0)
            kpts_np = np.concatenate([kpts_np, flow_pts])
            ids = np.concatenate([ids, prev.ids[flow_src]])
            birth = np.concatenate([birth, prev.birth[flow_src]])
            klt_age = np.concatenate([klt_age, prev.klt_age[flow_src] + 1])
        self._prev = _ActiveTracks(
            kpts=kpts, desc=desc, kpts_np=kpts_np, ids=ids, birth=birth, klt_age=klt_age
        )
        self._prev_image = image_u8 if cfg.klt_fallback else None
        self._frame += 1

        return FrameObservations(
            ids=ids.copy(),
            points=kpts_np.copy(),
            num_detected=n0,
            num_matched=num_matched,
            num_tracked=num_tracked,
            num_klt=num_klt,
            num_new=num_new,
            track_age=track_age,
            magsac_ran=magsac_ran,
            sudden_motion=sudden_motion,
        )
