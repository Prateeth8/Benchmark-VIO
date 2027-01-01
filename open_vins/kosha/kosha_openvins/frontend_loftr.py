"""(kosha_openvio/frontend_loftr.py of openvio/kosha; here with the Hugging Face matcher only, eloftr_hf.py, and
used by disk_tracks.run_frontend for --frontend eloftr with verifier "none".)

Detector-free front end: Efficient LoFTR matches, tracks refined with
optical flow, outliers removed with OANet. This is kosha_vio/frontend_loftr.py
of Basalt-VIO-Kosha (version 4) with one change: ``SemiDenseConfig.verifier``
may be "none" (variant "Efficient LoFTR": no outlier rejection). The matcher
is the Hugging Face port as there, or optionally the authors' repository
(eloftr.py). It produces what the back end
consumes, like frontend.py: for every camera a map
``track id -> pixel position``.

Per frame, in cam0:

  1. Efficient LoFTR matches the previous image to the current one
     (eloftr.py): a few thousand matches on a grid of 8 px.
  2. A detector-free matcher has no keypoints that repeat over frames, so a
     track is a point that is carried along: every track moves by the median
     displacement of the matches around it (semidense.transfer_points).
  3. That position is good to about a pixel. Optical flow started from it
     gives the sub-pixel position on the same image patch as before
     (klt.track_points); the result must pass the forward-backward check and
     stay close to the prediction. Tracks with no matches around them are
     followed by plain optical flow for a few frames.
  4. OANet proposes the inliers among the tracks (oanet.py). The essential
     matrix fitted to its proposal decides with a threshold in pixels; on a
     frame where OANet keeps too few, MAGSAC++ decides instead (the number of
     such frames is reported).
  5. New tracks start on the strongest corner of every grid cell that has
     none.

Stereo: the cam1 positions come from dense stereo (rectification + SGBM,
stereo.py), which is sub-pixel. Matches on a grid of 8 px cannot give depth
for a baseline of 14 cm, where the disparity itself is a few pixels.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch

from .eloftr_hf import SemiDenseMatcher  # the Hugging Face port
from .frontend import FrameObservations, _hat
from .klt import track_points
from .semidense import (
    drop_duplicates,
    geometric_inliers,
    magsac_essential,
    new_track_corners,
    transfer_points,
)
from .stereo import StereoConfig, StereoDepth


@dataclass
class SemiDenseConfig:
    # Efficient LoFTR
    amp: bool = True  # mixed precision on CUDA (Hugging Face backend)
    positions: str = "auto"  # coarse / fine / auto (measured at start-up)

    # Track management
    grid_size: int = 40  # new tracks: at most one per empty cell of this size
    border: int = 8
    corner_quality: float = 0.01
    duplicate_px: float = 2.0  # two tracks this close are one landmark

    # Motion of a track from the matches around it
    transfer_radius_px: float = 24.0
    transfer_neighbours: int = 12
    transfer_min_support: int = 3

    # Sub-pixel refinement with optical flow
    refine: bool = True
    klt_window: int = 21
    klt_levels: int = 2  # the search starts at the prediction
    klt_fb_threshold_px: float = 0.7
    klt_max_deviation_px: float = 8.0  # from the prediction
    # tracks without matches around them: plain optical flow
    klt_fallback: bool = True
    klt_fallback_levels: int = 3
    klt_max_age: int = 10  # frames in a row on plain optical flow

    # Outlier rejection
    verifier: str = "oanet"  # oanet / magsac / none
    oanet_weights: Optional[str] = None
    oanet_logit_threshold: float = 0.0
    oanet_min_tracks: int = 30  # below this MAGSAC++ is used
    oanet_min_keep: float = 0.5  # fraction OANet must keep, else MAGSAC++
    inlier_px_threshold: float = 1.5
    magsac_confidence: float = 0.999
    magsac_max_iters: int = 500
    magsac_min_matches: int = 12
    sudden_motion_relax: float = 2.0

    # Loop candidates: matches on the coarse grid, so a wide threshold
    loop_px_threshold: float = 4.0


@dataclass
class _Tracks:
    pts: np.ndarray  # (N,2) float64
    ids: np.ndarray  # (N,) int64
    birth: np.ndarray  # (N,) int64 frame at which the track started
    klt_age: np.ndarray  # (N,) int64 frames in a row without matches around


class SemiDenseFrontend:
    def __init__(
        self,
        calib,
        cfg: Optional[SemiDenseConfig] = None,
        device=None,
        stereo_cfg: Optional[StereoConfig] = None,
        matcher: Optional[SemiDenseMatcher] = None,
        outlier_filter=None,
    ):
        """calib: object exposing ``num_cams``, ``T_i_c(cam)``,
        ``intrinsics(cam)``, ``resolution(cam)``, ``project(cam, points)`` and
        ``unproject(cam, px)`` (cameras.CameraRig). matcher and
        outlier_filter replace the networks (used by the tests)."""
        self.cfg = cfg or SemiDenseConfig()
        cfg = self.cfg
        if cfg.verifier not in ("oanet", "magsac", "none"):
            raise ValueError(f"unknown verifier {cfg.verifier!r}")
        self.calib = calib
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.num_cams = int(calib.num_cams)

        # loaded first: a missing weight file must stop the run at once
        self.oanet = outlier_filter
        if self.oanet is None and cfg.verifier == "oanet":
            from .oanet import OANetFilter

            self.oanet = OANetFilter(cfg.oanet_weights, self.device)
        self.matcher = matcher or SemiDenseMatcher(
            self.device, amp=cfg.amp, positions=cfg.positions, border=4
        )
        self._self_tested = False

        self.focal = [
            float(np.mean(np.asarray(calib.intrinsics(c))[:2])) for c in range(self.num_cams)
        ]

        # Essential matrix of the stereo rig: b0^T E b1 = 0.
        self.E_stereo = None
        self.stereo_cfg = stereo_cfg or StereoConfig()
        self.stereo_dense: Optional[StereoDepth] = None
        self.stereo_note = "single camera"
        if self.num_cams > 1:
            T_0_1 = np.linalg.inv(calib.T_i_c(0)) @ calib.T_i_c(1)
            t = T_0_1[:3, 3]
            self.E_stereo = _hat(t / np.linalg.norm(t)) @ T_0_1[:3, :3]
            try:
                self.stereo_dense = StereoDepth(
                    T_0_1,
                    self.focal[0],
                    tuple(int(v) for v in np.asarray(calib.resolution(0)).ravel()[:2]),
                    tuple(int(v) for v in np.asarray(calib.resolution(1)).ravel()[:2]),
                    calib.project,
                    calib.unproject,
                    self.stereo_cfg,
                )
                self.stereo_note = "SGBM, " + self.stereo_dense.describe()
            except (ValueError, TypeError) as exc:
                self.stereo_note = f"none (dense stereo is not available: {exc})"
                print(f"WARNING: no stereo depth: {exc}")

        self._prev: Optional[_Tracks] = None
        self._prev_image: Optional[torch.Tensor] = None  # cam0, on device
        self._prev_u8: Optional[np.ndarray] = None
        self._last_u8: Optional[np.ndarray] = None
        self._frame = 0
        self._next_id = 0
        self.timings = {"match": 0.0, "transfer": 0.0, "klt": 0.0, "verify": 0.0, "detect": 0.0}
        if self.stereo_dense is not None:
            self.timings["stereo_dense"] = 0.0
        # how the outlier rejection went, over the run
        self.verify_stats = {"oanet": 0, "magsac": 0, "kept_all": 0,
                             "oanet_proposed": 0.0, "oanet_kept": 0.0}

    def _now(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    @property
    def matcher_note(self) -> str:
        return self.matcher.describe()

    def verify_summary(self) -> str:
        s = self.verify_stats
        n = s["oanet"] + s["magsac"] + s["kept_all"]
        if n == 0:
            return "outlier rejection: no frames"
        if self.cfg.verifier == "none":
            return f"outlier rejection: none (all tracks kept on {n} frames)"
        if self.oanet is None:
            return (f"outlier rejection: MAGSAC++ on {s['magsac']} of {n} frames"
                    + (f", too few tracks for a model on {s['kept_all']}" if s["kept_all"] else ""))
        text = f"outlier rejection: OANet on {s['oanet']} of {n} frames"
        if s["oanet"]:
            text += (f" (it proposed {100.0 * s['oanet_proposed'] / s['oanet']:.0f} % of the tracks, "
                     f"{100.0 * s['oanet_kept'] / s['oanet']:.0f} % passed the epipolar test)")
        text += f", MAGSAC++ on {s['magsac']}"
        if s["kept_all"]:
            text += f", too few tracks for a model on {s['kept_all']}"
        return text

    # ------------------------------------------------------------ geometry --

    def _calibrated(self, cam_id: int, px: np.ndarray):
        """Pixels -> (x/z, y/z) and a validity mask."""
        b, valid = self.calib.unproject(cam_id, np.ascontiguousarray(px, dtype=np.float64))
        b = np.asarray(b, dtype=np.float64)
        valid = np.asarray(valid, dtype=bool) & (b[:, 2] > 1e-3)
        x = np.zeros((len(px), 2), dtype=np.float64)
        x[valid] = b[valid, :2] / b[valid, 2:3]
        return x, valid

    def _inliers(self, px_a: np.ndarray, px_b: np.ndarray, threshold_px: float,
                 strict: bool = False, use_oanet: bool = True) -> np.ndarray:
        """Matches of cam0 that agree with one epipolar geometry.

        Without a model (too few matches) all are kept for tracking, where the
        back end's robust loss deals with them; with ``strict`` none are kept
        (loop candidates need positive evidence)."""
        cfg = self.cfg
        n = len(px_a)
        xa, va = self._calibrated(0, px_a)
        xb, vb = self._calibrated(0, px_b)
        idx = np.nonzero(va & vb)[0]
        inliers = np.zeros(n, dtype=bool)
        if cfg.verifier == "none" and not strict:
            inliers[idx] = True
            self.verify_stats["kept_all"] += 1
            return inliers
        if idx.size < cfg.magsac_min_matches:
            inliers[idx] = not strict
            if not strict:
                self.verify_stats["kept_all"] += 1
            return inliers
        xa, xb = xa[idx], xb[idx]
        focal = self.focal[0]

        if use_oanet and self.oanet is not None and idx.size >= cfg.oanet_min_tracks:
            logits, _ = self.oanet(xa, xb)
            proposed = logits > cfg.oanet_logit_threshold
            E, inl = geometric_inliers(xa, xb, proposed, focal, threshold_px)
            if E is not None and inl.mean() >= cfg.oanet_min_keep:
                inliers[idx] = inl
                if not strict:
                    self.verify_stats["oanet"] += 1
                    self.verify_stats["oanet_proposed"] += float(proposed.mean())
                    self.verify_stats["oanet_kept"] += float(inl.mean())
                return inliers

        mask = magsac_essential(xa, xb, focal, threshold_px,
                                cfg.magsac_confidence, cfg.magsac_max_iters)
        if mask is None:
            inliers[idx] = not strict
            if not strict:
                self.verify_stats["kept_all"] += 1
            return inliers
        inliers[idx] = mask
        if not strict:
            self.verify_stats["magsac"] += 1
        return inliers

    def _stereo_inliers(self, px0, px1) -> np.ndarray:
        b0, v0 = self.calib.unproject(0, np.ascontiguousarray(px0))
        b1, v1 = self.calib.unproject(1, np.ascontiguousarray(px1))
        b0 = np.asarray(b0, dtype=np.float64)
        b1 = np.asarray(b1, dtype=np.float64)
        b0 /= np.maximum(np.linalg.norm(b0, axis=1, keepdims=True), 1e-12)
        b1 /= np.maximum(np.linalg.norm(b1, axis=1, keepdims=True), 1e-12)
        err = np.abs(np.einsum("ni,ij,nj->n", b0, self.E_stereo, b1))
        return np.asarray(v0, dtype=bool) & np.asarray(v1, dtype=bool) & (err < 0.005)

    @staticmethod
    def _to_u8(img: torch.Tensor) -> np.ndarray:
        """(1,1,H,W) image in [0,1] -> (H,W) uint8."""
        return (img[0, 0].clamp(0.0, 1.0) * 255.0).round().byte().cpu().numpy()

    # ------------------------------------------------------ loop candidates --

    def loop_features(self) -> Optional[dict]:
        """What is kept of a keyframe for the check of loop candidates: the
        preprocessed cam0 image (a detector-free matcher needs the pixels)."""
        if self._last_u8 is None:
            return None
        return {"image": self._last_u8}

    @torch.inference_mode()
    def verify_loop(self, feats_a: dict, feats_b: dict, threshold_px: Optional[float] = None):
        """Geometric check of a loop candidate between two cam0 images:
        Efficient LoFTR matches, then an essential matrix with MAGSAC++. The
        matches are on the coarse grid, hence the wide threshold.
        Returns (number of matches, number of inliers)."""
        thr = self.cfg.loop_px_threshold if threshold_px is None else threshold_px

        def to_tensor(f):
            return torch.from_numpy(f["image"].astype(np.float32) / 255.0).to(self.device)

        m = self.matcher.match([(to_tensor(feats_a), to_tensor(feats_b))])[0]
        if len(m.p0) == 0:
            return 0, 0
        inl = self._inliers(m.p0, m.p1, thr, strict=True, use_oanet=False)
        return int(len(m.p0)), int(inl.sum())

    # ---------------------------------------------------------------- frame --

    @torch.inference_mode()
    def process(self, images: Sequence[torch.Tensor], sudden_motion: bool = False) -> FrameObservations:
        """images: one preprocessed (1,1,H,W) image in [0,1] per camera."""
        cfg = self.cfg
        images = [img.to(self.device) for img in images]
        image0 = images[0]
        image0_u8 = self._to_u8(image0)

        if not self._self_tested:
            self._self_tested = True
            if hasattr(self.matcher, "self_test"):
                self.matcher.self_test(image0)
                print("matcher: " + self.matcher.describe())

        prev = self._prev
        n_prev = 0 if prev is None else len(prev.ids)
        num_matches = num_predicted = num_klt = 0
        pts = np.zeros((0, 2), dtype=np.float64)
        ids = birth = klt_age = np.zeros(0, dtype=np.int64)

        # --- temporal tracking in cam0 -----------------------------------
        if prev is not None and n_prev > 0:
            t0 = self._now()
            m = self.matcher.match([(self._prev_image, image0)])[0]
            self.timings["match"] += self._now() - t0
            num_matches = int(len(m.p0))

            t0 = time.perf_counter()
            pred, support = transfer_points(
                prev.pts, m.p0, m.p1, cfg.transfer_radius_px,
                cfg.transfer_neighbours, cfg.transfer_min_support,
            )
            self.timings["transfer"] += time.perf_counter() - t0
            has_pred = support > 0
            num_predicted = int(has_pred.sum())

            t0 = time.perf_counter()
            cur = np.zeros((n_prev, 2), dtype=np.float64)
            ok = np.zeros(n_prev, dtype=bool)
            from_flow = np.zeros(n_prev, dtype=bool)
            si = np.nonzero(has_pred)[0]
            if si.size > 0:
                if cfg.refine:
                    p, good = track_points(
                        self._prev_u8, image0_u8, prev.pts[si], cfg.klt_window,
                        cfg.klt_levels, cfg.klt_fb_threshold_px, float(cfg.border),
                        initial=pred[si], max_deviation_px=cfg.klt_max_deviation_px,
                    )
                    cur[si[good]], ok[si[good]] = p[good], True
                else:
                    h, w = image0_u8.shape
                    b = cfg.border
                    inside = ((pred[si, 0] >= b) & (pred[si, 0] <= w - 1 - b)
                              & (pred[si, 1] >= b) & (pred[si, 1] <= h - 1 - b))
                    cur[si[inside]], ok[si[inside]] = pred[si[inside]], True
            if cfg.klt_fallback:
                ri = np.nonzero(~has_pred & (prev.klt_age < cfg.klt_max_age))[0]
                if ri.size > 0:
                    p, good = track_points(
                        self._prev_u8, image0_u8, prev.pts[ri], cfg.klt_window,
                        cfg.klt_fallback_levels, cfg.klt_fb_threshold_px, float(cfg.border),
                    )
                    cur[ri[good]], ok[ri[good]] = p[good], True
                    from_flow[ri[good]] = True
            self.timings["klt"] += time.perf_counter() - t0

            oi = np.nonzero(ok)[0]
            if oi.size > 0:
                thr = cfg.inlier_px_threshold * (cfg.sudden_motion_relax if sudden_motion else 1.0)
                t0 = self._now()
                inl = self._inliers(prev.pts[oi], cur[oi], thr)
                self.timings["verify"] += self._now() - t0
                oi = oi[inl]
            if oi.size > 0:
                # two tracks on one point: the older one stays
                keep = drop_duplicates(cur[oi], prev.birth[oi], cfg.duplicate_px)
                oi = oi[keep]
            pts, ids, birth = cur[oi], prev.ids[oi], prev.birth[oi]
            klt_age = np.where(from_flow[oi], prev.klt_age[oi] + 1, 0)
            num_klt = int(from_flow[oi].sum())

        num_tracked = int(len(ids))
        track_age = float(np.median(self._frame - birth)) if num_tracked else float("nan")

        # --- start new tracks in empty grid cells -------------------------
        t0 = time.perf_counter()
        new_pts = new_track_corners(image0_u8, pts, cfg.grid_size, cfg.border, cfg.corner_quality)
        self.timings["detect"] += time.perf_counter() - t0
        num_new = int(len(new_pts))
        if num_new > 0:
            pts = np.concatenate([pts, new_pts])
            ids = np.concatenate([ids, np.arange(self._next_id, self._next_id + num_new)])
            birth = np.concatenate([birth, np.full(num_new, self._frame, dtype=np.int64)])
            klt_age = np.concatenate([klt_age, np.zeros(num_new, dtype=np.int64)])
            self._next_id += num_new

        active = _Tracks(pts=pts, ids=ids.astype(np.int64), birth=birth.astype(np.int64),
                         klt_age=klt_age.astype(np.int64))
        self._prev = active
        self._prev_image = image0
        self._prev_u8 = image0_u8
        self._last_u8 = image0_u8
        self._frame += 1

        obs = FrameObservations(
            ids=[active.ids.copy()],
            points=[active.pts.copy()],
            num_detected=num_matches,  # Efficient LoFTR matches of the frame pair
            num_tracked=num_tracked,
            num_matched=num_predicted,  # tracks with matches around them
            num_klt=num_klt,  # tracked by plain optical flow
            num_new=num_new,
            track_age=track_age,
        )

        # --- stereo: positions of the cam0 tracks in cam1 -----------------
        for cam in range(1, self.num_cams):
            ids_c = np.zeros(0, dtype=np.int64)
            pts_c = np.zeros((0, 2), dtype=np.float64)
            if cam == 1 and self.stereo_dense is not None and len(active.ids) > 0:
                t0 = time.perf_counter()
                self.stereo_dense.compute(image0_u8, self._to_u8(images[1]))
                found, p1, depth = self.stereo_dense.lookup(active.pts)
                fi = np.nonzero(found)[0]
                if fi.size > 0:
                    found[fi] = self._stereo_inliers(active.pts[fi], p1[fi])
                self.timings["stereo_dense"] += time.perf_counter() - t0
                if found.any():
                    obs.stereo_depth_m = float(np.median(depth[found]))
                ids_c = active.ids[found].copy()
                pts_c = p1[found].copy()
                obs.num_stereo = obs.num_stereo_dense = int(found.sum())
            obs.ids.append(ids_c)
            obs.points.append(pts_c)

        return obs
