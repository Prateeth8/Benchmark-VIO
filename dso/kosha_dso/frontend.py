"""Learned visual front end: DISK keypoints, LightGlue matching and MAGSAC++
outlier rejection (the front end of Basalt-VIO-Kosha versions 1-3, taken from
its kosha_vio/frontend.py).

It produces three things per frame:
  * for every camera a map ``track id -> pixel position``, where one id
    denotes one landmark across cameras and frames (for the GTSAM back end);
  * all DISK keypoints of cam0 (DSO places the points of a keyframe on them);
  * the camera motion since the previous frame, from the essential matrix
    that MAGSAC++ estimates (the start of DSO's image alignment).

Track management mirrors the original front end:
  * temporal: the active tracks of the previous cam0 frame are matched to the
    detections of the current cam0 frame (LightGlue) and verified with an
    essential matrix estimated by MAGSAC++ on calibrated bearings;
  * new tracks are started only in grid cells without a tracked point, so the
    number of landmarks stays bounded and evenly spread;
  * tracks LightGlue does not match are followed with optical flow from the
    previous image (klt.py) and verified by the same MAGSAC++ model, so that
    a track does not end just because its keypoint was not detected again;
  * stereo: the active cam0 tracks are matched to cam1 (LightGlue) and checked
    against the known epipolar geometry of the calibrated stereo rig. Tracks
    LightGlue does not match get their cam1 position from dense stereo
    (rectification + SGBM, see stereo.py) where the two views overlap. Every
    cam1 observation fixes the depth of its landmark through the baseline.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Sequence

import cv2
import kornia.feature as KF
import numpy as np
import torch

from .klt import merge_with_detections, track_points
from .stereo import StereoConfig, StereoDepth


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

    # Optical-flow continuation of the tracks LightGlue did not match
    klt_fallback: bool = True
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
    magsac_max_iters: int = 500  # bounds the worst case (low inlier ratio)
    magsac_min_matches: int = 12
    sudden_motion_relax: float = 2.0  # threshold multiplier on sudden motion

    # Stereo verification, |b0^T E b1| on unit bearings (as in Basalt)
    stereo_epipolar_threshold: float = 0.005


@dataclass
class FrameObservations:
    ids: List[np.ndarray]  # per camera: (N,) int64 track ids
    points: List[np.ndarray]  # per camera: (N,2) float64 pixel positions
    num_detected: int = 0
    num_tracked: int = 0  # tracks continued from the previous frame
    num_matched: int = 0  # LightGlue matches of the tracks, before MAGSAC++
    num_klt: int = 0  # of the tracked: continued by optical flow
    num_new: int = 0
    track_age: float = float("nan")  # median age [frames] of the tracked
    num_stereo: int = 0  # tracks with a cam1 observation
    num_stereo_lightglue: int = 0  # of those: matched by LightGlue
    num_stereo_dense: int = 0  # of those: added by dense stereo
    # median distance [px] between the two methods on tracks both found
    stereo_agree_px: float = float("nan")
    stereo_depth_m: float = float("nan")  # median depth of the dense matches
    # all DISK keypoints of cam0, (M,2) float64 pixels
    detections: Optional[np.ndarray] = None
    # motion of cam0 since the previous frame from the MAGSAC++ essential
    # matrix: x_cur ~ R x_prev + t (t has unit length), or None
    motion_R: Optional[np.ndarray] = None
    motion_t: Optional[np.ndarray] = None
    motion_inliers: int = 0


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


def _hat(v: np.ndarray) -> np.ndarray:
    return np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]]
    )


class LearnedFrontend:
    def __init__(
        self,
        calib,
        cfg: Optional[FrontendConfig] = None,
        device=None,
        stereo_cfg: Optional[StereoConfig] = None,
    ):
        """calib: object exposing ``num_cams``, ``T_i_c(cam)``,
        ``intrinsics(cam)``, ``resolution(cam)``, ``project(cam, points)`` and
        ``unproject(cam, px)`` (calibration.CameraRig)."""
        self.cfg = cfg or FrontendConfig()
        self.calib = calib
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.num_cams = int(calib.num_cams)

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
        self.focal = [
            float(np.mean(np.asarray(calib.intrinsics(c))[:2]))
            for c in range(self.num_cams)
        ]

        # Essential matrix of the stereo rig: b0^T E b1 = 0.
        self.E_stereo = None
        if self.num_cams > 1:
            T_0_1 = np.linalg.inv(calib.T_i_c(0)) @ calib.T_i_c(1)
            t = T_0_1[:3, 3]
            self.E_stereo = _hat(t / np.linalg.norm(t)) @ T_0_1[:3, :3]

        # Dense stereo for the tracks LightGlue does not match in cam1.
        self.stereo_cfg = stereo_cfg or StereoConfig()
        if self.stereo_cfg.mode not in ("lightglue", "sgbm", "both"):
            raise ValueError(f"unknown stereo mode {self.stereo_cfg.mode!r}")
        self.stereo_dense: Optional[StereoDepth] = None
        self.stereo_note = "single camera"
        if self.num_cams > 1:
            self.stereo_note = "LightGlue"
        if self.num_cams > 1 and self.stereo_cfg.mode != "lightglue":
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
                self.stereo_note = (
                    ("LightGlue + SGBM" if self.stereo_cfg.mode == "both" else "SGBM")
                    + ", " + self.stereo_dense.describe()
                )
            except (ValueError, TypeError) as exc:
                # e.g. cameras without a shared view, or a calibration without
                # image sizes: keep the sparse matches
                print(f"dense stereo is not available ({exc}); using LightGlue only")
        self._use_lightglue_stereo = self.stereo_dense is None or self.stereo_cfg.mode == "both"

        self._prev: Optional[_ActiveTracks] = None
        self._prev_image: Optional[np.ndarray] = None  # cam0, uint8
        self._frame = 0
        self._next_id = 0
        # all cam0 detections of the last frame: (keypoints, descriptors, size)
        self._last_feats = None
        # (R, t, inliers) of the last essential matrix, see FrameObservations
        self._last_motion = None
        # Wall time per stage [s], summed over all frames.
        self.timings = {"detect": 0.0, "temporal_match": 0.0, "magsac": 0.0,
                        "stereo_match": 0.0}
        if self.cfg.klt_fallback:
            self.timings["klt"] = 0.0
        if self.stereo_dense is not None:
            self.timings["stereo_dense"] = 0.0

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

    def _match(self, k0, d0, k1, d1, size0, size1) -> np.ndarray:
        """LightGlue. Returns for each keypoint of image 0 the index of its
        match in image 1, or -1."""
        if k0.shape[0] == 0 or k1.shape[0] == 0:
            return np.full(k0.shape[0], -1, dtype=np.int64)
        out = self.matcher(
            {
                "image0": {
                    "keypoints": k0[None],
                    "descriptors": d0[None],
                    "image_size": size0,
                },
                "image1": {
                    "keypoints": k1[None],
                    "descriptors": d1[None],
                    "image_size": size1,
                },
            }
        )
        return out["matches0"][0].detach().cpu().numpy().astype(np.int64)

    def _bearings(self, cam_id: int, px: np.ndarray):
        b, valid = self.calib.unproject(cam_id, np.ascontiguousarray(px))
        b = np.asarray(b, dtype=np.float64)
        valid = np.asarray(valid, dtype=bool)
        norm = np.linalg.norm(b, axis=1)
        valid &= norm > 1e-9
        b[valid] /= norm[valid, None]
        return b, valid

    def _magsac_inliers(
        self, px_a, px_b, threshold_px: float, strict: bool = False,
        want_motion: bool = False,
    ) -> np.ndarray:
        """Verification in cam0: essential matrix with MAGSAC++ on calibrated
        (undistorted, normalized) coordinates.

        If no model can be estimated (too few matches), all matches are kept
        for tracking, where the back end's robust loss deals with them. With
        ``strict`` none are kept (loop candidates need positive evidence)."""
        cfg = self.cfg
        n = px_a.shape[0]

        ba, va = self._bearings(0, px_a)
        bb, vb = self._bearings(0, px_b)
        ok = va & vb & (ba[:, 2] > 1e-3) & (bb[:, 2] > 1e-3)
        idx = np.nonzero(ok)[0]

        inliers = np.zeros(n, dtype=bool)
        if idx.size < cfg.magsac_min_matches:
            # too few points for a reliable model
            inliers[idx] = not strict
            return inliers

        xa = np.ascontiguousarray(ba[idx, :2] / ba[idx, 2:3])
        xb = np.ascontiguousarray(bb[idx, :2] / bb[idx, 2:3])

        # same random samples on every run, so that results are repeatable
        cv2.setRNGSeed(0)
        try:
            E, mask = cv2.findEssentialMat(
                xa,
                xb,
                cameraMatrix=np.eye(3),
                method=cv2.USAC_MAGSAC,
                prob=cfg.magsac_confidence,
                threshold=threshold_px / self.focal[0],
                maxIters=cfg.magsac_max_iters,
            )
        except cv2.error:
            E, mask = None, None
        if E is None or mask is None or len(mask) != idx.size:
            inliers[idx] = not strict
            return inliers

        inliers[idx] = mask.ravel().astype(bool)
        if want_motion:
            self._last_motion = self._motion_from_essential(E, xa, xb, mask)
        return inliers

    @staticmethod
    def _motion_from_essential(E, xa, xb, mask):
        """Rotation and unit translation with x_b ~ R x_a + t, chosen among the
        four decompositions by the points in front of both cameras."""
        E = np.asarray(E, dtype=np.float64)
        if E.ndim != 2 or E.shape[1] != 3 or E.shape[0] < 3:
            return None
        m = np.ascontiguousarray(mask, dtype=np.uint8).reshape(-1, 1).copy()
        if int(m.sum()) < 8:
            return None
        try:
            n, R, t, _ = cv2.recoverPose(E[:3], xa, xb, np.eye(3), mask=m)
        except cv2.error:
            return None
        t = np.asarray(t, dtype=np.float64).reshape(3)
        norm = float(np.linalg.norm(t))
        if n < 8 or not np.isfinite(R).all() or not np.isfinite(norm) or norm < 1e-9:
            return None
        return np.asarray(R, dtype=np.float64), t / norm, int(n)

    def _stereo_inliers(self, px0, px1) -> np.ndarray:
        b0, v0 = self._bearings(0, px0)
        b1, v1 = self._bearings(1, px1)
        err = np.abs(np.einsum("ni,ij,nj->n", b0, self.E_stereo, b1))
        return v0 & v1 & (err < self.cfg.stereo_epipolar_threshold)

    @staticmethod
    def _to_u8(img: torch.Tensor) -> np.ndarray:
        """(1,1,H,W) image in [0,1] -> (H,W) uint8."""
        return (img[0, 0].clamp(0.0, 1.0) * 255.0).round().byte().cpu().numpy()

    def _dense_stereo(self, image0_u8: np.ndarray, image1: torch.Tensor, px0: np.ndarray):
        """cam1 positions of the cam0 pixels `px0` from dense stereo, checked
        against the epipolar geometry like the LightGlue matches."""
        self.stereo_dense.compute(image0_u8, self._to_u8(image1))
        found, p1, depth = self.stereo_dense.lookup(px0)
        idx = np.nonzero(found)[0]
        if idx.size > 0:
            found[idx] = self._stereo_inliers(px0[idx], p1[idx])
        return found, p1, depth

    # ------------------------------------------------------ loop candidates --

    def loop_features(self) -> Optional[dict]:
        """All cam0 detections of the last processed frame, in a compact form
        that can be kept for every keyframe (about 270 kB for 1024 points)."""
        if self._last_feats is None:
            return None
        k, d, size = self._last_feats
        return {
            "kpts": k.detach().cpu().numpy().astype(np.float32),
            "desc": d.detach().cpu().numpy().astype(np.float16),
            "size": (int(size[0]), int(size[1])),  # width, height
        }

    @torch.inference_mode()
    def verify_loop(self, feats_a: dict, feats_b: dict, threshold_px: float = 2.0):
        """Geometric check of a loop candidate between two cam0 images:
        LightGlue matches, then an essential matrix with MAGSAC++.
        Returns (number of matches, number of inliers)."""

        def to_device(f):
            k = torch.from_numpy(f["kpts"].astype(np.float32)).to(self.device)
            d = torch.from_numpy(f["desc"].astype(np.float32)).to(self.device)
            size = torch.tensor([list(f["size"])], device=self.device, dtype=torch.float32)
            return k, d, size

        ka, da, sa = to_device(feats_a)
        kb, db, sb = to_device(feats_b)
        m = self._match(ka, da, kb, db, sa, sb)
        ai = np.nonzero(m >= 0)[0]
        if ai.size == 0:
            return 0, 0
        inl = self._magsac_inliers(
            feats_a["kpts"][ai].astype(np.float64),
            feats_b["kpts"][m[ai]].astype(np.float64),
            threshold_px,
            strict=True,
        )
        return int(ai.size), int(inl.sum())

    def track_features(self) -> Optional[dict]:
        """The active tracks of the last processed frame with their
        descriptors and ids. Kept for every keyframe: a loop closure matches
        them to the keypoints of a later frame, and the ids lead to the 3D
        landmarks (about 80 kB for 300 tracks)."""
        if self._prev is None or len(self._prev.ids) == 0:
            return None
        a = self._prev
        return {
            "track_kpts": a.kpts_np.astype(np.float32),
            "track_desc": a.desc.detach().cpu().numpy().astype(np.float16),
            "track_ids": a.ids.copy(),
        }

    @torch.inference_mode()
    def match_tracks_to_keypoints(self, tracks: dict, feats: dict, threshold_px: float = 2.0):
        """LightGlue matches of the stored tracks of one frame (track_features)
        to all keypoints of another (loop_features), verified with a MAGSAC++
        essential matrix. Returns (number of matches, index arrays into the
        tracks and into the keypoints of the inliers)."""
        size = torch.tensor([list(feats["size"])], device=self.device, dtype=torch.float32)
        ka = torch.from_numpy(tracks["track_kpts"].astype(np.float32)).to(self.device)
        da = torch.from_numpy(tracks["track_desc"].astype(np.float32)).to(self.device)
        kb = torch.from_numpy(feats["kpts"].astype(np.float32)).to(self.device)
        db = torch.from_numpy(feats["desc"].astype(np.float32)).to(self.device)
        m = self._match(ka, da, kb, db, size, size)
        ai = np.nonzero(m >= 0)[0]
        empty = np.zeros(0, dtype=np.int64)
        if ai.size == 0:
            return 0, empty, empty
        bi = m[ai]
        inl = self._magsac_inliers(
            tracks["track_kpts"][ai].astype(np.float64),
            feats["kpts"][bi].astype(np.float64),
            threshold_px,
            strict=True,
        )
        return int(ai.size), ai[inl], bi[inl]

    # ---------------------------------------------------------------- frame --

    @torch.inference_mode()
    def process(
        self, images: Sequence[torch.Tensor], sudden_motion: bool = False
    ) -> FrameObservations:
        """images: one preprocessed (1,1,H,W) image in [0,1] per camera. The
        cameras may have different resolutions."""
        cfg = self.cfg
        images = [img.to(self.device) for img in images]
        sizes = [
            torch.tensor(
                [[img.shape[-1], img.shape[-2]]],
                device=self.device,
                dtype=torch.float32,
            )
            for img in images
        ]
        w = images[0].shape[-1]

        t0 = self._now()
        # cam1 keypoints are only needed for the LightGlue stereo matches
        n_detect = 2 if self._use_lightglue_stereo else 1
        feats = [self._detect(img) for img in images[:n_detect]]
        self.timings["detect"] += self._now() - t0
        k0, d0, s0 = feats[0]
        self._last_feats = (k0, d0, (images[0].shape[-1], images[0].shape[-2]))
        k0_np = k0.detach().cpu().numpy().astype(np.float64)
        n0 = k0.shape[0]

        ids0 = np.full(n0, -1, dtype=np.int64)
        birth0 = np.full(n0, self._frame, dtype=np.int64)
        prev = self._prev
        self._last_motion = None
        # needed for optical flow (next frame) and for dense stereo
        need_u8 = cfg.klt_fallback or self.stereo_dense is not None
        image0_u8 = self._to_u8(images[0]) if need_u8 else None

        # --- temporal tracking in cam0 -----------------------------------
        num_tracked = num_matched = num_klt = 0
        # tracks continued at an optical-flow position (no detection there)
        flow_src = np.zeros(0, dtype=np.int64)  # index into prev
        flow_pts = np.zeros((0, 2), dtype=np.float64)
        if prev is not None and len(prev.ids) > 0:
            pi = ci = np.zeros(0, dtype=np.int64)
            if n0 > 0:
                t0 = self._now()
                m = self._match(prev.kpts, prev.desc, k0, d0, sizes[0], sizes[0])
                self.timings["temporal_match"] += self._now() - t0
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
                    self._prev_image, image0_u8, prev.kpts_np[rest],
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
                inl = self._magsac_inliers(
                    np.concatenate([prev.kpts_np[pi], prev.kpts_np[ki]]),
                    np.concatenate([k0_np[ci], kp]),
                    thr,
                    want_motion=True,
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

        tracked_birth = np.concatenate([birth0[ids0 >= 0], prev.birth[flow_src]]) \
            if prev is not None else np.zeros(0, dtype=np.int64)
        track_age = (
            float(np.median(self._frame - tracked_birth)) if tracked_birth.size else float("nan")
        )

        # --- start new tracks in empty grid cells -------------------------
        cols = int(np.ceil(w / cfg.grid_size))

        def cell_of(px):
            return (px[:, 1] // cfg.grid_size).astype(np.int64) * cols + (
                px[:, 0] // cfg.grid_size
            ).astype(np.int64)

        cells = cell_of(k0_np)
        occupied = np.unique(np.concatenate([cells[ids0 >= 0], cell_of(flow_pts)]))

        cand = np.nonzero(ids0 < 0)[0]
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
        active = _ActiveTracks(
            kpts=kpts, desc=desc, kpts_np=kpts_np, ids=ids, birth=birth, klt_age=klt_age
        )
        self._prev = active
        self._prev_image = image0_u8
        self._frame += 1

        obs = FrameObservations(
            ids=[active.ids.copy()],
            points=[active.kpts_np.copy()],
            num_detected=n0,
            num_tracked=num_tracked,
            num_matched=num_matched,
            num_klt=num_klt,
            num_new=num_new,
            track_age=track_age,
            detections=k0_np,
        )
        if self._last_motion is not None:
            obs.motion_R, obs.motion_t, obs.motion_inliers = self._last_motion

        # --- stereo: positions of the cam0 tracks in cam1 -----------------
        for cam in range(1, self.num_cams):
            ids_c = np.zeros(0, dtype=np.int64)
            pts_c = np.zeros((0, 2), dtype=np.float64)
            if cam == 1 and len(active.ids) > 0:
                n = len(active.ids)
                have = np.zeros(n, dtype=bool)
                px1 = np.zeros((n, 2), dtype=np.float64)

                if self._use_lightglue_stereo:
                    k1, d1, _ = feats[1]
                    k1_np = k1.detach().cpu().numpy().astype(np.float64)
                    t0 = self._now()
                    m = self._match(
                        active.kpts, active.desc, k1, d1, sizes[0], sizes[1]
                    )
                    self.timings["stereo_match"] += self._now() - t0
                    ai = np.nonzero(m >= 0)[0]
                    bi = m[ai]
                    if ai.size > 0:
                        inl = self._stereo_inliers(active.kpts_np[ai], k1_np[bi])
                        have[ai[inl]] = True
                        px1[ai[inl]] = k1_np[bi[inl]]
                obs.num_stereo_lightglue = int(have.sum())

                if self.stereo_dense is not None:
                    t0 = time.perf_counter()
                    found, p1, depth = self._dense_stereo(
                        image0_u8, images[1], active.kpts_np
                    )
                    self.timings["stereo_dense"] += time.perf_counter() - t0
                    if found.any():
                        obs.stereo_depth_m = float(np.median(depth[found]))
                    both = found & have
                    if both.any():
                        obs.stereo_agree_px = float(
                            np.median(np.linalg.norm(p1[both] - px1[both], axis=1))
                        )
                    add = found & ~have  # LightGlue positions are kept
                    px1[add] = p1[add]
                    have |= add
                    obs.num_stereo_dense = int(add.sum())

                ids_c = active.ids[have].copy()
                pts_c = px1[have].copy()
                obs.num_stereo = int(have.sum())
            obs.ids.append(ids_c)
            obs.points.append(pts_c)

        return obs
