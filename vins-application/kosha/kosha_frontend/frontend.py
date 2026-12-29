"""Learned visual front end: DISK keypoints, LightGlue matching and MAGSAC++
outlier rejection. This is the first front end of Basalt-VIO-Kosha
(kosha_vio/frontend.py at commit 0e388fa, with the later fixes for loading the
DISK checkpoint, repeatable MAGSAC++ samples and its iteration cap). It
produces for every camera a map ``track id -> pixel position``, where one id
denotes one landmark across cameras and frames.

Added here: the relative camera motion of each image pair, recovered from the
MAGSAC++ essential matrix (``FrameObservations.rel_*``). Estimators without
point features (direct methods) use it; the tracks do not depend on it.

Track management mirrors the original front end:
  * temporal: the active tracks of the previous cam0 frame are matched to the
    detections of the current cam0 frame (LightGlue) and verified with an
    essential matrix estimated by MAGSAC++ on calibrated bearings;
  * new tracks are started only in grid cells without a tracked point, so the
    number of landmarks stays bounded and evenly spread;
  * stereo: the active cam0 tracks are matched to cam1 (LightGlue) and checked
    against the known epipolar geometry of the calibrated stereo rig.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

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

    # Stereo verification, |b0^T E b1| on unit bearings (as in Basalt)
    stereo_epipolar_threshold: float = 0.005


@dataclass
class FrameObservations:
    ids: List[np.ndarray]  # per camera: (N,) int64 track ids
    points: List[np.ndarray]  # per camera: (N,2) float64 pixel positions
    num_detected: int = 0
    num_tracked: int = 0
    num_new: int = 0
    num_stereo: int = 0
    # Motion of camera 0 from the previous image to this one, from the
    # MAGSAC++ essential matrix: p_cur = rel_R @ p_prev + s * rel_t with
    # |rel_t| = 1 (the scale s is unknown). None when there is no model.
    rel_R: Optional[np.ndarray] = None
    rel_t: Optional[np.ndarray] = None
    rel_inliers: int = 0


@dataclass
class _ActiveTracks:
    kpts: torch.Tensor  # (N,2) on device
    desc: torch.Tensor  # (N,D) on device
    kpts_np: np.ndarray  # (N,2) float64
    ids: np.ndarray  # (N,) int64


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
    def __init__(self, calib, cfg: Optional[FrontendConfig] = None, device=None):
        """calib: object exposing ``num_cams``, ``T_i_c(cam)``,
        ``intrinsics(cam)`` and ``unproject(cam, px)``
        (kosha_frontend.calibration.Calibration)."""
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
        # same random samples on every run, so that results are repeatable
        cv2.setRNGSeed(0)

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

    def _magsac_inliers(self, px_a, px_b, threshold_px: float):
        """Temporal verification in cam0: essential matrix with MAGSAC++ on
        calibrated (undistorted, normalized) coordinates. Returns the inlier
        mask and the relative pose (R, unit t, points in front of both
        cameras) or None."""
        cfg = self.cfg
        n = px_a.shape[0]

        ba, va = self._bearings(0, px_a)
        bb, vb = self._bearings(0, px_b)
        ok = va & vb & (ba[:, 2] > 1e-3) & (bb[:, 2] > 1e-3)
        idx = np.nonzero(ok)[0]

        inliers = np.zeros(n, dtype=bool)
        if idx.size < cfg.magsac_min_matches:
            # Too few points for a reliable model; the back end's robust loss
            # has to deal with them.
            inliers[idx] = True
            return inliers, None

        xa = np.ascontiguousarray(ba[idx, :2] / ba[idx, 2:3])
        xb = np.ascontiguousarray(bb[idx, :2] / bb[idx, 2:3])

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
            inliers[idx] = True
            return inliers, None

        inliers[idx] = mask.ravel().astype(bool)

        pose = None
        E = np.asarray(E, dtype=np.float64)[:3]  # several solutions: the first
        if E.shape == (3, 3) and int(inliers.sum()) >= 8:
            try:
                # The variant with a distance threshold: the default one drops
                # every point farther away than 50 times the distance the
                # camera moved (most points, between two consecutive images)
                # before it counts the points in front of both cameras.
                res = cv2.recoverPose(
                    E, xa, xb, cameraMatrix=np.eye(3), distanceThresh=1.0e6,
                    mask=mask.astype(np.uint8).copy(),
                )
                good, R, t = res[0], res[1], res[2]
            except cv2.error:
                good = 0
            norm = float(np.linalg.norm(t)) if good else 0.0
            if good >= 8 and norm > 1e-9 and np.isfinite(R).all():
                pose = (np.asarray(R, dtype=np.float64), np.asarray(t).ravel() / norm, int(good))
        return inliers, pose

    def _stereo_inliers(self, px0, px1) -> np.ndarray:
        b0, v0 = self._bearings(0, px0)
        b1, v1 = self._bearings(1, px1)
        err = np.abs(np.einsum("ni,ij,nj->n", b0, self.E_stereo, b1))
        return v0 & v1 & (err < self.cfg.stereo_epipolar_threshold)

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

        feats = [self._detect(img) for img in images[:2]]
        k0, d0, s0 = feats[0]
        k0_np = k0.detach().cpu().numpy().astype(np.float64)
        n0 = k0.shape[0]

        ids0 = np.full(n0, -1, dtype=np.int64)

        # --- temporal tracking in cam0 -----------------------------------
        num_tracked = 0
        rel_pose = None
        if self._prev is not None and n0 > 0 and len(self._prev.ids) > 0:
            m = self._match(
                self._prev.kpts, self._prev.desc, k0, d0, sizes[0], sizes[0]
            )
            pi = np.nonzero(m >= 0)[0]
            ci = m[pi]
            if pi.size > 0:
                thr = cfg.magsac_px_threshold
                if sudden_motion:
                    thr *= cfg.sudden_motion_relax
                inl, rel_pose = self._magsac_inliers(
                    self._prev.kpts_np[pi], k0_np[ci], thr
                )
                ids0[ci[inl]] = self._prev.ids[pi[inl]]
                num_tracked = int(inl.sum())

        # --- start new tracks in empty grid cells -------------------------
        cols = int(np.ceil(w / cfg.grid_size))
        cells = (k0_np[:, 1] // cfg.grid_size).astype(np.int64) * cols + (
            k0_np[:, 0] // cfg.grid_size
        ).astype(np.int64)
        occupied = np.unique(cells[ids0 >= 0])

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
        active = _ActiveTracks(
            kpts=k0[keep_t],
            desc=d0[keep_t],
            kpts_np=k0_np[keep],
            ids=ids0[keep],
        )
        self._prev = active

        obs = FrameObservations(
            ids=[active.ids.copy()],
            points=[active.kpts_np.copy()],
            num_detected=n0,
            num_tracked=num_tracked,
            num_new=num_new,
        )
        if rel_pose is not None:
            obs.rel_R, obs.rel_t, obs.rel_inliers = rel_pose

        # --- stereo matching cam0 -> cam1 ---------------------------------
        for cam in range(1, self.num_cams):
            ids_c = np.zeros(0, dtype=np.int64)
            pts_c = np.zeros((0, 2), dtype=np.float64)
            if cam == 1 and len(active.ids) > 0:
                k1, d1, _ = feats[1]
                k1_np = k1.detach().cpu().numpy().astype(np.float64)
                m = self._match(
                    active.kpts, active.desc, k1, d1, sizes[0], sizes[1]
                )
                ai = np.nonzero(m >= 0)[0]
                bi = m[ai]
                if ai.size > 0:
                    inl = self._stereo_inliers(active.kpts_np[ai], k1_np[bi])
                    ids_c = active.ids[ai[inl]].copy()
                    pts_c = k1_np[bi[inl]].copy()
                    obs.num_stereo = int(inl.sum())
            obs.ids.append(ids_c)
            obs.points.append(pts_c)

        return obs
