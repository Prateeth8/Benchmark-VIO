"""Learned visual front end for the OpenVINS estimator of ov_maplab: DISK
keypoints, LightGlue matching (both from kornia) and MAGSAC++ outlier
rejection. It is the first front end of Basalt-VIO-Kosha
(kosha_vio/frontend.py), adapted to what an MSCKF consumes: for every camera
the list ``track id -> pixel``, where one id denotes one landmark across
frames and cameras. This replaces the KLT tracker of ov_core (TrackKLT).

Per frame:
  * detection: DISK keypoints and descriptors in every camera;
  * temporal tracking, in every camera on its own: the tracks of the previous
    frame are matched to the new detections with LightGlue and verified with
    an essential matrix estimated by MAGSAC++ on calibrated coordinates;
  * stereo: the detections of cam0 and cam1 are matched with LightGlue and
    checked against the known epipolar geometry of the rig. A verified pair
    shares one track id, so the estimator triangulates it across the baseline;
  * new tracks start only in grid cells without a tracked point, so the number
    of tracks stays bounded and spread over the image.

Differences to the Basalt version: there, only cam0 is tracked over time and
cam1 contributes stereo observations of cam0 tracks. On Aria the two cameras
share only a strip of their fields of view, so here cam1 is tracked over time
as well (OpenVINS uses the observations of both cameras in one update), and a
stereo pair keeps its common id for as long as either camera tracks it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import cv2
import kornia.feature as KF
import numpy as np
import torch

from .calibration import PinholeCamera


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
    grid_size: int = 40  # new tracks: at most one per empty cell of this size [px]

    # LightGlue matcher
    lg_filter_threshold: float = 0.1
    lg_depth_confidence: float = 0.95
    lg_width_confidence: float = 0.99

    # MAGSAC++ (temporal verification)
    magsac_px_threshold: float = 1.5
    magsac_confidence: float = 0.999
    magsac_max_iters: int = 500  # bounds the worst case (low inlier ratio)
    magsac_min_matches: int = 12

    # Stereo
    stereo: bool = True  # link cam0 and cam1 tracks
    stereo_epipolar_threshold: float = 0.005  # |b0^T E b1| on unit bearings (as in Basalt)


@dataclass
class FrameTracks:
    ids: List[np.ndarray]  # per camera: (N,) int64 track ids
    points: List[np.ndarray]  # per camera: (N,2) float64 pixel positions
    detected: List[int] = field(default_factory=list)  # DISK keypoints
    matched: List[int] = field(default_factory=list)  # LightGlue matches to the previous frame
    tracked: List[int] = field(default_factory=list)  # of those: MAGSAC++ inliers
    new: List[int] = field(default_factory=list)  # tracks started in this frame
    track_age: List[float] = field(default_factory=list)  # median age [frames] of the tracked
    stereo_matched: int = 0  # LightGlue matches cam0 - cam1
    stereo_verified: int = 0  # of those: consistent with the rig geometry
    stereo: int = 0  # track ids observed by both cameras in this frame


@dataclass
class _Active:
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


def _hat(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


class LearnedFrontend:
    def __init__(
        self,
        cameras: Sequence[PinholeCamera],
        cfg: Optional[FrontendConfig] = None,
        device=None,
    ):
        self.cfg = cfg or FrontendConfig()
        self.cameras = list(cameras)
        self.num_cams = len(self.cameras)
        if self.num_cams not in (1, 2):
            raise ValueError("one or two cameras are supported")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.disk = _load_pretrained(lambda: KF.DISK.from_pretrained(self.cfg.disk_weights))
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

        # Essential matrix of the stereo rig: b0^T E b1 = 0.
        self.E_stereo = None
        self.stereo_baseline_m = float("nan")
        if self.num_cams == 2 and self.cfg.stereo:
            T_0_1 = np.linalg.inv(self.cameras[0].T_imu_cam) @ self.cameras[1].T_imu_cam
            t = T_0_1[:3, 3]
            self.stereo_baseline_m = float(np.linalg.norm(t))
            if self.stereo_baseline_m > 1e-6:
                self.E_stereo = _hat(t / self.stereo_baseline_m) @ T_0_1[:3, :3]

        self._prev: List[Optional[_Active]] = [None] * self.num_cams
        self._frame = 0
        self._next_id = 0
        # Wall time per stage [s], summed over all frames.
        self.timings: Dict[str, float] = {
            "detect": 0.0, "temporal_match": 0.0, "magsac": 0.0, "stereo_match": 0.0,
        }

    def _now(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)  # attribute GPU work correctly
        return time.perf_counter()

    # ------------------------------------------------------------ detection --

    def _detect(self, image: torch.Tensor):
        """image (1,1,H,W) in [0,1] -> keypoints (N,2), descriptors (N,D), scores (N,)."""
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
            (k[:, 0] >= b) & (k[:, 0] <= w - 1 - b) & (k[:, 1] >= b) & (k[:, 1] <= h - 1 - b)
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
                "image0": {"keypoints": k0[None], "descriptors": d0[None], "image_size": size0},
                "image1": {"keypoints": k1[None], "descriptors": d1[None], "image_size": size1},
            }
        )
        return out["matches0"][0].detach().cpu().numpy().astype(np.int64)

    def _magsac_inliers(self, cam: int, px_a: np.ndarray, px_b: np.ndarray) -> np.ndarray:
        """Temporal verification in one camera: essential matrix with MAGSAC++
        on calibrated (normalized) coordinates.

        If no model can be estimated (too few matches), all matches are kept:
        the estimator's chi-square test deals with them."""
        cfg = self.cfg
        n = px_a.shape[0]
        if n < cfg.magsac_min_matches:
            return np.ones(n, dtype=bool)
        camera = self.cameras[cam]
        xa = np.ascontiguousarray(camera.normalize(px_a))
        xb = np.ascontiguousarray(camera.normalize(px_b))

        cv2.setRNGSeed(0)  # same random samples on every run
        try:
            E, mask = cv2.findEssentialMat(
                xa,
                xb,
                cameraMatrix=np.eye(3),
                method=cv2.USAC_MAGSAC,
                prob=cfg.magsac_confidence,
                threshold=cfg.magsac_px_threshold / camera.focal,
                maxIters=cfg.magsac_max_iters,
            )
        except cv2.error:
            E, mask = None, None
        if E is None or mask is None or len(mask) != n:
            return np.ones(n, dtype=bool)
        return mask.ravel().astype(bool)

    def _stereo_inliers(self, px0: np.ndarray, px1: np.ndarray) -> np.ndarray:
        b0 = self.cameras[0].bearings(px0)
        b1 = self.cameras[1].bearings(px1)
        err = np.abs(np.einsum("ni,ij,nj->n", b0, self.E_stereo, b1))
        return err < self.cfg.stereo_epipolar_threshold

    # ---------------------------------------------------------------- frame --

    def _new_in_empty_cells(self, k_np, scores, ids, width, prefer=None) -> np.ndarray:
        """Indices of the unassigned detections that start a track: the best
        scoring one of every grid cell that holds no tracked point. Detections
        flagged in `prefer` win their cell regardless of the score."""
        g = self.cfg.grid_size
        cols = int(np.ceil(width / g))
        cells = (k_np[:, 1] // g).astype(np.int64) * cols + (k_np[:, 0] // g).astype(np.int64)
        occupied = np.unique(cells[ids >= 0])
        cand = np.nonzero(ids < 0)[0]
        if cand.size == 0:
            return cand
        key = scores[cand].astype(np.float64)
        if prefer is not None:
            key = key + 1e6 * prefer[cand]
        cand = cand[np.argsort(-key, kind="stable")]
        # first occurrence per cell == best candidate of that cell
        _, first = np.unique(cells[cand], return_index=True)
        best = cand[first]
        return best[~np.isin(cells[best], occupied)]

    @torch.inference_mode()
    def process(self, images: Sequence[np.ndarray]) -> FrameTracks:
        """images: one grayscale uint8 image (H,W) per camera. The cameras may
        have different resolutions."""
        if len(images) != self.num_cams:
            raise ValueError(f"expected {self.num_cams} images, got {len(images)}")
        tensors, sizes = [], []
        for img in images:
            if img.ndim == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if img.dtype != np.uint8:
                img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            t = torch.from_numpy(np.ascontiguousarray(img)).to(self.device).float().div_(255.0)
            tensors.append(t[None, None])
            sizes.append(torch.tensor([[img.shape[1], img.shape[0]]], device=self.device,
                                      dtype=torch.float32))

        t0 = self._now()
        feats = [self._detect(t) for t in tensors]
        self.timings["detect"] += self._now() - t0

        k_np = [f[0].detach().cpu().numpy().astype(np.float64) for f in feats]
        scores = [f[2].detach().cpu().numpy() for f in feats]
        ids = [np.full(len(k), -1, dtype=np.int64) for k in k_np]
        birth = [np.full(len(k), self._frame, dtype=np.int64) for k in k_np]
        out = FrameTracks(ids=[], points=[])

        # --- temporal tracking, every camera on its own ----------------------
        for c in range(self.num_cams):
            prev = self._prev[c]
            num_matched = num_tracked = 0
            age = float("nan")
            if prev is not None and len(prev.ids) > 0 and len(k_np[c]) > 0:
                t0 = self._now()
                m = self._match(prev.kpts, prev.desc, feats[c][0], feats[c][1], sizes[c], sizes[c])
                self.timings["temporal_match"] += self._now() - t0
                pi = np.nonzero(m >= 0)[0]
                ci = m[pi]
                num_matched = int(pi.size)
                if pi.size > 0:
                    t0 = time.perf_counter()
                    inl = self._magsac_inliers(c, prev.kpts_np[pi], k_np[c][ci])
                    self.timings["magsac"] += time.perf_counter() - t0
                    ids[c][ci[inl]] = prev.ids[pi[inl]]
                    birth[c][ci[inl]] = prev.birth[pi[inl]]
                    num_tracked = int(inl.sum())
                    if num_tracked:
                        age = float(np.median(self._frame - prev.birth[pi[inl]]))
            out.detected.append(len(k_np[c]))
            out.matched.append(num_matched)
            out.tracked.append(num_tracked)
            out.track_age.append(age)

        # --- stereo: one id for a landmark seen by both cameras --------------
        pair_new = np.zeros((0, 2), dtype=np.int64)  # verified pairs without an id yet
        if self.E_stereo is not None and len(k_np[0]) > 0 and len(k_np[1]) > 0:
            t0 = self._now()
            m = self._match(feats[0][0], feats[0][1], feats[1][0], feats[1][1], sizes[0], sizes[1])
            self.timings["stereo_match"] += self._now() - t0
            ai = np.nonzero(m >= 0)[0]
            bi = m[ai]
            out.stereo_matched = int(ai.size)
            if ai.size > 0:
                inl = self._stereo_inliers(k_np[0][ai], k_np[1][bi])
                ai, bi = ai[inl], bi[inl]
            out.stereo_verified = int(ai.size)

            present = [set(ids[0][ids[0] >= 0].tolist()), set(ids[1][ids[1] >= 0].tolist())]
            unassigned = []
            for i, j in zip(ai.tolist(), bi.tolist()):
                a, b = int(ids[0][i]), int(ids[1][j])
                if a >= 0 and b < 0:
                    if a not in present[1]:  # an id appears once per camera
                        ids[1][j], birth[1][j] = a, birth[0][i]
                        present[1].add(a)
                elif a < 0 and b >= 0:
                    if b not in present[0]:
                        ids[0][i], birth[0][i] = b, birth[1][j]
                        present[0].add(b)
                elif a < 0 and b < 0:
                    unassigned.append((i, j))
                # both tracked: equal ids are a stereo track already; different
                # ids stay two tracks (an id is never renamed)
            if unassigned:
                pair_new = np.asarray(unassigned, dtype=np.int64)

        # --- start new tracks in empty grid cells ----------------------------
        num_new = [0] * self.num_cams
        partner = [dict(), dict()]  # detection index -> index in the other camera
        prefer = [None] * self.num_cams
        for i, j in pair_new.tolist():
            partner[0][i], partner[1][j] = j, i
        for c in range(self.num_cams):
            if len(pair_new):
                prefer[c] = np.zeros(len(k_np[c]), dtype=bool)
                prefer[c][pair_new[:, c]] = True
        for c in range(self.num_cams):
            if len(k_np[c]) == 0:
                continue
            width = images[c].shape[1]
            best = self._new_in_empty_cells(k_np[c], scores[c], ids[c], width, prefer[c])
            for idx in best.tolist():
                if ids[c][idx] >= 0:
                    continue
                ids[c][idx] = self._next_id
                self._next_id += 1
                num_new[c] += 1
                # the other half of a verified stereo pair gets the same id
                other = partner[c].get(idx) if self.num_cams == 2 else None
                if other is not None and ids[1 - c][other] < 0:
                    ids[1 - c][other] = ids[c][idx]
        out.new = num_new

        # --- keep the tracked detections as the state for the next frame -----
        for c in range(self.num_cams):
            keep = np.nonzero(ids[c] >= 0)[0]
            keep_t = torch.from_numpy(keep).to(self.device)
            self._prev[c] = _Active(
                kpts=feats[c][0][keep_t],
                desc=feats[c][1][keep_t],
                kpts_np=k_np[c][keep],
                ids=ids[c][keep],
                birth=birth[c][keep],
            )
            out.ids.append(ids[c][keep].copy())
            out.points.append(k_np[c][keep].copy())
        if self.num_cams == 2:
            out.stereo = int(np.intersect1d(out.ids[0], out.ids[1]).size)
        self._frame += 1
        return out
