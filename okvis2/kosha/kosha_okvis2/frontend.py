"""Learned visual front end for OKVIS2: DISK keypoints, LightGlue matching and
MAGSAC++ verification, as in the first front end of Basalt-VIO-Kosha
(``kosha_vio/frontend.py``, ``--frontend disk``).

OKVIS2's own front end detects BRISK keypoints and associates them by the
Hamming distance of their descriptors. This front end replaces both: it
supplies the keypoints of every image, and for every keypoint the id of its
track. OKVIS2 then associates keypoints with equal ids (see
``okvis/ExternalTracks.hpp``) and keeps everything else: triangulation, its
geometric checks, keyframe selection and the estimator.

Per frame, for each camera on its own (OKVIS2 uses every camera fully, and the
two Aria cameras share only a narrow strip of their views):

1. DISK keypoints and descriptors (kornia, weights "depth").
2. LightGlue (kornia) matches the keypoints of the previous frame to the
   current ones. An essential matrix estimated with MAGSAC++ on calibrated
   coordinates (OpenCV ``USAC_MAGSAC``) rejects the outliers. An inlier
   keypoint continues the track of its match.
3. The same against the last few reference frames ("anchors", up to about two
   seconds old): a keypoint that was not detected or not matched for some
   frames gets its old track back instead of starting a new one. Without this
   a track ends as soon as LightGlue misses it once (about one track in six
   per frame in Basalt-VIO-Kosha), which leaves the estimator with short
   baselines.
4. Keypoints without a match start new tracks.

Then across the cameras:

5. LightGlue matches cam0 to cam1; the matches are checked against the known
   epipolar geometry of the rig (``|b0^T E b1| < 0.005`` on unit bearings, as
   in Basalt) and must triangulate in front of both cameras. The tracks of a
   surviving pair are joined, so OKVIS2 sees one landmark in both cameras and
   takes its depth from the baseline.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import cv2
import kornia.feature as KF
import numpy as np
import torch

from .calibration import Rig
from .tracks import TrackStore, TrackTable


@dataclass
class FrontendConfig:
    # DISK detector
    disk_weights: str = "depth"
    max_detections: int = 768
    detection_window: int = 5
    score_threshold: float = 0.0
    border: int = 4  # discard detections closer than this to the image border
    amp: bool = True  # mixed precision for DISK on CUDA
    clahe: bool = False  # contrast-limited histogram equalization before DISK
    clahe_clip_limit: float = 2.0
    clahe_grid: int = 8

    # LightGlue matcher
    lg_filter_threshold: float = 0.1
    lg_depth_confidence: float = 0.95
    lg_width_confidence: float = 0.99

    # MAGSAC++ essential matrix (temporal verification)
    magsac_px_threshold: float = 1.5
    magsac_confidence: float = 0.999
    magsac_max_iters: int = 500  # bounds the worst case (low inlier ratio)
    magsac_min_matches: int = 12

    # Reference frames used to find lost tracks again
    num_anchors: int = 2  # 0 switches this off
    anchor_min_overlap: float = 0.6  # new anchor when fewer keypoints of the newest one match
    anchor_max_gap: int = 20  # frames; new anchor at the latest after this many

    # Stereo (cam0 - cam1)
    stereo: bool = True
    stereo_epipolar_threshold: float = 0.005  # |b0^T E b1| on unit bearings (as in Basalt)
    stereo_min_depth_m: float = 0.1


@dataclass
class FrameStats:
    detected: List[int] = field(default_factory=list)  # per camera
    matched: List[int] = field(default_factory=list)  # LightGlue matches to the previous frame
    tracked: List[int] = field(default_factory=list)  # of those: MAGSAC++ inliers
    recovered: List[int] = field(default_factory=list)  # tracks found again through an anchor
    new: List[int] = field(default_factory=list)
    joined: int = 0  # track pairs recognised as one track through an anchor
    stereo_matched: int = 0  # LightGlue matches cam0 - cam1
    stereo: int = 0  # of those: consistent with the rig, tracks joined
    new_anchor: bool = False


@dataclass
class _Features:
    kpts: torch.Tensor  # (N,2) on device
    desc: torch.Tensor  # (N,D) on device
    size: torch.Tensor  # (1,2) width, height
    kpts_np: np.ndarray  # (N,2) float64
    ids: Optional[np.ndarray] = None  # (N,) int64 track ids
    frame: int = -1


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


def to_gray_u8(image: np.ndarray) -> np.ndarray:
    """Image as read from disk -> (H,W) uint8."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY if image.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)
    if image.dtype == np.uint16:
        image = (image >> 8).astype(np.uint8)
    elif image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


class TrackingFrontend:
    def __init__(self, rig: Rig, cfg: Optional[FrontendConfig] = None, device=None):
        self.cfg = cfg or FrontendConfig()
        self.rig = rig
        self.num_cams = rig.num_cams
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.disk = _load_pretrained(
            lambda: KF.DISK.from_pretrained(self.cfg.disk_weights)
        ).to(self.device).eval()
        self.matcher = _load_pretrained(
            lambda: KF.LightGlue(
                "disk",
                filter_threshold=self.cfg.lg_filter_threshold,
                depth_confidence=self.cfg.lg_depth_confidence,
                width_confidence=self.cfg.lg_width_confidence,
            )
        ).to(self.device).eval()
        self._clahe = None
        if self.cfg.clahe:
            self._clahe = cv2.createCLAHE(
                clipLimit=self.cfg.clahe_clip_limit,
                tileGridSize=(self.cfg.clahe_grid, self.cfg.clahe_grid))

        # Stereo rig: a point p1 of cam1 is R p1 + t in cam0, so b0^T [t]x R b1 = 0.
        self._R01 = self._t01 = self._E = None
        if self.num_cams > 1:
            T_0_1 = rig.T_cam0_cam1
            self._R01, self._t01 = T_0_1[:3, :3], T_0_1[:3, 3]
            self._E = _hat(self._t01 / np.linalg.norm(self._t01)) @ self._R01

        self.table = TrackTable(self.num_cams)
        self.store = TrackStore(self.num_cams)
        self._prev: List[Optional[_Features]] = [None] * self.num_cams
        self._anchors: List[List[_Features]] = [[] for _ in range(self.num_cams)]
        self._frame = 0
        # Wall time per stage [s], summed over all frames.
        self.timings: Dict[str, float] = {
            "detect": 0.0, "temporal_match": 0.0, "anchor_match": 0.0, "magsac": 0.0,
            "stereo_match": 0.0, "bookkeeping": 0.0}

    def _now(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)  # attribute GPU work correctly
        return time.perf_counter()

    # ------------------------------------------------------------ detection --

    def _detect(self, image_u8: np.ndarray) -> _Features:
        cfg = self.cfg
        if self._clahe is not None:
            image_u8 = self._clahe.apply(image_u8)
        image = torch.from_numpy(image_u8).to(self.device).float().div_(255.0)[None, None]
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
        b = cfg.border
        keep = (k[:, 0] >= b) & (k[:, 0] <= w - 1 - b) & (k[:, 1] >= b) & (k[:, 1] <= h - 1 - b)
        k, d = k[keep], d[keep]
        size = torch.tensor([[w, h]], device=self.device, dtype=torch.float32)
        return _Features(k, d, size, k.detach().cpu().numpy().astype(np.float64))

    # ------------------------------------------------------------- matching --

    def _match(self, a: _Features, b: _Features) -> np.ndarray:
        """LightGlue. For each keypoint of `a` the index of its match in `b`, or -1."""
        if a.kpts.shape[0] == 0 or b.kpts.shape[0] == 0:
            return np.full(a.kpts.shape[0], -1, dtype=np.int64)
        out = self.matcher(
            {
                "image0": {"keypoints": a.kpts[None], "descriptors": a.desc[None], "image_size": a.size},
                "image1": {"keypoints": b.kpts[None], "descriptors": b.desc[None], "image_size": b.size},
            }
        )
        return out["matches0"][0].detach().cpu().numpy().astype(np.int64)

    def _magsac_inliers(self, cam: int, px_a: np.ndarray, px_b: np.ndarray) -> np.ndarray:
        """Essential matrix with MAGSAC++ between two images of one camera, on
        calibrated coordinates. Returns the inlier mask.

        With too few matches for a model all are kept: OKVIS2 checks every
        association geometrically again."""
        cfg = self.cfg
        n = len(px_a)
        if n < cfg.magsac_min_matches:
            return np.ones(n, dtype=bool)
        xa = np.ascontiguousarray(self.rig.normalized(cam, px_a))
        xb = np.ascontiguousarray(self.rig.normalized(cam, px_b))
        cv2.setRNGSeed(0)  # same random samples on every run
        try:
            E, mask = cv2.findEssentialMat(
                xa, xb, cameraMatrix=np.eye(3), method=cv2.USAC_MAGSAC,
                prob=cfg.magsac_confidence,
                threshold=cfg.magsac_px_threshold / self.rig.focal(cam),
                maxIters=cfg.magsac_max_iters,
            )
        except cv2.error:
            E, mask = None, None
        if E is None or mask is None or len(mask) != n:
            return np.ones(n, dtype=bool)
        return mask.ravel().astype(bool)

    def _verified_matches(self, cam: int, a: _Features, b: _Features, stage: str):
        """Matches from `a` to `b` that pass MAGSAC++: (indices in a, indices
        in b, number of LightGlue matches)."""
        t0 = self._now()
        m = self._match(a, b)
        t1 = self._now()
        self.timings[stage] += t1 - t0
        ai = np.nonzero(m >= 0)[0]
        bi = m[ai]
        if ai.size == 0:
            return ai, bi, 0
        inl = self._magsac_inliers(cam, a.kpts_np[ai], b.kpts_np[bi])
        self.timings["magsac"] += time.perf_counter() - t1
        return ai[inl], bi[inl], int(ai.size)

    def _stereo_inliers(self, px0: np.ndarray, px1: np.ndarray) -> np.ndarray:
        """cam0 / cam1 matches that agree with the rig: on the epipolar line
        and in front of both cameras."""
        r0, _ = self.rig.unproject(0, px0)
        r1, _ = self.rig.unproject(1, px1)
        b0 = r0 / np.linalg.norm(r0, axis=1, keepdims=True)
        b1 = r1 / np.linalg.norm(r1, axis=1, keepdims=True)
        err = np.abs(np.einsum("ni,ij,nj->n", b0, self._E, b1))
        ok = err < self.cfg.stereo_epipolar_threshold

        # depths d0, d1 along the two rays: d0 b0 - d1 (R b1) = t, least squares
        rb1 = b1 @ self._R01.T
        a11 = np.einsum("ni,ni->n", b0, b0)
        a12 = -np.einsum("ni,ni->n", b0, rb1)
        a22 = np.einsum("ni,ni->n", rb1, rb1)
        c1 = b0 @ self._t01
        c2 = -(rb1 @ self._t01)
        det = a11 * a22 - a12 * a12
        good = det > 1e-12  # parallel rays: point at infinity, no depth to test
        safe = np.where(good, det, 1.0)
        d0 = (a22 * c1 - a12 * c2) / safe
        d1 = (a11 * c2 - a12 * c1) / safe
        dmin = self.cfg.stereo_min_depth_m
        ok &= ~good | ((d0 > dmin) & (d1 > dmin))
        return ok

    # ---------------------------------------------------------------- frame --

    @torch.inference_mode()
    def process(self, t_ns: int, images: Sequence[np.ndarray]) -> FrameStats:
        """images: one image per camera, as read from disk."""
        cfg = self.cfg
        if len(images) != self.num_cams:
            raise ValueError(f"{self.num_cams} images are needed, got {len(images)}")
        frame = self._frame
        stats = FrameStats()

        t0 = self._now()
        feats = [self._detect(to_gray_u8(img)) for img in images]
        self.timings["detect"] += self._now() - t0

        for cam, cur in enumerate(feats):
            n = cur.kpts_np.shape[0]
            cur.frame = frame
            ids = np.full(n, -1, dtype=np.int64)
            joins = []  # (id given to a keypoint, id an anchor proposes for it)
            num_matched = num_tracked = num_recovered = 0

            # --- previous frame ---------------------------------------------
            prev = self._prev[cam]
            prev_overlap = 0.0
            if prev is not None and n > 0 and len(prev.ids) > 0:
                pi, ci, num_matched = self._verified_matches(cam, prev, cur, "temporal_match")
                ids[ci] = prev.ids[pi]
                num_tracked = int(pi.size)
                prev_overlap = num_tracked / len(prev.ids)

            # --- anchors: tracks that were lost for some frames ---------------
            t0 = time.perf_counter()
            present = {self.table.find(int(i)) for i in ids[ids >= 0]}
            self.timings["bookkeeping"] += time.perf_counter() - t0
            anchors = self._anchors[cam]
            newest_overlap = prev_overlap
            for anchor in reversed(anchors):  # newest first
                is_newest = anchor is anchors[-1]
                if anchor.frame == frame - 1:
                    continue  # it is the previous frame, matched above
                if n == 0 or len(anchor.ids) == 0:
                    if is_newest:
                        newest_overlap = 0.0
                    continue
                ai, ci, _ = self._verified_matches(cam, anchor, cur, "anchor_match")
                if is_newest:
                    newest_overlap = ai.size / len(anchor.ids)
                t0 = time.perf_counter()
                for a_id, c_idx in zip(anchor.ids[ai].tolist(), ci.tolist()):
                    root = self.table.find(a_id)
                    if ids[c_idx] < 0:
                        if root not in present:  # an id is unique per image
                            ids[c_idx] = a_id
                            present.add(root)
                            num_recovered += 1
                    elif self.table.find(int(ids[c_idx])) != root:
                        joins.append((int(ids[c_idx]), a_id))
                self.timings["bookkeeping"] += time.perf_counter() - t0

            # --- new tracks, bookkeeping ----------------------------------------
            t0 = time.perf_counter()
            new = ids < 0
            num_new = int(new.sum())
            ids[new] = self.table.new(num_new)
            for i in ids.tolist():
                self.table.observe(i, cam, frame)
            for a, b in joins:
                # the same point under two ids: the track broke and a new one was
                # started for it. Refused if both ids ever shared an image.
                stats.joined += int(self.table.join(a, b))
            cur.ids = ids
            self.timings["bookkeeping"] += time.perf_counter() - t0

            # --- new anchor? ----------------------------------------------------
            if cfg.num_anchors > 0 and n > 0:
                if (not anchors or newest_overlap < cfg.anchor_min_overlap
                        or frame - anchors[-1].frame >= cfg.anchor_max_gap):
                    anchors.append(cur)
                    del anchors[:-cfg.num_anchors]
                    stats.new_anchor = True
            self._prev[cam] = cur

            stats.detected.append(n)
            stats.matched.append(num_matched)
            stats.tracked.append(num_tracked)
            stats.recovered.append(num_recovered)
            stats.new.append(num_new)

        # --- stereo: the same point in cam0 and cam1 ----------------------------
        if cfg.stereo and self.num_cams > 1:
            f0, f1 = feats[0], feats[1]
            t0 = self._now()
            m = self._match(f0, f1)
            self.timings["stereo_match"] += self._now() - t0
            ai = np.nonzero(m >= 0)[0]
            bi = m[ai]
            stats.stereo_matched = int(ai.size)
            if ai.size > 0:
                t0 = time.perf_counter()
                inl = self._stereo_inliers(f0.kpts_np[ai], f1.kpts_np[bi])
                for a, b in zip(f0.ids[ai[inl]].tolist(), f1.ids[bi[inl]].tolist()):
                    stats.stereo += int(self.table.join(a, b))
                self.timings["bookkeeping"] += time.perf_counter() - t0

        self.store.add(t_ns, [f.kpts_np for f in feats], [f.ids for f in feats])
        self._frame += 1
        return stats

    def finish(self) -> Dict[str, float]:
        """Make the ids final (joined tracks get one id). Returns statistics
        of the tracks; the result is in ``self.store``."""
        return self.store.finalize(self.table)
