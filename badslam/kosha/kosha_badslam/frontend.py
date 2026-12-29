"""Learned visual front end for BAD SLAM: DISK keypoints, LightGlue matching
and MAGSAC++ geometry, as in the first front end of Basalt-VIO-Kosha
(``kosha_vio/frontend.py``, ``--frontend disk``).

BAD SLAM's own front end is a direct one: it aligns every frame to the last
keyframe, starting from a constant-motion prediction. That start is its weak
point (direct alignment converges only from nearby). This front end supplies
the start instead: the relative pose of every frame to the frame before it.

Per pair of consecutive cam0 images:

1. DISK keypoints and descriptors (kornia, weights "depth").
2. LightGlue matches (kornia).
3. MAGSAC++ essential matrix on calibrated coordinates (OpenCV
   ``USAC_MAGSAC``) rejects the outliers and gives the rotation and the
   direction of the translation.
4. The length of the translation comes from the matches that have a stereo
   depth in either image (see ``depth.py``): each gives one value for the
   scale; the median is taken and checked by reprojection.

The result is ``previous_T_current`` with a status:
  2  metric: scale measured from stereo depth
  1  rotation and direction from the essential matrix; scale carried over
     from the last metric pose
  0  no pose (too few matches, or a motion beyond the sanity limits)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import cv2
import kornia.feature as KF
import numpy as np
import torch

from .calibration import Rig
from .depth import sample_depth


@dataclass
class FrontendConfig:
    # DISK detector
    disk_weights: str = "depth"
    max_detections: int = 2048
    detection_window: int = 5
    score_threshold: float = 0.0
    border: int = 4  # discard detections closer than this to the image border
    amp: bool = True  # mixed precision for DISK on CUDA

    # LightGlue matcher
    lg_filter_threshold: float = 0.1
    lg_depth_confidence: float = 0.95
    lg_width_confidence: float = 0.99

    # MAGSAC++ essential matrix
    magsac_px_threshold: float = 1.5
    magsac_confidence: float = 0.999
    magsac_max_iters: int = 1000
    min_matches: int = 20  # LightGlue matches needed to try
    min_inliers: int = 15  # MAGSAC++ inliers needed to accept the pose

    # Scale from stereo depth
    scale_min_points: int = 6
    scale_reproj_px: float = 3.0
    scale_min_parallax: float = 0.02  # |x2 x t| below this: point says nothing about scale

    # Sanity limits per frame pair
    max_rotation_deg: float = 45.0
    max_translation_m: float = 1.5


@dataclass
class RelativePose:
    status: int = 0  # 0 none, 1 scale carried over, 2 metric
    T_prev_cur: Optional[np.ndarray] = None  # 4x4, points of cur -> prev
    num_detected: int = 0
    num_matches: int = 0
    num_inliers: int = 0
    num_depth: int = 0  # inliers with a stereo depth
    num_scale_inliers: int = 0
    rotation_deg: float = float("nan")
    translation_m: float = float("nan")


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


def _homogeneous(x: np.ndarray) -> np.ndarray:
    return np.concatenate([x, np.ones((len(x), 1))], axis=1)


def scale_from_depth(
    R: np.ndarray,
    t: np.ndarray,
    x_from: np.ndarray,
    depth_from: np.ndarray,
    x_to: np.ndarray,
    min_parallax: float,
):
    """Scale s of the translation so that ``R @ X + s * t`` projects onto
    ``x_to``, for the 3D points ``X = depth_from * [x_from, 1]``.

    From ``[x_to, 1] x (R X + s t) = 0``:  s = -(a . b) / (b . b) with
    ``a = [x_to, 1] x R X`` and ``b = [x_to, 1] x t``. Points whose ray is
    (nearly) parallel to the translation carry no information and get NaN.
    Works for a negative s too (the sign of an essential-matrix translation is
    not reliable when the camera hardly moves).
    """
    X = _homogeneous(x_from) * depth_from[:, None]
    RX = X @ R.T
    xt = _homogeneous(x_to)
    a = np.cross(xt, RX)
    b = np.cross(xt, np.broadcast_to(t, xt.shape))
    bb = np.einsum("ni,ni->n", b, b)
    s = np.full(len(X), np.nan)
    ok = np.sqrt(bb) > min_parallax
    s[ok] = -np.einsum("ni,ni->n", a[ok], b[ok]) / bb[ok]
    return s, RX


class PoseFrontend:
    def __init__(self, rig: Rig, cfg: Optional[FrontendConfig] = None, device=None):
        self.cfg = cfg or FrontendConfig()
        self.rig = rig
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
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
        self.focal = rig.focal(0)

        self._prev = None  # (keypoints, descriptors, size, keypoints as numpy)
        self._prev_depth: Optional[np.ndarray] = None
        self._last_metric_step = 0.0  # |translation| of the last metric pose
        self.timings = {"detect": 0.0, "match": 0.0, "geometry": 0.0}

    def _now(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    # ------------------------------------------------------------ detection --

    def _detect(self, image_u8: np.ndarray):
        cfg = self.cfg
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
        return k, d, size, k.detach().cpu().numpy().astype(np.float64)

    def _match(self, a, b) -> np.ndarray:
        """For each keypoint of `a` the index of its match in `b`, or -1."""
        if a[0].shape[0] == 0 or b[0].shape[0] == 0:
            return np.full(a[0].shape[0], -1, dtype=np.int64)
        out = self.matcher(
            {
                "image0": {"keypoints": a[0][None], "descriptors": a[1][None], "image_size": a[2]},
                "image1": {"keypoints": b[0][None], "descriptors": b[1][None], "image_size": b[2]},
            }
        )
        return out["matches0"][0].detach().cpu().numpy().astype(np.int64)

    # ------------------------------------------------------------- geometry --

    def _relative_pose(self, px_a, px_b, depth_a, depth_b, out: RelativePose) -> None:
        """px_a (previous image), px_b (current image): matched pixels (N,2).
        depth_a, depth_b: stereo depth at them [m], 0 = none."""
        cfg = self.cfg
        if len(px_a) < cfg.min_matches:
            return
        xa = np.ascontiguousarray(self.rig.normalized(0, px_a))
        xb = np.ascontiguousarray(self.rig.normalized(0, px_b))

        cv2.setRNGSeed(0)  # same random samples on every run
        try:
            E, mask = cv2.findEssentialMat(
                xa, xb, cameraMatrix=np.eye(3), method=cv2.USAC_MAGSAC,
                prob=cfg.magsac_confidence,
                threshold=cfg.magsac_px_threshold / self.focal,
                maxIters=cfg.magsac_max_iters,
            )
        except cv2.error:
            return
        if E is None or mask is None or E.shape != (3, 3) or len(mask) != len(xa):
            return
        inl = mask.ravel().astype(bool)
        out.num_inliers = int(inl.sum())
        if out.num_inliers < cfg.min_inliers:
            return

        # x_b ~ R x_a + t  (|t| = 1): the pose of the previous camera in the
        # current one. Only inliers take part in the cheirality vote.
        try:
            _, R, t, _ = cv2.recoverPose(E, xa[inl], xb[inl], np.eye(3))
        except cv2.error:
            return
        t = t.ravel()
        rot_deg = float(np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])))
        if not np.isfinite(R).all() or not np.isfinite(t).all() or rot_deg > cfg.max_rotation_deg:
            return
        out.rotation_deg = rot_deg

        # Scale from the inliers with a stereo depth, in both directions:
        #   previous -> current:  x_b ~ R X_a + s t
        #   current -> previous:  x_a ~ R^T X_b - s R^T t
        scales, errors = [], []
        ia = np.nonzero(inl & (depth_a > 0))[0]
        ib = np.nonzero(inl & (depth_b > 0))[0]
        s_a, RX_a = scale_from_depth(R, t, xa[ia], depth_a[ia], xb[ia], cfg.scale_min_parallax)
        s_b, RX_b = scale_from_depth(R.T, -R.T @ t, xb[ib], depth_b[ib], xa[ib], cfg.scale_min_parallax)
        candidates = np.concatenate([s_a, s_b])
        candidates = candidates[np.isfinite(candidates)]
        out.num_depth = int(len(ia) + len(ib))

        scale, status = None, 1
        if len(candidates) >= cfg.scale_min_points:
            s = float(np.median(candidates))

            def reproj(RX, t_dir, x_to):
                P = RX + s * t_dir
                ok = P[:, 2] > 1e-6
                e = np.full(len(P), np.inf)
                e[ok] = np.linalg.norm(P[ok, :2] / P[ok, 2:3] - x_to[ok], axis=1) * self.focal
                return e

            errors = np.concatenate([reproj(RX_a, t, xb[ia]), reproj(RX_b, -R.T @ t, xa[ib])])
            good = int((errors < cfg.scale_reproj_px).sum())
            out.num_scale_inliers = good
            if good >= cfg.scale_min_points and good >= 0.5 * len(errors):
                scale, status = s, 2
        if scale is None:
            scale = self._last_metric_step
        if abs(scale) > cfg.max_translation_m:
            return

        T_cur_prev = np.eye(4)
        T_cur_prev[:3, :3] = R
        T_cur_prev[:3, 3] = scale * t
        out.T_prev_cur = np.linalg.inv(T_cur_prev)
        out.translation_m = float(abs(scale))
        out.status = status
        if status == 2:
            self._last_metric_step = abs(scale)

    # ---------------------------------------------------------------- frame --

    @torch.inference_mode()
    def process(self, image_u8: np.ndarray, depth: Optional[np.ndarray]) -> RelativePose:
        """image_u8: (H,W) uint8 cam0 image. depth: (H,W) float32 stereo depth
        of the same image in meters (0 = none), or None.
        Returns the pose of this frame relative to the previous call's frame
        (status 0 for the first frame)."""
        out = RelativePose()
        t0 = self._now()
        cur = self._detect(image_u8)
        out.num_detected = int(cur[0].shape[0])
        t1 = self._now()
        self.timings["detect"] += t1 - t0

        if self._prev is not None:
            m = self._match(self._prev, cur)
            t2 = self._now()
            self.timings["match"] += t2 - t1
            ai = np.nonzero(m >= 0)[0]
            out.num_matches = int(ai.size)
            px_a, px_b = self._prev[3][ai], cur[3][m[ai]]
            none = np.zeros(len(ai))
            depth_a = sample_depth(self._prev_depth, px_a) if self._prev_depth is not None else none
            depth_b = sample_depth(depth, px_b) if depth is not None else none
            self._relative_pose(px_a, px_b, depth_a, depth_b, out)
            self.timings["geometry"] += self._now() - t2

        self._prev, self._prev_depth = cur, depth
        return out

    def reset(self) -> None:
        self._prev, self._prev_depth = None, None
