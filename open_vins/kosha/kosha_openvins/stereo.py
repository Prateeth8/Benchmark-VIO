"""Stereo depth with a standard dense matcher: rectification + semi-global
block matching (OpenCV StereoSGBM).

The rig's extrinsics are known, so a point seen by both cameras has a known
depth. The sparse LightGlue stereo matches of the front end find only a few
such points; this module finds the cam1 position of *any* cam0 keypoint that
lies in the part of the view both cameras share:

    cam0, cam1 ──> rectify (epipolar lines become image rows)
               ──> StereoSGBM ──> disparity map of the shared view
    cam0 keypoint ──> rectified pixel ──> disparity d ──> rectified cam1 pixel
                  ──> pixel in the original cam1 image, depth = f * B / d

The result is handed to the back end as an ordinary cam1 observation of the
track, which constrains the landmark's depth through the known baseline.

Rectification is built from the calibration through ``project`` /
``unproject``, so it works for any camera model and any relative rotation.
On rigs with diverging cameras (Aria: 75 degrees apart) the shared view is a
narrow strip; only that strip is rectified and matched, which keeps it fast.

No dependency on torch: images are uint8 numpy arrays.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import cv2
import numpy as np


@dataclass
class StereoConfig:
    mode: str = "both"  # lightglue | sgbm | both

    # Rectified images
    focal_scale: float = 1.25  # rectified focal length / cam0 focal length
    max_tan: float = 1.2  # half field of view across the baseline (50 deg)
    max_ray_angle_deg: float = 75.0  # image rays farther off the rectified axis are ignored

    # StereoSGBM
    num_disparities: int = 64  # multiple of 16; nearest depth = f * B / this
    block_size: int = 5
    uniqueness_ratio: int = 10
    speckle_window: int = 60
    speckle_range: int = 2
    disp12_max_diff: int = 1

    # Per-keypoint acceptance
    min_disparity_px: float = 0.75  # smaller = too far for a useful depth
    neighbourhood_tol_px: float = 1.0  # disparity spread allowed in the 3x3 patch
    border: int = 4  # cam1 pixels closer than this to the border are rejected


class StereoDepth:
    def __init__(
        self,
        T_0_1: np.ndarray,
        focal0: float,
        size0: Tuple[int, int],
        size1: Tuple[int, int],
        project: Callable[[int, np.ndarray], Tuple[np.ndarray, np.ndarray]],
        unproject: Callable[[int, np.ndarray], Tuple[np.ndarray, np.ndarray]],
        cfg: Optional[StereoConfig] = None,
    ):
        """T_0_1: 4x4 pose of cam1 in cam0. size: (width, height).
        project(cam, points (N,3)) -> (pixels (N,2), valid (N,)),
        unproject(cam, pixels (N,2)) -> (bearings (N,3), valid (N,))."""
        self.cfg = cfg = cfg or StereoConfig()
        if cfg.num_disparities % 16 != 0 or cfg.num_disparities <= 0:
            raise ValueError("num_disparities must be a positive multiple of 16")
        self._project, self._unproject = project, unproject
        self.sizes = [tuple(int(v) for v in size0), tuple(int(v) for v in size1)]

        T_0_1 = np.asarray(T_0_1, dtype=np.float64)
        R_0_1, t = T_0_1[:3, :3], T_0_1[:3, 3]
        self.baseline = float(np.linalg.norm(t))
        if self.baseline < 1e-6:
            raise ValueError("the two cameras have no baseline")

        # Rectified frame (in cam0 coordinates): x along the baseline from
        # cam0 to cam1, z the mean optical axis made perpendicular to it.
        e1 = t / self.baseline
        z_mean = np.array([0.0, 0.0, 1.0]) + R_0_1[:, 2]
        e3 = z_mean - (z_mean @ e1) * e1
        if np.linalg.norm(e3) < 1e-6:
            raise ValueError("the cameras look along the baseline; cannot rectify")
        e3 /= np.linalg.norm(e3)
        e2 = np.cross(e3, e1)
        self.R_r0 = np.stack([e1, e2, e3])  # cam0 -> rectified
        self.R_r1 = self.R_r0 @ R_0_1  # cam1 -> rectified
        self._R = [self.R_r0, self.R_r1]

        # Shared field of view, in normalized rectified coordinates.
        lo, hi = self._shared_view()
        self.f = float(cfg.focal_scale * focal0)
        pad = cfg.num_disparities  # SGBM cannot match the first columns
        self.cx = pad - lo[0] * self.f
        self.cy = -lo[1] * self.f
        self.width = int(np.ceil((hi[0] - lo[0]) * self.f)) + pad
        self.height = int(np.ceil((hi[1] - lo[1]) * self.f))
        if self.width - pad < 16 or self.height < 16:
            raise ValueError("the cameras share (almost) no field of view")
        self.min_depth = self.f * self.baseline / cfg.num_disparities

        self._maps = [self._build_map(c) for c in (0, 1)]
        # Rectified pixels that hold image content, shrunk by the matching
        # block: disparities next to the image edge are extrapolated.
        k = 2 * cfg.block_size + 1
        self._inside = [
            cv2.erode((mx >= 0).astype(np.uint8), np.ones((k, k), np.uint8),
                      borderValue=0).astype(bool)
            for mx, _ in self._maps
        ]
        self._sgbm = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=cfg.num_disparities,
            blockSize=cfg.block_size,
            P1=8 * cfg.block_size**2,
            P2=32 * cfg.block_size**2,
            disp12MaxDiff=cfg.disp12_max_diff,
            uniquenessRatio=cfg.uniqueness_ratio,
            speckleWindowSize=cfg.speckle_window,
            speckleRange=cfg.speckle_range,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        self.disparity: Optional[np.ndarray] = None  # last result, float32, <0 invalid

    # ------------------------------------------------------------- geometry --

    def _image_rays(self, cam: int) -> np.ndarray:
        """Normalized rectified coordinates (x/z, y/z) of a grid of pixels."""
        w, h = self.sizes[cam]
        xs = np.linspace(0, w - 1, max(2, w // 8))
        ys = np.linspace(0, h - 1, max(2, h // 8))
        px = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
        b, valid = self._unproject(cam, np.ascontiguousarray(px))
        b = np.asarray(b, dtype=np.float64)[np.asarray(valid, dtype=bool)]
        r = b @ self._R[cam].T
        norm = np.linalg.norm(r, axis=1)
        keep = (norm > 1e-9) & (r[:, 2] > norm * np.cos(np.radians(self.cfg.max_ray_angle_deg)))
        r = r[keep]
        if len(r) == 0:
            raise ValueError(f"cam{cam} does not look towards the shared view")
        return r[:, :2] / r[:, 2:3]

    def _shared_view(self) -> Tuple[np.ndarray, np.ndarray]:
        n0, n1 = self._image_rays(0), self._image_rays(1)
        # along the baseline: the range both cameras cover (far points)
        x_lo = max(n0[:, 0].min(), n1[:, 0].min())
        x_hi = min(n0[:, 0].max(), n1[:, 0].max())
        if x_hi <= x_lo:
            raise ValueError("the cameras share no field of view")
        # across the baseline: what both see inside that range
        y_lo, y_hi = -self.cfg.max_tan, self.cfg.max_tan
        for n in (n0, n1):
            inside = n[(n[:, 0] >= x_lo) & (n[:, 0] <= x_hi)]
            if len(inside) == 0:
                raise ValueError("the cameras share no field of view")
            y_lo, y_hi = max(y_lo, inside[:, 1].min()), min(y_hi, inside[:, 1].max())
        if y_hi <= y_lo:
            raise ValueError("the cameras share no field of view")
        return np.array([x_lo, y_lo]), np.array([x_hi, y_hi])

    def _rect_rays(self, uv: np.ndarray) -> np.ndarray:
        return np.stack(
            [(uv[:, 0] - self.cx) / self.f, (uv[:, 1] - self.cy) / self.f,
             np.ones(len(uv))], axis=1,
        )

    def _to_image(self, cam: int, rect_rays: np.ndarray, border: float = 0.0):
        """Rectified rays -> pixels of the original image of `cam`."""
        rays = np.ascontiguousarray(rect_rays @ self._R[cam])  # R^T applied to rows
        px, valid = self._project(cam, rays)
        px = np.asarray(px, dtype=np.float64)
        w, h = self.sizes[cam]
        ok = (
            np.asarray(valid, dtype=bool) & np.isfinite(px).all(axis=1)
            & (px[:, 0] >= border) & (px[:, 0] <= w - 1 - border)
            & (px[:, 1] >= border) & (px[:, 1] <= h - 1 - border)
        )
        # A camera model may accept a ray behind the camera and return its
        # mirror image: the pixel must unproject to the ray it came from.
        idx = np.nonzero(ok)[0]
        if idx.size > 0:
            back, valid_back = self._unproject(cam, np.ascontiguousarray(px[idx]))
            back = np.asarray(back, dtype=np.float64)
            cos = np.einsum("ni,ni->n", back, rays[idx]) / np.maximum(
                np.linalg.norm(back, axis=1) * np.linalg.norm(rays[idx], axis=1), 1e-12
            )
            ok[idx] = np.asarray(valid_back, dtype=bool) & (cos > 0.999)
        return px, ok

    def _build_map(self, cam: int):
        u, v = np.meshgrid(np.arange(self.width, dtype=np.float64),
                           np.arange(self.height, dtype=np.float64))
        uv = np.stack([u.ravel(), v.ravel()], axis=1)
        px, ok = self._to_image(cam, self._rect_rays(uv))
        px[~ok] = -1.0  # outside the image: filled with black by remap
        shape = (self.height, self.width)
        return (px[:, 0].reshape(shape).astype(np.float32),
                px[:, 1].reshape(shape).astype(np.float32))

    def rectify(self, cam: int, image: np.ndarray) -> np.ndarray:
        mx, my = self._maps[cam]
        return cv2.remap(image, mx, my, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # ------------------------------------------------------------- matching --

    def compute(self, image0: np.ndarray, image1: np.ndarray) -> np.ndarray:
        """image0, image1: (H,W) uint8. Stores and returns the disparity map
        of the rectified cam0 image (float32 pixels, negative = no match)."""
        left, right = self.rectify(0, image0), self.rectify(1, image1)
        self.disparity = self._sgbm.compute(left, right).astype(np.float32) / 16.0
        return self.disparity

    def lookup(self, px0: np.ndarray):
        """Positions in cam1 of the cam0 pixels `px0` (N,2), from the last
        disparity map. Returns (found (N,) bool, px1 (N,2), depth (N,) [m]:
        distance along the rectified axis)."""
        cfg = self.cfg
        n = len(px0)
        found = np.zeros(n, dtype=bool)
        px1 = np.zeros((n, 2), dtype=np.float64)
        depth = np.zeros(n, dtype=np.float64)
        if n == 0 or self.disparity is None:
            return found, px1, depth

        b, valid = self._unproject(0, np.ascontiguousarray(px0, dtype=np.float64))
        r = np.asarray(b, dtype=np.float64) @ self.R_r0.T
        ok = np.asarray(valid, dtype=bool) & (r[:, 2] > 1e-6)
        z = np.where(ok, r[:, 2], 1.0)
        u = self.f * r[:, 0] / z + self.cx
        v = self.f * r[:, 1] / z + self.cy
        ui, vi = np.rint(u).astype(np.int64), np.rint(v).astype(np.int64)
        ok &= (ui >= 1) & (ui < self.width - 1) & (vi >= 1) & (vi < self.height - 1)
        idx = np.nonzero(ok)[0]
        if idx.size == 0:
            return found, px1, depth

        # 3x3 patch around every keypoint: all valid and consistent
        patch = np.stack(
            [self.disparity[vi[idx] + dv, ui[idx] + du]
             for dv in (-1, 0, 1) for du in (-1, 0, 1)], axis=1,
        )
        d = patch[:, 4]
        good = (
            (patch.min(axis=1) >= 0.0)
            & (patch.max(axis=1) - patch.min(axis=1) <= cfg.neighbourhood_tol_px)
            & (d >= cfg.min_disparity_px)
        )
        idx, d = idx[good], d[good].astype(np.float64)
        # both ends of the match well inside their images
        ur = np.rint(u[idx] - d).astype(np.int64)
        inside = (ur >= 0) & self._inside[0][vi[idx], ui[idx]]
        inside[inside] &= self._inside[1][vi[idx][inside], ur[inside]]
        idx, d = idx[inside], d[inside]
        if idx.size == 0:
            return found, px1, depth

        right = np.stack([u[idx] - d, v[idx]], axis=1)
        p1, ok1 = self._to_image(1, self._rect_rays(right), border=cfg.border)
        idx, d, p1 = idx[ok1], d[ok1], p1[ok1]
        found[idx] = True
        px1[idx] = p1
        depth[idx] = self.f * self.baseline / d
        return found, px1, depth

    def describe(self) -> str:
        return (f"rectified {self.width}x{self.height} px, focal {self.f:.0f} px, "
                f"baseline {100 * self.baseline:.1f} cm, depth from "
                f"{self.min_depth:.2f} m, shared view "
                f"{np.degrees(2 * np.arctan((self.width - self.cfg.num_disparities) / (2 * self.f))):.0f}"
                f" x {np.degrees(2 * np.arctan(self.height / (2 * self.f))):.0f} deg")
