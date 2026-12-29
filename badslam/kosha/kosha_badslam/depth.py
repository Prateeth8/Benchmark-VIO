"""Dense depth image for cam0 from the stereo pair.

BAD SLAM is an RGB-D method: every frame needs a depth image registered to its
intensity image. LaMAria has no depth sensor, so the depth is computed from the
two SLAM cameras with the dense stereo matcher of Basalt-VIO-Kosha
(``stereo.py``: rectification + OpenCV semi-global block matching) and mapped
back onto the pixel grid of cam0.

On Aria the two cameras point about 75 degrees apart, so they share only a
strip of the view (roughly the outer 30 % of cam0). Depth exists only there.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .calibration import Rig
from .stereo import StereoConfig, StereoDepth


class StereoDepthImage:
    def __init__(
        self,
        rig: Rig,
        cfg: Optional[StereoConfig] = None,
        max_depth_m: float = 15.0,
        min_depth_m: float = 0.3,
    ):
        self.cfg = cfg or StereoConfig(mode="sgbm")
        self.max_depth_m = float(max_depth_m)
        self.min_depth_m = float(min_depth_m)
        self.stereo = StereoDepth(
            rig.T_cam0_cam1, rig.focal(0), rig.size[0], rig.size[1],
            rig.project, rig.unproject, self.cfg,
        )
        s = self.stereo

        # For every cam0 pixel: where it lies in the rectified image, and the
        # factor from depth along the rectified axis to depth along cam0's z.
        w, h = rig.size[0]
        u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        px = np.stack([u.ravel(), v.ravel()], axis=1)
        rays, valid = rig.unproject(0, px)  # z = 1
        r = rays @ s.R_r0.T
        ok = np.asarray(valid, dtype=bool) & (r[:, 2] > 1e-6)
        rz = np.where(ok, r[:, 2], 1.0)
        ru = s.f * r[:, 0] / rz + s.cx
        rv = s.f * r[:, 1] / rz + s.cy
        ok &= (ru >= 0) & (ru <= s.width - 1) & (rv >= 0) & (rv <= s.height - 1)
        ru[~ok], rv[~ok] = -1.0, -1.0
        self._map_u = ru.reshape(h, w).astype(np.float32)
        self._map_v = rv.reshape(h, w).astype(np.float32)
        # P_cam0 = lambda * ray, Z_rect = lambda * r_z  =>  z_cam0 = Z_rect / r_z
        self._z_factor = (rays[:, 2] / rz).reshape(h, w).astype(np.float32)
        self._covered = ok.reshape(h, w)
        self._kernel = np.ones((3, 3), np.uint8)
        self._cols = np.arange(s.width, dtype=np.int64)[None, :]
        self._rows = np.arange(s.height, dtype=np.int64)[:, None]

    @property
    def baseline_fx(self) -> float:
        """Baseline [m] times focal length [px] of the images the disparity was
        measured in. BAD SLAM derives the depth uncertainty from it."""
        return float(self.stereo.f * self.stereo.baseline)

    @property
    def coverage(self) -> float:
        """Fraction of cam0 pixels inside the shared view."""
        return float(self._covered.mean())

    def describe(self) -> str:
        return (self.stereo.describe() + f"; covers {100 * self.coverage:.0f} % of cam0, "
                f"depth kept from {self.min_depth_m:g} to {self.max_depth_m:g} m")

    def compute(self, image0: np.ndarray, image1: np.ndarray) -> np.ndarray:
        """(H,W) uint8 images -> (H,W) float32 depth along cam0's optical axis
        in meters, 0 where there is none."""
        s, cfg = self.stereo, self.cfg
        disp = s.compute(image0, image1)  # rectified cam0 grid, < 0 invalid

        valid = (disp >= cfg.min_disparity_px) & s._inside[0]
        # the matched pixel must hold image content of cam1
        ur = np.rint(self._cols - disp).astype(np.int64)
        valid &= ur >= 0
        valid &= s._inside[1][self._rows, np.clip(ur, 0, s.width - 1)]
        d = np.where(valid, disp, 0.0).astype(np.float32)
        # Drop depth edges and the border of holes: all 9 neighbours must be
        # valid and agree (as for the keypoints in stereo.py).
        spread = cv2.dilate(d, self._kernel) - cv2.erode(d, self._kernel)
        smooth = valid & (cv2.erode(d, self._kernel) > 0) & (spread <= cfg.neighbourhood_tol_px)

        d0 = cv2.remap(d, self._map_u, self._map_v, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        m0 = cv2.remap(smooth.astype(np.float32), self._map_u, self._map_v, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        ok = self._covered & (m0 > 0.999) & (d0 > 0)
        depth = np.zeros(d0.shape, dtype=np.float32)
        depth[ok] = (s.f * s.baseline) / d0[ok] * self._z_factor[ok]
        depth[(depth < self.min_depth_m) | (depth > self.max_depth_m)] = 0.0
        return depth


def sample_depth(depth: np.ndarray, px: np.ndarray) -> np.ndarray:
    """Depth [m] at the pixels `px` (N,2); 0 where there is none."""
    h, w = depth.shape
    x = np.rint(px[:, 0]).astype(np.int64)
    y = np.rint(px[:, 1]).astype(np.int64)
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    out = np.zeros(len(px), dtype=np.float64)
    out[ok] = depth[y[ok], x[ok]]
    return out
