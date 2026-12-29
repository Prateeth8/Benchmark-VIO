"""Relative pose of a loop closure.

A loop candidate (keyframes.py: MixVPR retrieval, LightGlue matches, MAGSAC++
essential matrix) says that two keyframes show the same place. For the pose
graph it has to become a relative pose with metric translation. The older
keyframe has 3D landmarks for its tracks (from the back end), the current one
has the matching keypoints, so the pose follows from the 2D-3D matches
(perspective-n-point with RANSAC, then a refinement on the inliers).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class LoopConfig:
    min_points: int = 12  # 2D-3D matches needed to try
    min_inliers: int = 20  # PnP inliers of an accepted loop
    min_inlier_ratio: float = 0.4
    reprojection_px: float = 2.5
    ransac_iterations: int = 300
    max_translation_m: float = 15.0  # two views of one place are not farther apart


def loop_relative_pose(
    points_body_a: np.ndarray,
    pixels_b: np.ndarray,
    K_b: np.ndarray,
    T_b_c: np.ndarray,
    cfg: Optional[LoopConfig] = None,
) -> Tuple[Optional[np.ndarray], int]:
    """points_body_a: (N,3) landmarks in the body frame of keyframe a.
    pixels_b: (N,2) their matches in cam0 of keyframe b. K_b: 3x3 pinhole
    matrix of cam0. T_b_c: 4x4 pose of cam0 in the body.

    Returns (T_a_b, inliers): the pose of body b in body a, or None."""
    cfg = cfg or LoopConfig()
    n = len(points_body_a)
    if n < max(cfg.min_points, 6):
        return None, 0
    obj = np.ascontiguousarray(points_body_a, dtype=np.float64).reshape(-1, 1, 3)
    img = np.ascontiguousarray(pixels_b, dtype=np.float64).reshape(-1, 1, 2)
    K = np.ascontiguousarray(K_b, dtype=np.float64)

    cv2.setRNGSeed(0)  # the same samples on every run
    try:
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            obj, img, K, None, iterationsCount=cfg.ransac_iterations,
            reprojectionError=cfg.reprojection_px, confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP)
    except cv2.error:
        return None, 0
    if not ok or inl is None:
        return None, 0
    inl = np.asarray(inl).ravel()
    if len(inl) < cfg.min_inliers or len(inl) < cfg.min_inlier_ratio * n:
        return None, int(len(inl))
    try:
        ok, rvec, tvec = cv2.solvePnP(
            obj[inl], img[inl], K, None, rvec, tvec, useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE)
    except cv2.error:
        return None, int(len(inl))
    if not ok:
        return None, int(len(inl))

    T_cb_a = np.eye(4)  # body a -> cam0 of b
    T_cb_a[:3, :3], _ = cv2.Rodrigues(rvec)
    T_cb_a[:3, 3] = np.asarray(tvec).ravel()
    T_a_b = np.linalg.inv(np.asarray(T_b_c, dtype=np.float64) @ T_cb_a)
    if not np.isfinite(T_a_b).all():
        return None, int(len(inl))
    if np.linalg.norm(T_a_b[:3, 3]) > cfg.max_translation_m:
        return None, int(len(inl))
    return T_a_b, int(len(inl))
