"""Geometric verification of the matches between two consecutive images: an
essential matrix estimated robustly, whose inliers continue their tracks.

Two estimators:

``superansac``  SupeRANSAC (Barath et al., 2025; github.com/danini/superansac,
                Python module ``pysuperansac`` built by scripts/setup_pod.sh).
                Called as in its essential-matrix example: PROSAC sampling in
                the order of the match confidence, MAGSAC scoring, nested
                RANSAC as local optimization, least squares at the end.
``magsac``      MAGSAC++ of OpenCV (``cv2.USAC_MAGSAC``), the estimator of the
                first front end; needs nothing beyond OpenCV.

Both take pixel positions, the camera matrix and a threshold in pixels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .tracks import magsac_inliers

METHODS = ("superansac", "magsac")


@dataclass
class RansacConfig:
    method: str = "superansac"
    threshold_px: float = 1.5
    confidence: float = 0.999
    min_iterations: int = 100
    max_iterations: int = 2000
    min_matches: int = 12  # fewer matches: all are kept, no model is estimated


def superansac_available() -> bool:
    try:
        import pysuperansac  # noqa: F401
    except Exception:
        return False
    return True


def _superansac_inliers(px_a, px_b, K, size, cfg: RansacConfig, scores) -> Tuple[np.ndarray, bool]:
    import pysuperansac

    n = len(px_a)
    # PROSAC draws its samples from the front of the list: best matches first.
    if scores is not None and len(scores) == n:
        order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    else:
        order = np.arange(n)
    corr = np.ascontiguousarray(
        np.concatenate([np.asarray(px_a, dtype=np.float64)[order],
                        np.asarray(px_b, dtype=np.float64)[order]], axis=1))
    probabilities = [1.0 - i / n for i in range(n)]

    # A new settings object for every call: estimateEssentialMatrix divides
    # inlier_threshold by the focal length in the object it is given.
    config = pysuperansac.RANSACSettings()
    config.inlier_threshold = float(cfg.threshold_px)
    config.min_iterations = int(cfg.min_iterations)
    config.max_iterations = int(cfg.max_iterations)
    config.confidence = float(cfg.confidence)
    config.sampler = pysuperansac.SamplerType.PROSAC
    config.scoring = pysuperansac.ScoringType.MAGSAC
    config.local_optimization = pysuperansac.LocalOptimizationType.NestedRANSAC
    config.final_optimization = pysuperansac.LocalOptimizationType.LSQ

    K = np.ascontiguousarray(K, dtype=np.float64)
    w, h = float(size[0]), float(size[1])
    try:
        _, inliers, _, _ = pysuperansac.estimateEssentialMatrix(
            corr, K, K, [w, h, w, h], probabilities, config=config)
    except Exception as exc:  # degenerate input: keep the matches, report no model
        if not getattr(_superansac_inliers, "warned", False):
            print(f"WARNING: SupeRANSAC failed on an image pair ({exc}); its matches are kept "
                  "unverified (further failures are not printed)")
            _superansac_inliers.warned = True
        return np.ones(n, dtype=bool), False
    mask_sorted = np.zeros(n, dtype=bool)
    idx = np.asarray(inliers, dtype=np.int64).reshape(-1)
    idx = idx[(idx >= 0) & (idx < n)]
    mask_sorted[idx] = True
    mask = np.zeros(n, dtype=bool)
    mask[order] = mask_sorted
    return mask, True


def verify_matches(
    px_a: np.ndarray,
    px_b: np.ndarray,
    K: np.ndarray,
    size: Tuple[int, int],
    cfg: RansacConfig,
    scores: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, bool]:
    """Inliers of an essential matrix between two images of the same camera.

    px_a, px_b: (N,2) matched pixel positions; K: 3x3 camera matrix; size:
    (width, height); scores: (N,) match confidence, higher is better.
    Returns (inlier mask (N,), True if a model was estimated).
    """
    n = len(px_a)
    if n < cfg.min_matches:
        return np.ones(n, dtype=bool), False
    if cfg.method == "superansac":
        return _superansac_inliers(px_a, px_b, K, size, cfg, scores)
    if cfg.method == "magsac":
        return magsac_inliers(px_a, px_b, K, cfg.threshold_px, cfg.confidence,
                              cfg.max_iterations, cfg.min_matches)
    raise ValueError(f"unknown robust estimator {cfg.method!r}; known: {METHODS}")
