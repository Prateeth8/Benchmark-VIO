"""Pieces of the point front ends that need neither torch nor kornia: the
observations of one image, MAGSAC++ outlier rejection and the rule that starts
new tracks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class PointObservations:
    ids: np.ndarray  # (N,) int64 track ids
    points: np.ndarray  # (N,2) float64 pixel positions
    ages: np.ndarray  # (N,) int64 number of images the track has been seen in
    num_detected: int = 0
    num_matched: int = 0  # LightGlue matches to the previous image
    num_tracked: int = 0  # of those, inliers of the essential matrix
    num_new: int = 0
    magsac_used: bool = False


def magsac_inliers(
    px_a: np.ndarray,
    px_b: np.ndarray,
    K: np.ndarray,
    threshold_px: float,
    confidence: float = 0.999,
    max_iters: int = 2000,
    min_matches: int = 12,
):
    """Essential matrix with MAGSAC++ (OpenCV ``USAC_MAGSAC``).

    px_a, px_b: (N,2) matched pixel positions; K: 3x3 camera matrix of the
    (pinhole, undistorted) images. Returns (inlier mask (N,), True if a model
    was estimated). With too few matches for a reliable model all are kept:
    the estimator's robust loss has to deal with them.

    The points are passed in pixels together with K, not as normalized
    coordinates with an identity camera matrix and a threshold divided by the
    focal length: OpenCV's MAGSAC++ is tuned for thresholds of pixel size, and
    with normalized input it returned a clearly worse model in a synthetic
    test (tests/test_kosha.py: 77 % of the true matches kept and 17 % of the
    wrong ones, against 100 % and 0 % with pixel input; OpenCV 5.1).
    """
    n = len(px_a)
    if n < min_matches:
        return np.ones(n, dtype=bool), False
    try:
        E, mask = cv2.findEssentialMat(
            np.ascontiguousarray(px_a, dtype=np.float64),
            np.ascontiguousarray(px_b, dtype=np.float64),
            cameraMatrix=np.asarray(K, dtype=np.float64),
            method=cv2.USAC_MAGSAC,
            prob=confidence,
            threshold=threshold_px,
            maxIters=max_iters,
        )
    except cv2.error:
        E, mask = None, None
    if E is None or mask is None or len(mask) != n:
        return np.ones(n, dtype=bool), False
    return mask.ravel().astype(bool), True


def start_tracks_in_empty_cells(
    points: np.ndarray,
    scores: np.ndarray,
    tracked: np.ndarray,
    width: int,
    grid_size: int,
    max_new: Optional[int] = None,
) -> np.ndarray:
    """Indices of the detections that start a new track: the best-scoring
    untracked detection of every grid cell that holds no tracked point, best
    scores first, at most `max_new`."""
    cols = int(np.ceil(width / grid_size))
    cells = (points[:, 1] // grid_size).astype(np.int64) * cols + (
        points[:, 0] // grid_size
    ).astype(np.int64)
    occupied = np.unique(cells[tracked])
    cand = np.nonzero(~tracked)[0]
    if cand.size == 0:
        return cand
    cand = cand[np.argsort(-scores[cand], kind="stable")]
    # first occurrence per cell == best scoring candidate of that cell
    _, first = np.unique(cells[cand], return_index=True)
    best = cand[np.sort(first)]  # keeps the score order
    best = best[~np.isin(cells[best], occupied)]
    if max_new is not None:
        best = best[: max(0, max_new)]
    return best
