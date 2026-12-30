"""Pieces of the point front end that need no network: the observations of
one image and the rule that starts new tracks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class PointObservations:
    ids: np.ndarray  # (N,) int64 track ids
    points: np.ndarray  # (N,2) float64 pixel positions
    ages: np.ndarray  # (N,) int64 number of images the track has been seen in
    num_detected: int = 0
    num_matched: int = 0  # matches to the previous image
    num_tracked: int = 0  # of those, inliers of the essential matrix
    num_new: int = 0
    ransac_used: bool = False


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
