"""Geometry helpers of the detector-free front end (numpy, scipy and OpenCV
only, so that they can be tested without a GPU).

* ``transfer_points``  moves arbitrary points from one image to the other
  with the displacement of the semi-dense matches around them. A detector-free
  matcher has no keypoints that repeat from frame to frame, so a track cannot
  be continued "on its keypoint"; it is continued with the motion the matches
  around it agree on.
* ``essential_8point``, ``sampson_px``  linear essential matrix and the
  first-order point-to-epipolar-line distance, used to turn the inlier set a
  network proposes into a geometric test with a threshold in pixels.
* ``magsac_essential``  MAGSAC++ on calibrated coordinates (the check of
  versions 1-3), kept as the fallback of the learned outlier filter.
* ``new_track_corners``, ``drop_duplicates``  where tracks start and when two
  of them have merged.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
from scipy.spatial import cKDTree


def transfer_points(
    points: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    radius: float = 24.0,
    k: int = 12,
    min_support: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict where `points` (N,2) of image A are in image B from matches
    src (M,2) in A -> dst (M,2) in B.

    Each point moves by the median displacement of its up to `k` nearest
    matches within `radius` pixels. The median ignores single wrong matches
    and averages the quantization of coarse matches (a grid of 8 px gives
    about 1 px after the median over 12 neighbours); the result is a starting
    value for sub-pixel refinement, not a measurement.

    Returns (predicted positions (N,2), number of matches used (N,)). Points
    with fewer than `min_support` matches nearby get support 0."""
    n = len(points)
    pred = np.zeros((n, 2), dtype=np.float64)
    support = np.zeros(n, dtype=np.int64)
    if n == 0 or len(src) == 0:
        return pred, support

    points = np.asarray(points, dtype=np.float64)
    kk = int(min(k, len(src)))
    dist, idx = cKDTree(src).query(points, k=kk, distance_upper_bound=radius)
    if kk == 1:
        dist, idx = dist[:, None], idx[:, None]
    valid = np.isfinite(dist)  # missing neighbours come back as inf
    idx = np.where(valid, idx, 0)
    disp = (np.asarray(dst, dtype=np.float64) - np.asarray(src, dtype=np.float64))[idx]
    disp[~valid] = np.nan
    support = valid.sum(axis=1)
    ok = support >= max(1, min_support)
    if ok.any():
        pred[ok] = points[ok] + np.nanmedian(disp[ok], axis=1)
    support[~ok] = 0
    return pred, support


# ------------------------------------------------------------ epipolar ------


def _hartley(x: np.ndarray):
    mean = x.mean(axis=0)
    scale = np.sqrt(2.0) / max(np.linalg.norm(x - mean, axis=1).mean(), 1e-12)
    T = np.array([[scale, 0.0, -scale * mean[0]], [0.0, scale, -scale * mean[1]], [0.0, 0.0, 1.0]])
    return (x - mean) * scale, T


def essential_8point(xa: np.ndarray, xb: np.ndarray) -> Optional[np.ndarray]:
    """Least-squares essential matrix E with xb^T E xa = 0 from at least 8
    matches in calibrated coordinates (x/z, y/z). None if it cannot be
    computed."""
    if len(xa) < 8:
        return None
    a, Ta = _hartley(np.asarray(xa, dtype=np.float64))
    b, Tb = _hartley(np.asarray(xb, dtype=np.float64))
    A = np.stack(
        [b[:, 0] * a[:, 0], b[:, 0] * a[:, 1], b[:, 0],
         b[:, 1] * a[:, 0], b[:, 1] * a[:, 1], b[:, 1],
         a[:, 0], a[:, 1], np.ones(len(a))], axis=1)
    try:
        _, _, vt = np.linalg.svd(A, full_matrices=False)
        F = Tb.T @ vt[-1].reshape(3, 3) @ Ta
        u, s, vt = np.linalg.svd(F)
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(s).all() or s[0] <= 0.0:
        return None
    # nearest essential matrix: two equal singular values and a zero
    return u @ np.diag([1.0, 1.0, 0.0]) @ vt


def sampson_px(E: np.ndarray, xa: np.ndarray, xb: np.ndarray, focal: float) -> np.ndarray:
    """First-order distance [px] of calibrated matches to the epipolar
    geometry E (xb^T E xa = 0)."""
    a = np.concatenate([xa, np.ones((len(xa), 1))], axis=1)
    b = np.concatenate([xb, np.ones((len(xb), 1))], axis=1)
    Ea = a @ E.T
    Etb = b @ E
    num = np.einsum("ni,ni->n", b, Ea) ** 2
    den = Ea[:, 0] ** 2 + Ea[:, 1] ** 2 + Etb[:, 0] ** 2 + Etb[:, 1] ** 2
    return np.sqrt(num / np.maximum(den, 1e-18)) * focal


def geometric_inliers(
    xa: np.ndarray,
    xb: np.ndarray,
    proposed: np.ndarray,
    focal: float,
    threshold_px: float,
    refits: int = 2,
    min_points: int = 16,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Turn a proposed inlier set (from a network) into a geometric decision:
    fit E to the proposed matches, keep every match within `threshold_px` of
    it, and refit on those. Returns (E, inliers); E is None when the proposal
    is too small to fit a model."""
    inliers = np.asarray(proposed, dtype=bool).copy()
    E = None
    for _ in range(max(1, refits)):
        if int(inliers.sum()) < min_points:
            return None, np.zeros(len(xa), dtype=bool)
        E = essential_8point(xa[inliers], xb[inliers])
        if E is None:
            return None, np.zeros(len(xa), dtype=bool)
        inliers = sampson_px(E, xa, xb, focal) < threshold_px
    return E, inliers


def magsac_essential(
    xa: np.ndarray,
    xb: np.ndarray,
    focal: float,
    threshold_px: float,
    confidence: float = 0.999,
    max_iters: int = 500,
) -> Optional[np.ndarray]:
    """MAGSAC++ essential matrix on calibrated coordinates. Returns the inlier
    mask, or None when no model was found."""
    if len(xa) < 8:
        return None
    cv2.setRNGSeed(0)  # same random samples on every run
    try:
        E, mask = cv2.findEssentialMat(
            np.ascontiguousarray(xa, dtype=np.float64),
            np.ascontiguousarray(xb, dtype=np.float64),
            cameraMatrix=np.eye(3),
            method=cv2.USAC_MAGSAC,
            prob=confidence,
            threshold=threshold_px / focal,
            maxIters=max_iters,
        )
    except cv2.error:
        return None
    if E is None or mask is None or len(mask) != len(xa):
        return None
    return mask.ravel().astype(bool)


# -------------------------------------------------------------- tracks ------


def new_track_corners(
    image_u8: np.ndarray,
    occupied_points: np.ndarray,
    grid_size: int,
    border: int = 8,
    quality: float = 0.01,
    max_corners: int = 2000,
) -> np.ndarray:
    """Positions for new tracks: the strongest corner (Shi-Tomasi) of every
    grid cell that holds no track yet, refined to sub-pixel. Corners are used
    because optical flow localizes them in both directions."""
    h, w = image_u8.shape[:2]
    corners = cv2.goodFeaturesToTrack(
        image_u8, maxCorners=max_corners, qualityLevel=quality,
        minDistance=max(3.0, grid_size / 4.0), blockSize=5,
    )
    if corners is None:
        return np.zeros((0, 2), dtype=np.float64)
    try:
        corners = cv2.cornerSubPix(
            image_u8, corners.astype(np.float32), (3, 3), (-1, -1),
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
    except cv2.error:
        pass
    pts = corners.reshape(-1, 2).astype(np.float64)  # strongest first
    inside = (
        (pts[:, 0] >= border) & (pts[:, 0] <= w - 1 - border)
        & (pts[:, 1] >= border) & (pts[:, 1] <= h - 1 - border)
    )
    pts = pts[inside]
    if len(pts) == 0:
        return pts

    cols = int(np.ceil(w / grid_size))

    def cell_of(p):
        return (p[:, 1] // grid_size).astype(np.int64) * cols + (p[:, 0] // grid_size).astype(np.int64)

    cells = cell_of(pts)
    _, first = np.unique(cells, return_index=True)  # strongest corner per cell
    best = np.sort(first)
    if len(occupied_points) > 0:
        best = best[~np.isin(cells[best], np.unique(cell_of(np.asarray(occupied_points))))]
    return pts[best]


def drop_duplicates(points: np.ndarray, priority: np.ndarray, min_distance: float = 2.0) -> np.ndarray:
    """Tracks that have drifted onto the same image point observe the same
    landmark twice. Returns a keep mask; of two points closer than
    `min_distance` the one with the smaller `priority` value (the older
    track) stays."""
    n = len(points)
    keep = np.ones(n, dtype=bool)
    if n < 2:
        return keep
    pairs = cKDTree(points).query_pairs(min_distance, output_type="ndarray")
    if len(pairs) == 0:
        return keep
    order = np.argsort(priority, kind="stable")
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n)
    # go through the points from the oldest; a point is dropped when an older
    # kept point is within the distance
    neighbours = [[] for _ in range(n)]
    for a, b in pairs:
        neighbours[a].append(b)
        neighbours[b].append(a)
    for i in order:
        if any(keep[j] and rank[j] < rank[i] for j in neighbours[i]):
            keep[i] = False
    return keep
