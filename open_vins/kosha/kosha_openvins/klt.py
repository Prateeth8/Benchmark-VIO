"""Track continuation with pyramidal Lucas-Kanade optical flow.

A track ends in the learned front end as soon as DISK does not detect its
keypoint again or LightGlue does not match it, which happens to about one
track in six per frame. The landmarks then live for a few frames only and the
bundle adjustment gets short baselines. The points LightGlue did not match are
therefore followed with optical flow from the previous image (the method of
Basalt's original front end) and pass the same MAGSAC++ check as the matches.

Only numpy and OpenCV are used here.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


def track_points(
    prev_image: np.ndarray,
    cur_image: np.ndarray,
    points: np.ndarray,
    window: int = 21,
    levels: int = 3,
    fb_threshold_px: float = 0.7,
    border: float = 4.0,
    initial: Optional[np.ndarray] = None,
    max_deviation_px: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Follow `points` (N,2) [px] from prev_image to cur_image (uint8, same
    size). A point is accepted only if tracking it back returns to within
    `fb_threshold_px` of where it started (forward-backward check) and it
    stays `border` pixels inside the image.

    initial: (N,2) predicted positions in cur_image; the search starts there
    instead of at the old position (large motion is then no problem). With
    `max_deviation_px` > 0 a result further than that from its prediction is
    rejected (the flow locked onto something else).

    Returns (positions in cur_image (N,2) float64, accepted (N,) bool)."""
    n = len(points)
    out = np.zeros((n, 2), dtype=np.float64)
    ok = np.zeros(n, dtype=bool)
    if n == 0 or prev_image is None or prev_image.shape != cur_image.shape:
        return out, ok

    p0 = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 1, 2)
    params = dict(
        winSize=(window, window),
        maxLevel=levels,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        minEigThreshold=1e-4,
    )
    if initial is None:
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_image, cur_image, p0, None, **params)
    else:
        guess = np.ascontiguousarray(initial, dtype=np.float32).reshape(-1, 1, 2)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(
            prev_image, cur_image, p0, guess.copy(),
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **params)
    if p1 is None:
        return out, ok
    if initial is None:
        back, st2, _ = cv2.calcOpticalFlowPyrLK(cur_image, prev_image, p1, None, **params)
    else:
        # the way back starts at the old position, which is known
        back, st2, _ = cv2.calcOpticalFlowPyrLK(
            cur_image, prev_image, p1, p0.copy(),
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **params)
    if back is None:
        return out, ok

    p1 = p1.reshape(-1, 2).astype(np.float64)
    fb = np.linalg.norm(back.reshape(-1, 2) - p0.reshape(-1, 2), axis=1)
    h, w = cur_image.shape[:2]
    near = np.ones(n, dtype=bool)
    if initial is not None and max_deviation_px > 0.0:
        near = np.linalg.norm(p1 - np.asarray(initial, dtype=np.float64), axis=1) <= max_deviation_px
    ok = (
        near &
        (st1.ravel() > 0)
        & (st2.ravel() > 0)
        & np.isfinite(p1).all(axis=1)
        & (fb < fb_threshold_px)
        & (p1[:, 0] >= border)
        & (p1[:, 0] <= w - 1 - border)
        & (p1[:, 1] >= border)
        & (p1[:, 1] <= h - 1 - border)
    )
    out[ok] = p1[ok]
    return out, ok


def merge_with_detections(
    tracked: np.ndarray,
    detections: np.ndarray,
    taken: np.ndarray,
    snap_px: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Relate optical-flow points to the detections of the current frame.

    tracked: (K,2) positions from optical flow; detections: (N,2);
    taken: (N,) bool, detections that already belong to a track.

    Returns (action (K,) int, detection index (K,) int):
      action  1  the point sits on a free detection: continue the track there
                 (the track gets a fresh descriptor);
      action  0  no detection nearby: continue at the optical-flow position;
      action -1  the point sits on a detection of another track, or a second
                 point claims the same free detection: drop it (duplicate).
    """
    k = len(tracked)
    action = np.zeros(k, dtype=np.int64)
    index = np.full(k, -1, dtype=np.int64)
    if k == 0 or len(detections) == 0:
        return action, index

    d = np.linalg.norm(tracked[:, None, :] - detections[None, :, :], axis=2)
    nearest = d.argmin(axis=1)
    dist = d[np.arange(k), nearest]
    taken = np.asarray(taken, dtype=bool).copy()
    for i in np.argsort(dist, kind="stable"):  # closest pairs first
        if dist[i] > snap_px:
            break
        j = nearest[i]
        if taken[j]:
            action[i] = -1
        else:
            action[i], index[i] = 1, j
            taken[j] = True
    return action, index
