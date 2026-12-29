"""Optional track continuation with pyramidal Lucas-Kanade optical flow
(kosha_vio/klt.py of Basalt-VIO-Kosha, version 3). Tracks LightGlue does not
match are followed from the previous image and pass the same MAGSAC++ model as
the matches. Off by default; only numpy and OpenCV are used here."""
import cv2
import numpy as np


def track_points(prev_image, cur_image, points, window=21, levels=3,
                 fb_threshold_px=0.7, border=4.0):
    """Follow `points` (N,2) [px] from prev_image to cur_image (uint8, same
    size). A point is accepted only if tracking it back returns to within
    `fb_threshold_px` of where it started and it stays `border` pixels inside
    the image. Returns (positions (N,2) float64, accepted (N,) bool)."""
    n = len(points)
    out = np.zeros((n, 2), dtype=np.float64)
    ok = np.zeros(n, dtype=bool)
    if n == 0 or prev_image is None or prev_image.shape != cur_image.shape:
        return out, ok
    p0 = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 1, 2)
    params = dict(winSize=(window, window), maxLevel=levels,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
                  minEigThreshold=1e-4)
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_image, cur_image, p0, None, **params)
    if p1 is None:
        return out, ok
    back, st2, _ = cv2.calcOpticalFlowPyrLK(cur_image, prev_image, p1, None, **params)
    if back is None:
        return out, ok
    p1 = p1.reshape(-1, 2).astype(np.float64)
    fb = np.linalg.norm(back.reshape(-1, 2) - p0.reshape(-1, 2), axis=1)
    h, w = cur_image.shape[:2]
    ok = ((st1.ravel() > 0) & (st2.ravel() > 0) & np.isfinite(p1).all(axis=1)
          & (fb < fb_threshold_px)
          & (p1[:, 0] >= border) & (p1[:, 0] <= w - 1 - border)
          & (p1[:, 1] >= border) & (p1[:, 1] <= h - 1 - border))
    out[ok] = p1[ok]
    return out, ok


def merge_with_detections(tracked, detections, taken, snap_px=1.5):
    """Relate optical-flow points (K,2) to the detections (N,2) of the frame;
    `taken` (N,) marks detections that already belong to a track.

    Returns (action (K,), detection index (K,)): action 1 = the point sits on a
    free detection, continue there; 0 = no detection nearby, continue at the
    optical-flow position; -1 = duplicate of another track, drop it."""
    k = len(tracked)
    action = np.zeros(k, dtype=np.int64)
    index = np.full(k, -1, dtype=np.int64)
    if k == 0 or len(detections) == 0:
        return action, index
    d = np.linalg.norm(tracked[:, None, :] - detections[None, :, :], axis=2)
    nearest = d.argmin(axis=1)
    dist = d[np.arange(k), nearest]
    taken = np.asarray(taken, dtype=bool).copy()
    for i in np.argsort(dist, kind='stable'):  # closest pairs first
        if dist[i] > snap_px:
            break
        j = nearest[i]
        if taken[j]:
            action[i] = -1
        else:
            action[i], index[i] = 1, j
            taken[j] = True
    return action, index
