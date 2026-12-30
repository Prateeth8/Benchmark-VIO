"""PL-VIO's line tracker in Python: LSD segments, LBD descriptors, matching to
the previous image.

A port of ``LineFeatureTracker::readImage`` (``feature_tracker/src/
linefeature_tracker.cpp``) with the same OpenCV classes
(``cv2.line_descriptor``: ``LSDDetector``, ``BinaryDescriptor``,
``BinaryDescriptorMatcher``) and the same thresholds:

  * LSD with scale 2 and 2 octaves; segments of octave 0 that are at least
    30 px long are kept;
  * every segment is matched to its nearest LBD descriptor of the previous
    image; accepted if the Hamming distance is below 30 and both end points
    moved less than 60 px;
  * unmatched segments start new lines only while fewer than 50 are tracked.

Differences from the C++ node: the images are already undistorted (no remap),
and when several segments match the same previous line only the closest one
keeps its id (the node would publish the id twice and the estimator would use
the first).

The learned front end of Basalt-VIO-Kosha has no line part; lines stay with
PL-VIO's own method.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class LineConfig:
    equalize: bool = True  # CLAHE(3.0, 8x8), as the node does with equalize: 1
    lsd_scale: int = 2
    lsd_octaves: int = 2
    min_length: float = 30.0  # px
    max_descriptor_distance: float = 30.0  # MATCHES_DIST_THRESHOLD
    max_endpoint_shift: float = 60.0  # px
    min_tracked: int = 50  # new lines are added while fewer are tracked


@dataclass
class LineObservations:
    ids: np.ndarray  # (N,) int64
    segments: np.ndarray  # (N,4) float64: x_start, y_start, x_end, y_end [px]
    num_detected: int = 0
    num_tracked: int = 0
    num_new: int = 0


def assign_line_ids(
    query_to_train: np.ndarray,
    distance: np.ndarray,
    segments: np.ndarray,
    prev_segments: np.ndarray,
    prev_ids: np.ndarray,
    max_distance: float,
    max_shift: float,
) -> np.ndarray:
    """Ids of the current segments (-1: no match) from the nearest-descriptor
    matches. query_to_train[i]: index in the previous image (or -1)."""
    n = len(segments)
    ids = np.full(n, -1, dtype=np.int64)
    best = {}  # previous index -> (distance, current index)
    for i in range(n):
        j = int(query_to_train[i])
        if j < 0 or not distance[i] < max_distance:
            continue
        ds = segments[i, :2] - prev_segments[j, :2]
        de = segments[i, 2:] - prev_segments[j, 2:]
        if ds @ ds >= max_shift * max_shift or de @ de >= max_shift * max_shift:
            continue
        if j not in best or distance[i] < best[j][0]:
            best[j] = (float(distance[i]), i)
    for j, (_, i) in best.items():
        ids[i] = prev_ids[j]
    return ids


def _create(ld, cls, factory):
    flat = getattr(ld, f"{cls}_{factory}", None)
    if flat is not None:
        return flat()
    klass = getattr(ld, cls, None)
    if klass is not None and hasattr(klass, factory):
        return getattr(klass, factory)()
    raise RuntimeError(
        f"cv2.line_descriptor has no {cls}.{factory}; this is not the "
        "opencv-contrib-python-headless build (pip list | grep opencv)")


class LineTracker:
    def __init__(self, cfg: Optional[LineConfig] = None):
        self.cfg = cfg or LineConfig()
        if not hasattr(cv2, "line_descriptor"):
            raise RuntimeError(
                "this OpenCV build has no line_descriptor module; install "
                "opencv-contrib-python-headless (pip uninstall opencv-python-headless first)"
            )
        ld = cv2.line_descriptor
        # the factory's name differs between OpenCV builds
        self.lsd = _create(ld, "LSDDetector", "createLSDDetector")
        self.lbd = _create(ld, "BinaryDescriptor", "createBinaryDescriptor")
        self.matcher = ld.BinaryDescriptorMatcher()
        self.clahe = cv2.createCLAHE(3.0, (8, 8))
        self._prev_ids = np.zeros(0, dtype=np.int64)
        self._prev_segments = np.zeros((0, 4), dtype=np.float64)
        self._prev_desc: Optional[np.ndarray] = None
        self._next_id = 0
        self._first = True

    def process(self, gray: np.ndarray) -> LineObservations:
        cfg = self.cfg
        img = self.clahe.apply(gray) if cfg.equalize else gray

        keylines = self.lsd.detect(img, cfg.lsd_scale, cfg.lsd_octaves)
        segments = np.zeros((0, 4), dtype=np.float64)
        desc = np.zeros((0, 32), dtype=np.uint8)
        if len(keylines) > 0:
            keylines, all_desc = self.lbd.compute(img, keylines)
            sel = [
                i for i, k in enumerate(keylines)
                if k.octave == 0 and k.lineLength >= cfg.min_length
            ]
            if sel and all_desc is not None and len(all_desc) == len(keylines):
                segments = np.array(
                    [[keylines[i].startPointX, keylines[i].startPointY,
                      keylines[i].endPointX, keylines[i].endPointY] for i in sel],
                    dtype=np.float64,
                )
                desc = np.ascontiguousarray(all_desc[sel])
        n = len(segments)

        if self._first:
            # first image: every segment starts a line
            ids = np.arange(self._next_id, self._next_id + n, dtype=np.int64)
            self._next_id += n
            self._first = False
            num_tracked, num_new = 0, n
        else:
            ids = np.full(n, -1, dtype=np.int64)
            if n > 0 and self._prev_desc is not None and len(self._prev_desc) > 0:
                q2t = np.full(n, -1, dtype=np.int64)
                dist = np.full(n, np.inf)
                for m in self.matcher.match(desc, self._prev_desc):
                    q2t[m.queryIdx] = m.trainIdx
                    dist[m.queryIdx] = m.distance
                ids = assign_line_ids(
                    q2t, dist, segments, self._prev_segments, self._prev_ids,
                    cfg.max_descriptor_distance, cfg.max_endpoint_shift,
                )
            tracked = ids >= 0
            num_tracked = int(tracked.sum())
            new = np.nonzero(~tracked)[0]
            ids[new] = np.arange(self._next_id, self._next_id + new.size)
            self._next_id += int(new.size)  # ids are consumed as in the node
            if num_tracked < cfg.min_tracked:
                keep = np.concatenate([np.nonzero(tracked)[0], new])
                num_new = int(new.size)
            else:
                keep = np.nonzero(tracked)[0]
                num_new = 0
            ids, segments, desc = ids[keep], segments[keep], desc[keep]

        self._prev_ids, self._prev_segments, self._prev_desc = ids, segments, desc
        return LineObservations(
            ids=ids.copy(), segments=segments.copy(), num_detected=n,
            num_tracked=num_tracked, num_new=num_new,
        )
