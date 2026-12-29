"""Keyframe initializer: keyframe selection with a sliding-window visual
overlap check, visual place recognition and loop-closure candidates.

    frame ──> overlap with the sliding window of recent keyframes
                │  low overlap (or too long since the last keyframe)
                ▼
            new keyframe ──> MixVPR global descriptor ──> keyframe database
                                      │
                                      ▼  nearest older keyframes
                             loop-closure candidates
                                      │
                                      ▼  LightGlue + MAGSAC++ on the stored
                             verified / rejected     DISK features

Visual overlap between a frame and a keyframe is the fraction of the
keyframe's tracks still observed in the frame. The front end gives every
track a persistent id, so this is exact and costs nothing.

The sliding window serves two purposes: a frame only becomes a keyframe when
it overlaps too little with *every* keyframe in the window, and keyframes in
the window are never loop candidates (they are the current neighbourhood, not
a revisit).

This module produces loop-closure *candidates*. The pipeline turns the
verified ones into relative poses (loop.py) and gives them to the pose graph
of the GTSAM back end.

No dependency on torch: the descriptor and the geometric check are passed in
as functions, so the logic can be tested on its own.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class KeyframeConfig:
    # --- keyframe selection ---------------------------------------------------
    window_size: int = 10  # keyframes in the sliding window
    overlap_thresh: float = 0.35  # new keyframe below this overlap with the window
    min_gap_frames: int = 5  # never closer than this to the last keyframe
    max_gap_frames: int = 30  # always a keyframe after this many frames
    min_tracks: int = 20  # frames with fewer tracks wait (unless max gap)

    # --- loop-closure candidates ----------------------------------------------
    top_k: int = 3  # candidates per keyframe
    similarity_thresh: float = 0.35  # cosine similarity of the descriptors
    min_time_gap_s: float = 15.0  # a revisit is at least this much older
    nms_keyframes: int = 10  # keep one candidate per stretch of neighbours
    verify: bool = True  # geometric check of the candidates
    min_inliers: int = 30  # MAGSAC++ inliers for a verified candidate


@dataclass
class Keyframe:
    kf_id: int
    frame: int
    t_ns: int
    num_tracks: int
    overlap: float  # overlap with the window when it was selected
    reason: str  # first | overlap | max_gap
    track_ids: np.ndarray = field(repr=False, default=None)
    features: Any = field(repr=False, default=None)  # local features (opaque)


@dataclass
class LoopCandidate:
    query_kf: int
    query_frame: int
    query_t_ns: int
    match_kf: int
    match_frame: int
    match_t_ns: int
    rank: int
    similarity: float
    matches: int = -1  # LightGlue matches, -1 = not checked
    inliers: int = -1  # MAGSAC++ inliers, -1 = not checked
    verified: bool = False


@dataclass
class KeyframeDecision:
    is_keyframe: bool = False
    overlap: float = 0.0  # best overlap with the window
    kf_id: int = -1
    candidates: List[LoopCandidate] = field(default_factory=list)

    @property
    def num_verified(self) -> int:
        return sum(c.verified for c in self.candidates)


def track_overlap(frame_ids: np.ndarray, keyframe_ids: np.ndarray) -> float:
    """Fraction of the keyframe's tracks that the frame still observes."""
    if len(keyframe_ids) == 0:
        return 0.0
    return float(np.isin(keyframe_ids, frame_ids).sum()) / float(len(keyframe_ids))


class KeyframeInitializer:
    def __init__(
        self,
        cfg: Optional[KeyframeConfig] = None,
        verify_fn: Optional[Callable[[Any, Any], Tuple[int, int]]] = None,
        clock: Callable[[], float] = time.perf_counter,
    ):
        """verify_fn(query_features, match_features) -> (matches, inliers)."""
        self.cfg = cfg or KeyframeConfig()
        self.verify_fn = verify_fn
        self.clock = clock

        self.keyframes: List[Keyframe] = []
        self.candidates: List[LoopCandidate] = []
        self.window: Deque[Keyframe] = deque(maxlen=max(1, self.cfg.window_size))
        self._db: Optional[np.ndarray] = None  # (capacity, D) descriptors
        self._t_ns: List[int] = []
        self.verify_errors = 0
        # Wall time per stage [s], summed over all frames.
        self.timings: Dict[str, float] = {"vpr": 0.0, "loop_verify": 0.0}

    # ------------------------------------------------------------ selection --

    def _select(self, frame: int, ids: np.ndarray, sudden: bool) -> Tuple[str, float]:
        """Returns (reason, overlap); reason is empty if this is no keyframe."""
        cfg = self.cfg
        if not self.keyframes:
            return "first", 0.0
        overlap = max(track_overlap(ids, kf.track_ids) for kf in self.window)
        gap = frame - self.keyframes[-1].frame
        if gap >= cfg.max_gap_frames:
            return "max_gap", overlap
        if gap < cfg.min_gap_frames:
            return "", overlap
        # blurred or nearly empty frames make poor keyframes: wait for a
        # better one (the max gap above bounds the wait)
        if sudden or len(ids) < cfg.min_tracks:
            return "", overlap
        if overlap < cfg.overlap_thresh:
            return "overlap", overlap
        return "", overlap

    # ------------------------------------------------------------- database --

    def _append_descriptor(self, desc: np.ndarray, t_ns: int) -> None:
        n = len(self._t_ns)
        if self._db is None:
            self._db = np.zeros((256, desc.shape[0]), dtype=np.float32)
        elif n == self._db.shape[0]:
            grown = np.zeros((2 * n, self._db.shape[1]), dtype=np.float32)
            grown[:n] = self._db
            self._db = grown
        self._db[n] = desc
        self._t_ns.append(int(t_ns))

    def _retrieve(self, desc: np.ndarray, t_ns: int) -> List[Tuple[int, float]]:
        """Older keyframes most similar to `desc`: [(kf_id, similarity)].
        Must be called before the query itself is added to the database."""
        cfg = self.cfg
        n = len(self._t_ns)
        # Keyframes are in time order, so the eligible ones are a prefix:
        # outside the sliding window and old enough to be a revisit.
        limit = n - len(self.window)
        t_max = t_ns - int(cfg.min_time_gap_s * 1e9)
        limit = min(limit, int(np.searchsorted(np.asarray(self._t_ns), t_max, side="right")))
        if limit <= 0 or cfg.top_k <= 0:
            return []

        sims = self._db[:limit] @ desc
        picked: List[Tuple[int, float]] = []
        for j in np.argsort(-sims, kind="stable"):
            s = float(sims[j])
            if s < cfg.similarity_thresh or len(picked) >= cfg.top_k:
                break
            # neighbouring keyframes show the same place: keep the best one
            if any(abs(int(j) - p) <= cfg.nms_keyframes for p, _ in picked):
                continue
            picked.append((int(j), s))
        return picked

    # ----------------------------------------------------------------- step --

    def step(
        self,
        frame: int,
        t_ns: int,
        track_ids: np.ndarray,
        sudden_motion: bool,
        describe: Callable[[], np.ndarray],
        features: Callable[[], Any] = lambda: None,
    ) -> KeyframeDecision:
        """Process one frame.

        track_ids: ids of the tracks observed in cam0 of this frame.
        describe: returns the global descriptor (D,) of this frame, unit norm.
        features: returns the local features of this frame for verify_fn.
        Both are only called if the frame becomes a keyframe.
        """
        cfg = self.cfg
        ids = np.asarray(track_ids, dtype=np.int64)
        reason, overlap = self._select(int(frame), ids, bool(sudden_motion))
        decision = KeyframeDecision(overlap=overlap)
        if not reason:
            return decision

        t0 = self.clock()
        desc = np.asarray(describe(), dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(desc))
        if not np.isfinite(norm) or norm < 1e-12:
            return decision  # unusable descriptor: not a keyframe
        desc = desc / norm
        feats = features()
        self.timings["vpr"] += self.clock() - t0

        kf = Keyframe(
            kf_id=len(self.keyframes), frame=int(frame), t_ns=int(t_ns),
            num_tracks=int(len(ids)), overlap=overlap, reason=reason,
            track_ids=ids.copy(), features=feats,
        )

        t0 = self.clock()
        for rank, (j, sim) in enumerate(self._retrieve(desc, kf.t_ns)):
            m = self.keyframes[j]
            cand = LoopCandidate(
                query_kf=kf.kf_id, query_frame=kf.frame, query_t_ns=kf.t_ns,
                match_kf=m.kf_id, match_frame=m.frame, match_t_ns=m.t_ns,
                rank=rank, similarity=sim,
            )
            if (cfg.verify and self.verify_fn is not None
                    and feats is not None and m.features is not None):
                try:
                    matches, inliers = self.verify_fn(feats, m.features)
                except Exception as exc:  # never lose a run to this check
                    self.verify_errors += 1
                    if self.verify_errors == 1:
                        print(f"\nloop candidate check failed ({type(exc).__name__}: "
                              f"{exc}); such candidates stay unverified")
                else:
                    cand.matches, cand.inliers = int(matches), int(inliers)
                    cand.verified = cand.inliers >= cfg.min_inliers
            decision.candidates.append(cand)
        self.timings["loop_verify"] += self.clock() - t0

        self._append_descriptor(desc, kf.t_ns)
        self.keyframes.append(kf)
        self.window.append(kf)
        self.candidates.extend(decision.candidates)
        decision.is_keyframe = True
        decision.kf_id = kf.kf_id
        return decision

    # -------------------------------------------------------------- outputs --

    def descriptors(self) -> np.ndarray:
        """(K, D) descriptors of all keyframes."""
        n = len(self._t_ns)
        return np.zeros((0, 0), np.float32) if self._db is None else self._db[:n].copy()

    def save_keyframes_csv(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            f.write("kf_id,frame,t_ns,num_tracks,overlap,reason\n")
            for k in self.keyframes:
                f.write(f"{k.kf_id},{k.frame},{k.t_ns},{k.num_tracks},"
                        f"{k.overlap:.4f},{k.reason}\n")

    def save_candidates_csv(
        self,
        path: str,
        est_dist_m: Optional[np.ndarray] = None,
        gt_dist_m: Optional[np.ndarray] = None,
    ) -> None:
        """One row per candidate. The optional arrays (one value per candidate,
        NaN = unknown) hold the distance between the two keyframes in the
        estimated and in the ground-truth trajectory."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        def cell(values, i):
            if values is None or not np.isfinite(values[i]):
                return ""
            return f"{values[i]:.4f}"

        with open(path, "w") as f:
            f.write("query_kf,query_frame,query_t_ns,match_kf,match_frame,match_t_ns,"
                    "rank,similarity,matches,inliers,verified,est_dist_m,gt_dist_m\n")
            for i, c in enumerate(self.candidates):
                f.write(
                    f"{c.query_kf},{c.query_frame},{c.query_t_ns},"
                    f"{c.match_kf},{c.match_frame},{c.match_t_ns},"
                    f"{c.rank},{c.similarity:.4f},{c.matches},{c.inliers},"
                    f"{int(c.verified)},{cell(est_dist_m, i)},{cell(gt_dist_m, i)}\n"
                )
