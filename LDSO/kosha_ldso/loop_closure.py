"""Loop closure between keyframes.

LDSO finds loop candidates with a bag of words over ORB descriptors, matches
ORB features, estimates the relative pose with PnP RANSAC on the keyframe's
points and adds the result to its pose graph. Here the same steps use the
learned front end:

  1. candidates: older keyframes near the current one in the (loop-corrected)
     estimate. The search radius grows with the distance walked since the
     candidate, i.e. with the drift that can have accumulated;
  2. matching: LightGlue on the DISK features of the two keyframes, verified
     with an essential matrix from MAGSAC++ (frontend.match_loop);
  3. relative pose: PnP RANSAC between the landmarks of the old keyframe
     (triangulated by the back end from the stereo head / several views) and
     their matches in the new image;
  4. checks: enough inliers, and the two keyframes must agree on the direction
     of gravity through the estimated relative rotation (roll and pitch are
     observable with an IMU, so a wrong match shows up there);
  5. the relative pose goes into the pose graph (pose_graph.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

from .pose_graph import Loop, PoseGraph


@dataclass
class LoopConfig:
    enable: bool = True
    min_time_gap_s: float = 10.0
    min_keyframe_gap: int = 40
    search_radius_m: float = 3.0
    drift_ratio: float = 0.03  # radius grows by this fraction of the path walked since
    max_candidates: int = 3
    candidate_spacing: int = 10  # keyframes between two candidates
    match_threshold_px: float = 2.0  # MAGSAC++ on the LightGlue matches
    min_verified: int = 40  # MAGSAC++ inliers
    min_pnp_inliers: int = 25
    pnp_reproj_px: float = 3.0
    pnp_iterations: int = 300
    max_gravity_deg: float = 5.0
    cooldown: int = 5  # keyframes skipped after an accepted loop


@dataclass
class KeyframeRecord:
    index: int
    frame: int
    t_ns: int
    feats: dict  # kpts (N,2) f32, desc (N,D) f16, ids (N,), size
    points_b: np.ndarray  # (N,3) landmark of each detection in the body frame, NaN if none


@dataclass
class LoopAttempt:
    new: int
    old: int
    distance_m: float
    matches: int = 0
    verified: int = 0
    with_landmark: int = 0
    inliers: int = 0
    gravity_deg: float = float("nan")
    accepted: bool = False


class LoopCloser:
    def __init__(self, rig, pose_graph: PoseGraph, match_fn: Callable,
                 cfg: Optional[LoopConfig] = None):
        """match_fn(feats_old, feats_new, threshold_px) -> (idx_old, idx_new,
        number of matches); LearnedFrontend.match_loop."""
        self.rig = rig
        self.cfg = cfg or LoopConfig()
        self.graph = pose_graph
        self.match_fn = match_fn
        self.keyframes: Dict[int, KeyframeRecord] = {}
        self.attempts: List[LoopAttempt] = []
        self._path = [0.0]  # distance walked up to each keyframe (smoother)
        self._last_loop = -10**9
        self.K0 = rig.camera_matrix(0)

    def add_keyframe(self, record: KeyframeRecord) -> None:
        self.keyframes[record.index] = record
        k = record.index
        if k > 0:
            step = np.linalg.norm(self.graph.vio[k][:3, 3] - self.graph.vio[k - 1][:3, 3])
            self._path.append(self._path[-1] + float(step))

    def update_points(self, k: int, det_index: np.ndarray, points_b: np.ndarray) -> None:
        """Landmarks of keyframe k (body frame) for the detections `det_index`."""
        if k in self.keyframes and len(det_index):
            self.keyframes[k].points_b[det_index] = points_b

    # ----------------------------------------------------------- detection --

    def candidates(self, i: int) -> List[tuple]:
        cfg = self.cfg
        last = i - cfg.min_keyframe_gap
        if last < 0:
            return []
        pos = self.graph.positions()
        t_i = self.keyframes[i].t_ns
        out = []
        dist = np.linalg.norm(pos[: last + 1] - pos[i], axis=1)
        radius = cfg.search_radius_m + cfg.drift_ratio * (self._path[i] - np.asarray(self._path[: last + 1]))
        for j in np.argsort(dist):
            j = int(j)
            if dist[j] > radius[j]:
                continue
            if (t_i - self.keyframes[j].t_ns) * 1e-9 < cfg.min_time_gap_s:
                continue
            if any(abs(j - c) < cfg.candidate_spacing for c, _ in out):
                continue
            out.append((j, float(dist[j])))
            if len(out) >= cfg.max_candidates:
                break
        return out

    def verify(self, j: int, i: int, distance: float) -> Optional[Loop]:
        cfg = self.cfg
        old, new = self.keyframes[j], self.keyframes[i]
        attempt = LoopAttempt(new=i, old=j, distance_m=distance)
        self.attempts.append(attempt)

        idx_old, idx_new, attempt.matches = self.match_fn(old.feats, new.feats, cfg.match_threshold_px)
        attempt.verified = int(len(idx_old))
        if attempt.verified < cfg.min_verified:
            return None

        has = np.isfinite(old.points_b[idx_old]).all(axis=1)
        attempt.with_landmark = int(has.sum())
        if attempt.with_landmark < cfg.min_pnp_inliers:
            return None
        obj = np.ascontiguousarray(old.points_b[idx_old[has]], dtype=np.float64)
        img = np.ascontiguousarray(new.feats["kpts"][idx_new[has]], dtype=np.float64)

        cv2.setRNGSeed(0)
        try:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                obj, img, self.K0, None, iterationsCount=cfg.pnp_iterations,
                reprojectionError=cfg.pnp_reproj_px, confidence=0.999)
        except cv2.error:
            return None
        if not ok or inliers is None:
            return None
        inliers = inliers.ravel()
        attempt.inliers = int(len(inliers))
        if attempt.inliers < cfg.min_pnp_inliers:
            return None
        try:
            ok, rvec, tvec = cv2.solvePnP(obj[inliers], img[inliers], self.K0, None, rvec, tvec,
                                          useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        except cv2.error:
            return None
        if not ok:
            return None

        T_ci_bj = np.eye(4)  # cam0 of the new keyframe <- body of the old one
        T_ci_bj[:3, :3] = cv2.Rodrigues(rvec)[0]
        T_ci_bj[:3, 3] = np.asarray(tvec).ravel()
        T_bi_bj = self.rig.T_b_c[0] @ T_ci_bj
        T_bj_bi = np.linalg.inv(T_bi_bj)

        # gravity seen from both keyframes (third row of R_w_b is "up" in the body)
        up_j = self.graph.vio[j][2, :3]
        up_i = self.graph.vio[i][2, :3]
        cos = float(np.clip(up_i @ (T_bi_bj[:3, :3] @ up_j), -1.0, 1.0))
        attempt.gravity_deg = float(np.degrees(np.arccos(cos)))
        if attempt.gravity_deg > cfg.max_gravity_deg:
            return None

        attempt.accepted = True
        return Loop(old=j, new=i, T_old_new=T_bj_bi, matches=attempt.matches,
                    verified=attempt.verified, inliers=attempt.inliers)

    def detect(self, i: int) -> List[Loop]:
        """Look for loops of keyframe i; accepted ones are added to the pose
        graph, which is optimized once."""
        cfg = self.cfg
        if not cfg.enable or i - self._last_loop <= cfg.cooldown:
            return []
        found = []
        for j, distance in self.candidates(i):
            loop = self.verify(j, i, distance)
            if loop is not None:
                found.append(loop)
        if found:
            before = self.graph.pose(i)[:3, 3].copy()
            self.graph.loops.extend(found)
            self.graph.optimize()
            shift = float(np.linalg.norm(self.graph.pose(i)[:3, 3] - before))
            for loop in found:
                loop.shift_m = shift
            self._last_loop = i
        return found
