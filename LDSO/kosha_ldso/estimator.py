"""Tracks + IMU in, poses out: keyframe selection, the visual-inertial
smoother, loop closure and the pose graph. No images and no networks here, so
this part runs (and is tested) on a CPU with synthetic tracks.

    tracks (cam0, cam1) ─┐
                         ├─> keyframe? ─ yes ─> VioBackend (GTSAM fixed-lag smoother)
    IMU ─ preintegration ┘        │                 │ keyframe poses, landmarks
                                  no                ▼
                                  │            LoopCloser ─> PoseGraph (GTSAM)
                                  ▼                 │ loop-corrected keyframe poses
                       pose predicted from the      ▼
                       last keyframe by the IMU ─> trajectory of every frame
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from .backend import BackendConfig, KeyframeState, UpdateInfo, VioBackend
from .calibration import Rig
from .imu import ImuData, attitude_from_accel
from .loop_closure import KeyframeRecord, LoopCloser, LoopConfig
from .pose_graph import PoseGraph, PoseGraphConfig


@dataclass
class KeyframeConfig:
    min_gap: int = 2  # frames between keyframes, at least
    max_gap: int = 6  # ... and at most
    parallax_px: float = 15.0  # median motion of the shared tracks
    min_shared: float = 0.6  # fraction of the last keyframe's tracks still seen


@dataclass
class FrameResult:
    frame: int
    t_ns: int
    keyframe: int  # index of the keyframe the pose refers to
    is_keyframe: bool
    T_w_b: np.ndarray  # pose at the time of the frame (smoother, not loop-corrected)
    info: Optional[UpdateInfo] = None
    loops: int = 0


class Estimator:
    def __init__(
        self,
        rig: Rig,
        imu: ImuData,
        backend_cfg: Optional[BackendConfig] = None,
        keyframe_cfg: Optional[KeyframeConfig] = None,
        loop_cfg: Optional[LoopConfig] = None,
        graph_cfg: Optional[PoseGraphConfig] = None,
        match_fn: Optional[Callable] = None,
    ):
        """match_fn: LearnedFrontend.match_loop; without it loops are not closed."""
        self.rig = rig
        self.imu = imu
        self.kf_cfg = keyframe_cfg or KeyframeConfig()
        self.backend = VioBackend(rig, backend_cfg)
        self.graph = PoseGraph(graph_cfg)
        loop_cfg = loop_cfg or LoopConfig()
        if loop_cfg.min_keyframe_gap <= self.backend.cfg.lag:
            loop_cfg.min_keyframe_gap = self.backend.cfg.lag + 1
        self.closer = (LoopCloser(rig, self.graph, match_fn, loop_cfg)
                       if match_fn is not None and loop_cfg.enable else None)

        self._pim = None
        self._last_t: Optional[int] = None
        self._last_kf_frame = 0
        self._kf_ids = np.zeros(0, dtype=np.int64)
        self._kf_pts = np.zeros((0, 2))
        self._frame = 0
        # per frame: time, keyframe it hangs on, pose relative to that keyframe
        self.frame_t: List[int] = []
        self.frame_kf: List[int] = []
        self.frame_rel: List[np.ndarray] = []
        self.kf_frames: List[int] = []
        self.gravity_std = float("nan")

    # ------------------------------------------------------------ keyframes --

    def _is_keyframe(self, ids0: np.ndarray, pts0: np.ndarray) -> bool:
        cfg = self.kf_cfg
        gap = self._frame - self._last_kf_frame
        if gap < cfg.min_gap:
            return False
        if gap >= cfg.max_gap or len(self._kf_ids) == 0:
            return True
        _, a, b = np.intersect1d(ids0, self._kf_ids, return_indices=True)
        if len(a) < cfg.min_shared * len(self._kf_ids):
            return True
        motion = np.linalg.norm(pts0[a] - self._kf_pts[b], axis=1)
        return bool(np.median(motion) > cfg.parallax_px)

    def _register_keyframe(self, state: KeyframeState, obs, feats_fn) -> int:
        k = state.index
        ids0, pts0 = np.asarray(obs[0], dtype=np.int64), np.asarray(obs[1], dtype=np.float64)
        self._last_kf_frame = self._frame
        self._kf_ids, self._kf_pts = ids0.copy(), pts0.reshape(-1, 2).copy()
        self.kf_frames.append(self._frame)
        for j in self.backend.window():
            self.graph.set_vio_pose(j, self.backend.states[j].T_w_b)
        if self.closer is None:
            return 0
        feats = feats_fn() if feats_fn is not None else None
        if feats is not None:
            self.closer.add_keyframe(KeyframeRecord(
                index=k, frame=self._frame, t_ns=state.t_ns, feats=feats,
                points_b=np.full((len(feats["kpts"]), 3), np.nan)))
        for j in self.backend.window():
            rec = self.closer.keyframes.get(j)
            if rec is not None:
                idx, pts = self.backend.landmarks_in_body(j, rec.feats["ids"])
                self.closer.update_points(j, idx, pts)
        if feats is None:
            return 0
        return len(self.closer.detect(k))

    # ---------------------------------------------------------------- frame --

    def add_frame(self, t_ns: int, obs, feats_fn: Optional[Callable] = None) -> Optional[FrameResult]:
        """obs: (ids0, pts0, ids1, pts1) from the front end. feats_fn returns
        the loop features of this frame (called for keyframes only).
        Returns None for frames the IMU does not cover."""
        t_ns = int(t_ns)
        ids0 = np.asarray(obs[0], dtype=np.int64)
        pts0 = np.asarray(obs[1], dtype=np.float64).reshape(-1, 2)

        if self._last_t is None:
            if t_ns < self.imu.t_ns[0] or t_ns > self.imu.t_ns[-1]:
                self._frame += 1
                return None
            accel, self.gravity_std = self.imu.mean_accel(t_ns)
            state = self.backend.initialize(t_ns, attitude_from_accel(accel), obs)
            self._pim = self.backend.make_pim(state)
            self._last_t = t_ns
            loops = self._register_keyframe(state, obs, feats_fn)
            result = FrameResult(self._frame, t_ns, 0, True, state.T_w_b.copy(), loops=loops)
            rel = np.eye(4)
        else:
            if t_ns > self.imu.t_ns[-1] or t_ns <= self._last_t:
                self._frame += 1
                return None
            self.imu.integrate_into(self._pim, self._last_t, t_ns)
            self._last_t = t_ns
            last = self.backend.states[self.backend.newest]
            if self._is_keyframe(ids0, pts0):
                state, info = self.backend.add_keyframe(t_ns, self._pim, obs)
                self._pim = self.backend.make_pim(state)
                loops = self._register_keyframe(state, obs, feats_fn)
                result = FrameResult(self._frame, t_ns, state.index, True, state.T_w_b.copy(),
                                     info=info, loops=loops)
                rel = np.eye(4)
            else:
                predicted = self._pim.predict(last.nav_state(), last.bias()).pose().matrix()
                rel = np.linalg.inv(last.T_w_b) @ predicted
                result = FrameResult(self._frame, t_ns, last.index, False, predicted)

        self.frame_t.append(t_ns)
        self.frame_kf.append(result.keyframe)
        self.frame_rel.append(rel)
        self._frame += 1
        return result

    def finish(self) -> None:
        """Final pose-graph optimization with the final smoother poses."""
        for j in self.backend.window():
            if j < len(self.graph):
                self.graph.set_vio_pose(j, self.backend.states[j].T_w_b)
        self.backend.finish()
        self.graph.optimize()

    # -------------------------------------------------------------- outputs --

    def trajectory(self, loop_corrected: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pose of every frame: (t_ns (N,), positions (N,3), quaternions xyzw
        (N,4)), world <- IMU. Without `loop_corrected` it is the output of the
        visual-inertial smoother alone."""
        n = len(self.frame_t)
        T = np.zeros((n, 4, 4))
        for f in range(n):
            k = self.frame_kf[f]
            base = self.graph.pose(k) if loop_corrected else self.backend.states[k].T_w_b
            T[f] = base @ self.frame_rel[f]
        quat = Rotation.from_matrix(T[:, :3, :3]).as_quat() if n else np.zeros((0, 4))
        return np.asarray(self.frame_t, dtype=np.int64), T[:, :3, 3].copy(), quat

    def save_states_csv(self, path: str) -> None:
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["keyframe", "frame", "t_ns", "px", "py", "pz", "qx", "qy", "qz", "qw",
                        "vx", "vy", "vz", "bgx", "bgy", "bgz", "bax", "bay", "baz"])
            for k, frame in enumerate(self.kf_frames):
                s = self.backend.states[k]
                q = Rotation.from_matrix(s.T_w_b[:3, :3]).as_quat()
                w.writerow([k, frame, s.t_ns] + [f"{v:.9f}" for v in (
                    *s.T_w_b[:3, 3], *q, *s.vel, *s.bias_gyro, *s.bias_acc)])

    def save_loops_csv(self, path: str) -> None:
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["new_keyframe", "old_keyframe", "new_t_ns", "old_t_ns", "distance_m",
                        "lightglue_matches", "magsac_inliers", "with_landmark", "pnp_inliers",
                        "gravity_deg", "accepted", "shift_m", "graph_residual",
                        "rejected_by_graph"])
            if self.closer is None:
                return
            times = {k: self.backend.states[k].t_ns for k in range(len(self.kf_frames))}
            loops = {(l.new, l.old): l for l in self.graph.loops}
            for a in self.closer.attempts:
                loop = loops.get((a.new, a.old))
                w.writerow([a.new, a.old, times[a.new], times[a.old], f"{a.distance_m:.3f}",
                            a.matches, a.verified, a.with_landmark, a.inliers,
                            f"{a.gravity_deg:.2f}", int(a.accepted)]
                           + ([f"{loop.shift_m:.3f}", f"{loop.residual:.2f}", int(loop.rejected)]
                              if loop else ["", "", ""]))
