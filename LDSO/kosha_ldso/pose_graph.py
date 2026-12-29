"""Pose graph over the keyframes (GTSAM): how loop closures correct the
trajectory.

LDSO closes loops in a pose graph on top of its windowed optimization, because
a window that marginalizes old states cannot take a constraint to a keyframe it
no longer holds. The same structure is used here:

  * one Pose3 variable per keyframe;
  * a BetweenFactor between consecutive keyframes: their relative pose from
    the visual-inertial smoother;
  * an attitude factor per keyframe: roll and pitch are observable from
    gravity, so the pose graph may only move a keyframe in position and
    heading (4 degrees of freedom);
  * a BetweenFactor per loop closure: the relative pose
    measured by matching the two keyframes;
  * a prior on the first keyframe.

LDSO optimizes similarities (Sim3) because a monocular camera drifts in scale.
With a stereo baseline and an IMU the scale is observable, so the poses here
are rigid (SE3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import gtsam
import numpy as np
from gtsam.symbol_shorthand import X

from .gtsam_compat import AttitudeFactorPose3


@dataclass
class PoseGraphConfig:
    # relative pose of consecutive keyframes (per step)
    odom_rot_sigma: float = 0.005  # rad
    odom_trans_sigma: float = 0.02  # m
    # loop closure measurement (PnP on stereo/multi-view landmarks)
    loop_rot_sigma: float = 0.01  # rad
    loop_trans_sigma: float = 0.05  # m
    # Loop factors are plain least squares: a loop that corrects a lot of
    # drift starts with a residual of many sigmas, and a robust loss would
    # switch off exactly those (on the synthetic drift of
    # tests/test_estimator_synthetic.py Cauchy removed about 3 % of a 1.1 m
    # error, Huber 45 %, least squares 80 %). Wrong loops are rejected before
    # they get here (MAGSAC++, PnP, gravity check) and after the optimization:
    # a loop whose whitened residual (6 dimensions) stays above this value
    # contradicts the other loops and is dropped. A wrong loop with no correct
    # loop near it cannot be found this way.
    loop_max_residual: float = 6.0
    attitude_sigma: float = 0.01  # rad, roll and pitch from the smoother
    max_iterations: int = 50


@dataclass
class Loop:
    old: int  # keyframe index j
    new: int  # keyframe index i
    T_old_new: np.ndarray  # 4x4, body j <- body i
    matches: int = 0  # LightGlue matches
    verified: int = 0  # MAGSAC++ inliers
    inliers: int = 0  # PnP inliers
    shift_m: float = 0.0  # how far the loop moved keyframe i
    residual: float = 0.0  # whitened, after the optimization
    rejected: bool = False  # inconsistent with the other loops


class PoseGraph:
    def __init__(self, cfg: PoseGraphConfig = None):
        self.cfg = cfg or PoseGraphConfig()
        self.vio: List[np.ndarray] = []  # keyframe poses of the smoother
        self.loops: List[Loop] = []
        self._opt: List[np.ndarray] = []  # optimized poses of keyframes 0.._anchor
        self._anchor = -1
        self.num_optimizations = 0

    def __len__(self) -> int:
        return len(self.vio)

    def set_vio_pose(self, k: int, T_w_b: np.ndarray) -> None:
        """Latest smoother estimate of keyframe k (k <= number of keyframes)."""
        if k == len(self.vio):
            self.vio.append(T_w_b.copy())
        else:
            self.vio[k] = T_w_b.copy()
        if self._anchor < 0:
            self._opt, self._anchor = [self.vio[0].copy()], 0

    def pose(self, k: int) -> np.ndarray:
        """Loop-corrected pose of keyframe k. Keyframes added after the last
        optimization follow the smoother from the last optimized keyframe."""
        if k <= self._anchor:
            return self._opt[k]
        a = self._anchor
        return self._opt[a] @ np.linalg.inv(self.vio[a]) @ self.vio[k]

    def positions(self) -> np.ndarray:
        return np.array([self.pose(k)[:3, 3] for k in range(len(self.vio))])

    def add_loop(self, loop: Loop) -> None:
        before = self.pose(loop.new)[:3, 3].copy()
        self.loops.append(loop)
        self.optimize()
        loop.shift_m = float(np.linalg.norm(self.pose(loop.new)[:3, 3] - before))

    def optimize(self) -> None:
        """Optimize; drop the loops that do not fit afterwards and repeat."""
        for _ in range(3):
            if not self._optimize_once():
                break

    def _optimize_once(self) -> bool:
        """Returns True if a loop was rejected (the result is then stale)."""
        n = len(self.vio)
        loops = [l for l in self.loops if not l.rejected]
        if n < 2 or not loops:
            if self.num_optimizations and n:
                # all loops were rejected: back to the smoother's trajectory
                self._opt, self._anchor = [self.vio[0].copy()], 0
            return False
        cfg = self.cfg
        graph = gtsam.NonlinearFactorGraph()
        values = gtsam.Values()
        odom = gtsam.noiseModel.Diagonal.Sigmas(
            np.array([cfg.odom_rot_sigma] * 3 + [cfg.odom_trans_sigma] * 3))
        loop_noise = gtsam.noiseModel.Diagonal.Sigmas(
            np.array([cfg.loop_rot_sigma] * 3 + [cfg.loop_trans_sigma] * 3))
        attitude = gtsam.noiseModel.Isotropic.Sigma(2, cfg.attitude_sigma)
        up = gtsam.Unit3(np.array([0.0, 0.0, 1.0]))

        graph.add(gtsam.PriorFactorPose3(
            X(0), gtsam.Pose3(self.vio[0]),
            gtsam.noiseModel.Diagonal.Sigmas(np.array([1e-4] * 3 + [1e-4] * 3))))
        inv_prev = None
        for k in range(n):
            T = self.vio[k]
            values.insert(X(k), gtsam.Pose3(self.pose(k)))
            graph.add(AttitudeFactorPose3(X(k), up, attitude, gtsam.Unit3(T[2, :3].copy())))
            if k > 0:
                graph.add(gtsam.BetweenFactorPose3(X(k - 1), X(k), gtsam.Pose3(inv_prev @ T), odom))
            inv_prev = np.linalg.inv(T)
        factors = []
        for loop in loops:
            factors.append(gtsam.BetweenFactorPose3(
                X(loop.old), X(loop.new), gtsam.Pose3(loop.T_old_new), loop_noise))
            graph.add(factors[-1])

        params = gtsam.LevenbergMarquardtParams()
        params.setMaxIterations(cfg.max_iterations)
        result = gtsam.LevenbergMarquardtOptimizer(graph, values, params).optimize()
        self._opt = [result.atPose3(X(k)).matrix() for k in range(n)]
        self._anchor = n - 1
        self.num_optimizations += 1

        # error() is half the squared whitened residual
        worst, worst_loop = 0.0, None
        for loop, factor in zip(loops, factors):
            loop.residual = float(np.sqrt(2.0 * factor.error(result)))
            if loop.residual > worst:
                worst, worst_loop = loop.residual, loop
        if worst > cfg.loop_max_residual:
            worst_loop.rejected = True  # one at a time: it distorts the others
            return True
        return False
