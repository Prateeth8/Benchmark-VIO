"""Loop closing after the run: pose-graph optimization of the keyframes.

AirSLAM builds the map without closing loops and closes them afterwards (its
map refinement). The loop detector of version 3 (core/src/loop_detector.cc)
writes the loop closures it finds with MixVPR to loop_closures.csv; this module
applies them to the trajectory:

    nodes   keyframe poses (camera in the world)
    edges   consecutive keyframes: their relative pose in the estimate
            loop closures: the relative pose measured by the loop detector
    solve   least squares over all keyframe poses, first keyframe fixed,
            Huber loss so that a wrong loop closure cannot bend the trajectory

Every frame then moves with the keyframe it follows.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from .evaluation import Trajectory


@dataclass
class Loop:
    t_old_ns: int
    t_new_ns: int
    R: np.ndarray  # (3,3) rotation of the new camera in the old camera
    t: np.ndarray  # (3,)
    similarity: float
    pnp_inliers: int
    drift: float


def load_loops(path: str) -> List[Loop]:
    """loop_closures.csv of AirSLAM (times in seconds)."""
    loops: List[Loop] = []
    if not Path(path).is_file():
        return loops
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                quat = [float(row[k]) for k in ("qx", "qy", "qz", "qw")]
                loops.append(Loop(
                    t_old_ns=int(round(float(row["time_old"]) * 1e9)),
                    t_new_ns=int(round(float(row["time_new"]) * 1e9)),
                    R=Rotation.from_quat(quat).as_matrix(),
                    t=np.array([float(row[k]) for k in ("tx", "ty", "tz")]),
                    similarity=float(row["similarity"]),
                    pnp_inliers=int(float(row["pnp_inliers"])),
                    drift=float(row["drift_m"]),
                ))
            except (KeyError, ValueError):
                continue
    return loops


def _nearest(t_ns: np.ndarray, t: int, tol_ns: int = 1_000_000) -> int:
    i = int(np.clip(np.searchsorted(t_ns, t), 0, len(t_ns) - 1))
    if i > 0 and abs(int(t_ns[i - 1]) - t) < abs(int(t_ns[i]) - t):
        i -= 1
    return i if abs(int(t_ns[i]) - t) <= tol_ns else -1


def optimize_keyframes(
    keyframes: Trajectory,
    loops: List[Loop],
    odometry_sigma: Tuple[float, float] = (0.5, 0.02),
    loop_sigma: Tuple[float, float] = (1.0, 0.05),
) -> Tuple[Optional[Trajectory], int]:
    """Pose-graph optimization. Sigmas are (rotation [deg], translation [m])
    of one edge. Returns (corrected keyframes or None, number of loops used)."""
    n = len(keyframes)
    if n < 3:
        return None, 0
    R0 = Rotation.from_quat(keyframes.quat).as_matrix()  # (n,3,3)
    p0 = keyframes.pos.copy()

    # edges: (i, j, R_ij, t_ij, weight_rotation, weight_translation)
    ei = list(range(n - 1))
    ej = list(range(1, n))
    R_meas = [R0[i].T @ R0[i + 1] for i in range(n - 1)]
    t_meas = [R0[i].T @ (p0[i + 1] - p0[i]) for i in range(n - 1)]
    w_rot = [1.0 / np.radians(odometry_sigma[0])] * (n - 1)
    w_trans = [1.0 / odometry_sigma[1]] * (n - 1)
    used = 0
    for loop in loops:
        i = _nearest(keyframes.t_ns, loop.t_old_ns)
        j = _nearest(keyframes.t_ns, loop.t_new_ns)
        if i < 0 or j < 0 or i == j:
            continue  # a keyframe that left the map (before the IMU initialization)
        ei.append(i)
        ej.append(j)
        R_meas.append(loop.R)
        t_meas.append(loop.t)
        w_rot.append(1.0 / np.radians(loop_sigma[0]))
        w_trans.append(1.0 / loop_sigma[1])
        used += 1
    if used == 0:
        return None, 0

    ei_a, ej_a = np.asarray(ei), np.asarray(ej)
    R_meas_a, t_meas_a = np.stack(R_meas), np.stack(t_meas)
    w_rot_a, w_trans_a = np.asarray(w_rot)[:, None], np.asarray(w_trans)[:, None]
    m = len(ei)

    def poses(x: np.ndarray):
        """Parameters: per keyframe a rotation increment (right-multiplied)
        and a position increment; the first keyframe has none."""
        d = np.zeros((n, 6))
        d[1:] = x.reshape(n - 1, 6)
        R = R0 @ Rotation.from_rotvec(d[:, :3]).as_matrix()
        return R, p0 + d[:, 3:]

    def residuals(x: np.ndarray) -> np.ndarray:
        R, p = poses(x)
        Ri_T = np.transpose(R[ei_a], (0, 2, 1))
        R_ij = Ri_T @ R[ej_a]
        t_ij = np.einsum("nij,nj->ni", Ri_T, p[ej_a] - p[ei_a])
        dR = np.transpose(R_meas_a, (0, 2, 1)) @ R_ij
        r_rot = Rotation.from_matrix(dR).as_rotvec() * w_rot_a
        r_trans = (t_ij - t_meas_a) * w_trans_a
        return np.concatenate([r_rot, r_trans], axis=1).ravel()

    # which parameters each residual depends on
    sparsity = lil_matrix((6 * m, 6 * (n - 1)), dtype=np.int8)
    for e in range(m):
        for node in (ei[e], ej[e]):
            if node == 0:
                continue
            sparsity[6 * e:6 * e + 6, 6 * (node - 1):6 * (node - 1) + 6] = 1

    solution = least_squares(
        residuals, np.zeros(6 * (n - 1)), jac_sparsity=sparsity, method="trf",
        loss="huber", f_scale=3.0, x_scale=1.0, max_nfev=60, verbose=0,
    )
    R, p = poses(solution.x)
    if not (np.isfinite(R).all() and np.isfinite(p).all()):
        return None, used
    return Trajectory(keyframes.t_ns.copy(), p, Rotation.from_matrix(R).as_quat()), used


def move_frames(frames: Trajectory, keyframes_old: Trajectory, keyframes_new: Trajectory) -> Trajectory:
    """Apply to every frame the correction of the keyframe it follows (the last
    keyframe at or before it; the first keyframe for earlier frames)."""
    Ro = Rotation.from_quat(keyframes_old.quat).as_matrix()
    Rn = Rotation.from_quat(keyframes_new.quat).as_matrix()
    # T_new * T_old^-1 per keyframe
    Rc = Rn @ np.transpose(Ro, (0, 2, 1))
    tc = keyframes_new.pos - np.einsum("nij,nj->ni", Rc, keyframes_old.pos)

    k = np.clip(np.searchsorted(keyframes_old.t_ns, frames.t_ns, side="right") - 1,
                0, len(keyframes_old) - 1)
    Rf = Rotation.from_quat(frames.quat).as_matrix()
    R = Rc[k] @ Rf
    p = np.einsum("nij,nj->ni", Rc[k], frames.pos) + tc[k]
    return Trajectory(frames.t_ns.copy(), p, Rotation.from_matrix(R).as_quat())
