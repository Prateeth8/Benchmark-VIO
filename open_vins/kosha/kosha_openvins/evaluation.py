"""Trajectory evaluation against ground truth.

Metrics (each with RMSE, mean, median, std, min, max):
  ATE           position error [m] after rigid (or similarity) alignment of the
                estimate to the ground truth. This is the translation part of
                the absolute pose error (APE).
  APE_rotation  orientation error [deg] of the aligned poses.
  RTE           relative translation error [m] over a fixed time interval.
  RRE           relative rotation error [deg] over the same interval.

The estimate is interpolated at the ground-truth timestamps, so the two
trajectories do not need to share timestamps (only the clock).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class Trajectory:
    t_ns: np.ndarray  # (N,) int64
    pos: np.ndarray  # (N,3)
    quat: np.ndarray  # (N,4) xyzw

    def __len__(self) -> int:
        return len(self.t_ns)


def load_trajectory(path: str, fmt: str = "auto") -> Trajectory:
    """Read ``timestamp tx ty tz q...`` separated by spaces or commas.

    fmt "tum":   quaternion order qx qy qz qw (LaMAria pGT, TUM)
    fmt "euroc": quaternion order qw qx qy qz (EuRoC state_groundtruth csv)
    fmt "auto":  "euroc" if the header names q_RS_w first, otherwise "tum"
    Integer timestamps are nanoseconds, timestamps with a decimal point are
    seconds.
    """
    t_ns, rows = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                if fmt == "auto" and "q_RS_w" in line:
                    fmt = "euroc"
                continue
            tok = line.replace(",", " ").split()
            if len(tok) < 8:
                continue
            try:
                vals = [float(v) for v in tok[1:8]]
            except ValueError:
                continue  # header line without '#'
            ts = tok[0]
            if ts.lstrip("-").isdigit():
                t_ns.append(int(ts))  # integer: nanoseconds
            else:
                t_ns.append(int(round(float(ts) * 1e9)))  # float: seconds
            rows.append(vals)

    if not rows:
        raise ValueError(f"no poses found in {path}")

    data = np.asarray(rows, dtype=np.float64)
    quat = data[:, 3:7]
    if fmt == "euroc":
        quat = quat[:, [1, 2, 3, 0]]

    t = np.asarray(t_ns, dtype=np.int64)
    order = np.argsort(t, kind="stable")
    quat = quat[order] / np.linalg.norm(quat[order], axis=1, keepdims=True)
    return Trajectory(t[order], data[order, :3], quat)


def interpolate_poses(
    t_est: np.ndarray,
    p_est: np.ndarray,
    R_est: np.ndarray,
    t_query: np.ndarray,
    max_gap_ns: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimated poses at the query (GT) timestamps.

    The estimate and the GT are in general not sampled at the same instants,
    so the estimate is interpolated (position linearly, orientation on SO(3))
    between the two estimates around every query time. Queries outside the
    estimate's time span, or inside a gap longer than `max_gap_ns`, are
    dropped. Returns (indices into t_query, positions (M,3), rotations (M,3,3)).
    """
    if len(t_est) < 2 or len(t_query) == 0:
        return np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros((0, 3, 3))
    right = np.searchsorted(t_est, t_query, side="left")
    inside = (t_query >= t_est[0]) & (t_query <= t_est[-1])
    right = np.clip(right, 1, len(t_est) - 1)
    left = right - 1
    gap = t_est[right] - t_est[left]
    ok = inside & (gap > 0) & (gap <= max_gap_ns)
    idx = np.nonzero(ok)[0]
    if idx.size == 0:
        return np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros((0, 3, 3))
    left, right, gap = left[ok], right[ok], gap[ok]

    alpha = ((t_query[idx] - t_est[left]) / gap).astype(np.float64)
    pos = p_est[left] + alpha[:, None] * (p_est[right] - p_est[left])
    # R(alpha) = R_left * exp(alpha * log(R_left^T R_right))
    rel = np.transpose(R_est[left], (0, 2, 1)) @ R_est[right]
    step = Rotation.from_rotvec(alpha[:, None] * Rotation.from_matrix(rel).as_rotvec())
    rot = R_est[left] @ step.as_matrix()
    return idx, pos, rot


def umeyama(
    src: np.ndarray, dst: np.ndarray, with_scale: bool
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Least-squares s, R, t with dst ~ s * R @ src + t (Umeyama, 1991)."""
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var_s = (xs**2).sum() / len(src)
    scale = float(np.trace(np.diag(D) @ S) / var_s) if with_scale else 1.0
    t = mu_d - scale * R @ mu_s
    return scale, R, t


def body_rotation_offset(est: Trajectory, gt: Trajectory, align: str = "se3",
                         max_gap_ns: int = 200_000_000) -> np.ndarray:
    """4x4 transform (rotation only) between the body frame of the estimate and
    the body frame of the ground truth, for a ground truth given in a frame
    whose rotation to the estimate's is not known (e.g. the motion-capture
    marker frame of the TUM-VI bags). It is the mean of the rotation between
    the two over all matched poses, after the trajectory alignment; use it as
    `T_body_sensor` of `evaluate`. The lever arm between the frames is not
    estimated."""
    R_est = Rotation.from_quat(est.quat).as_matrix()
    ig, p_e, R_e = interpolate_poses(est.t_ns, est.pos, R_est, gt.t_ns, max_gap_ns)
    if len(ig) < 3:
        raise ValueError(f"only {len(ig)} GT poses overlap the estimate in time; check that both use the same clock")
    _, R, _ = umeyama(p_e, gt.pos[ig], with_scale=(align == "sim3"))
    R_g = Rotation.from_quat(gt.quat).as_matrix()[ig]
    M = (np.transpose(R @ R_e, (0, 2, 1)) @ R_g).sum(axis=0)
    U, _, Vt = np.linalg.svd(M)
    T = np.eye(4)
    T[:3, :3] = U @ np.diag([1.0, 1.0, float(np.linalg.det(U @ Vt))]) @ Vt
    return T


def _stats(err: np.ndarray) -> Dict[str, float]:
    if len(err) == 0:
        return {k: float("nan") for k in ("rmse", "mean", "median", "std", "min", "max")} | {"count": 0}
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mean": float(np.mean(err)),
        "median": float(np.median(err)),
        "std": float(np.std(err)),
        "min": float(np.min(err)),
        "max": float(np.max(err)),
        "count": int(len(err)),
    }


def _angle_deg(R: np.ndarray) -> np.ndarray:
    """Rotation angle [deg] of a stack of rotation matrices (N,3,3)."""
    return np.degrees(Rotation.from_matrix(R).magnitude())


@dataclass
class EvaluationResult:
    metrics: Dict[str, Dict[str, float]]
    units: Dict[str, str]
    scale: float
    R: np.ndarray  # alignment: gt ~ scale * R @ est + t
    t: np.ndarray
    num_matched: int
    num_estimated: int
    num_gt: int
    est_aligned: np.ndarray  # (N,3) all estimated positions in the GT frame
    est_t_ns: np.ndarray
    info: Dict[str, str] = field(default_factory=dict)

    def gt_to_estimate_frame(self, pts: np.ndarray) -> np.ndarray:
        """Map points from the GT frame into the estimate's world frame."""
        return (pts - self.t) @ self.R / self.scale


def evaluate(
    est: Trajectory,
    gt: Trajectory,
    T_body_sensor: Optional[np.ndarray] = None,
    align: str = "se3",
    max_gap_ns: int = 200_000_000,
    delta_s: float = 1.0,
) -> EvaluationResult:
    """Compare an estimated trajectory with ground truth.

    T_body_sensor: 4x4 transform applied on the right of every estimated pose
        so that it refers to the sensor the GT poses are expressed in (for
        example T_imu_cam0 when the estimate is world_from_imu and the GT is
        world_from_cam0).
    align: "se3" (rigid) or "sim3" (rigid + scale).
    max_gap_ns: the estimate is interpolated at the GT timestamps; GT poses
        that fall into a gap of the estimate longer than this are skipped.
    """
    R_est = Rotation.from_quat(est.quat).as_matrix()
    p_est = est.pos.copy()
    if T_body_sensor is not None:
        p_est = p_est + R_est @ T_body_sensor[:3, 3]
        R_est = R_est @ T_body_sensor[:3, :3]
    R_gt_all = Rotation.from_quat(gt.quat).as_matrix()

    ig, p_e, R_e = interpolate_poses(est.t_ns, p_est, R_est, gt.t_ns, max_gap_ns)
    if len(ig) < 3:
        raise ValueError(
            f"only {len(ig)} GT poses overlap the estimate in time (estimate "
            f"{est.t_ns[0] if len(est) else '-'}..{est.t_ns[-1] if len(est) else '-'} ns, "
            f"GT {gt.t_ns[0]}..{gt.t_ns[-1]} ns); check that both use the same clock"
        )
    p_g, R_g = gt.pos[ig], R_gt_all[ig]

    scale, R, t = umeyama(p_e, p_g, with_scale=(align == "sim3"))
    p_aligned = scale * p_est @ R.T + t

    # --- absolute errors -------------------------------------------------
    ate = np.linalg.norm(scale * p_e @ R.T + t - p_g, axis=1)
    ape_rot = _angle_deg(np.transpose(R_g, (0, 2, 1)) @ (R @ R_e))

    # --- relative errors over ~delta_s -----------------------------------
    tm = gt.t_ns[ig]
    delta_ns = int(delta_s * 1e9)
    j = np.searchsorted(tm, tm + delta_ns, side="left")
    i = np.arange(len(tm))
    ok = j < len(tm)
    i, j = i[ok], j[ok]
    ok = (tm[j] - tm[i]) <= 1.5 * delta_ns
    i, j = i[ok], j[ok]

    def rel(Rm, pm):
        # relative motion i -> j expressed in frame i
        Rij = np.transpose(Rm[i], (0, 2, 1)) @ Rm[j]
        pij = np.einsum("nji,nj->ni", Rm[i], pm[j] - pm[i])
        return Rij, pij

    Rg_rel, pg_rel = rel(R_g, p_g)
    Re_rel, pe_rel = rel(R_e, scale * p_e)
    rre = _angle_deg(np.transpose(Rg_rel, (0, 2, 1)) @ Re_rel)
    rte = np.linalg.norm(pe_rel - pg_rel, axis=1)

    metrics = {
        "ATE": _stats(ate),
        "APE_rotation": _stats(ape_rot),
        "RTE": _stats(rte),
        "RRE": _stats(rre),
    }
    units = {"ATE": "m", "APE_rotation": "deg", "RTE": "m", "RRE": "deg"}

    return EvaluationResult(
        metrics=metrics,
        units=units,
        scale=scale,
        R=R,
        t=t,
        num_matched=len(ig),
        num_estimated=len(est),
        num_gt=len(gt),
        est_aligned=p_aligned,
        est_t_ns=est.t_ns,
        info={"alignment": align, "relative_interval_s": f"{delta_s:g}"},
    )


DESCRIPTIONS = {
    "ATE": "absolute trajectory error = APE translation part, after alignment",
    "APE_rotation": "absolute pose error, rotation part, after alignment",
    "RTE": "relative translation error over the relative interval",
    "RRE": "relative rotation error over the relative interval",
}


def write_metrics_csv(result: EvaluationResult, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cols = ["rmse", "mean", "median", "std", "min", "max", "count"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "unit"] + cols + ["description"])
        for name, stats in result.metrics.items():
            w.writerow(
                [name, result.units[name]]
                + [f"{stats[c]:.6f}" if c != "count" else stats[c] for c in cols]
                + [DESCRIPTIONS[name]]
            )
        w.writerow([])
        w.writerow(["alignment", result.info["alignment"]])
        w.writerow(["gt_sensor", result.info.get("gt_sensor", "")])
        w.writerow(["alignment_scale", f"{result.scale:.6f}"])
        w.writerow(["relative_interval_s", result.info["relative_interval_s"]])
        w.writerow(["evaluated_gt_poses", result.num_matched])
        w.writerow(["estimated_poses", result.num_estimated])
        w.writerow(["gt_poses", result.num_gt])
