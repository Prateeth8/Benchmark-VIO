"""Where does a run fail? Compares a finished run with the ground truth piece
by piece and writes

    failure_report.txt     findings in plain text
    failure_segments.csv   one row per time segment (drift, scale, heading,
                           height, tracking, stereo, biases, flags)
    failure_plot.png       the same over time

The run folder needs estimate.txt; frame_stats.csv, states.csv, keyframes.csv
and loop_candidates.csv are used when present, so folders written by earlier
pipeline versions can be analysed as well.

What is measured
  * global: ATE with rigid and with similarity alignment; the scale between
    them says how much of the error is a wrong overall size;
  * a constant rotation between the estimated body frame and the GT body
    frame (a camera-IMU rotation error, a tilted gravity estimate or a GT that
    refers to another frame all show up here);
  * ATE of every prefix of the run, aligned on its own: when does it break?
  * per segment: drift of the relative motion (constant frame offset removed),
    split into horizontal / vertical / heading, the local scale, and what the
    front end and the IMU states did during that time;
  * loop-closure candidates: how many are true revisits, how many revisits
    were found, and how much drift they would have exposed.

Only numpy, scipy and matplotlib are used.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy.spatial.transform import Rotation

from .evaluation import Trajectory, interpolate_poses, load_trajectory, umeyama

GRAVITY = 9.81


# ------------------------------------------------------------------ helpers --


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def _col(rows: List[Dict[str, str]], name: str) -> Optional[np.ndarray]:
    """Numeric column, NaN for empty cells; None if the column is missing."""
    if not rows or name not in rows[0]:
        return None
    out = np.full(len(rows), np.nan)
    for i, r in enumerate(rows):
        v = r.get(name, "")
        if v not in ("", None):
            try:
                out[i] = float(v)
            except ValueError:
                pass
    return out


def _read_states(path: Path):
    """states.csv -> (t_ns, velocity, gyro bias, accel bias) or None."""
    if not path.is_file():
        return None
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if data.shape[0] == 0 or data.shape[1] < 17:
        return None
    return data[:, 0].astype(np.int64), data[:, 8:11], data[:, 11:14], data[:, 14:17]


def _rmse(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x) ** 2))) if len(x) else float("nan")


def _angle_deg(R: np.ndarray) -> np.ndarray:
    return np.degrees(Rotation.from_matrix(R).magnitude())


def _med(x) -> float:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else float("nan")


def _fmt(v: float, digits: int = 2, unit: str = "") -> str:
    return f"{v:.{digits}f}{unit}" if np.isfinite(v) else "-"


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 6 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return float("nan")
    ra = np.argsort(np.argsort(a[ok])).astype(np.float64)
    rb = np.argsort(np.argsort(b[ok])).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


# ----------------------------------------------------------------- analysis --


def analyse(
    est: Trajectory,
    gt: Trajectory,
    T_body_sensor: Optional[np.ndarray] = None,
    frame_stats: Optional[List[Dict[str, str]]] = None,
    states=None,
    keyframes: Optional[List[Dict[str, str]]] = None,
    candidates: Optional[List[Dict[str, str]]] = None,
    segment_s: float = 10.0,
    max_gap_ns: int = 200_000_000,
    loop_radius_m: float = 3.0,
    loop_min_time_gap_s: float = 15.0,
) -> Dict:
    """Returns a dict with 'summary', 'segments', 'series', 'findings'."""
    R_est = Rotation.from_quat(est.quat).as_matrix()
    p_est = est.pos.copy()
    if T_body_sensor is not None:
        p_est = p_est + R_est @ T_body_sensor[:3, 3]
        R_est = R_est @ T_body_sensor[:3, :3]
    R_gt_all = Rotation.from_quat(gt.quat).as_matrix()

    ig, p_e, R_e = interpolate_poses(est.t_ns, p_est, R_est, gt.t_ns, max_gap_ns)
    if len(ig) < 20:
        raise ValueError(f"only {len(ig)} GT poses overlap the estimate in time")
    p_g, R_g = gt.pos[ig], R_gt_all[ig]
    t_ns = gt.t_ns[ig]
    t = (t_ns - t_ns[0]) * 1e-9
    n = len(t)

    summary: Dict[str, float] = {}
    findings: List[str] = []

    # --- global alignment --------------------------------------------------
    _, R, tr = umeyama(p_e, p_g, with_scale=False)
    err_vec = p_e @ R.T + tr - p_g
    ate = np.linalg.norm(err_vec, axis=1)
    s3, R3, t3 = umeyama(p_e, p_g, with_scale=True)
    ate_sim3 = np.linalg.norm(s3 * p_e @ R3.T + t3 - p_g, axis=1)
    up = R[:, 2]  # the estimate's gravity axis (world z) in the GT frame
    vert = err_vec @ up
    horiz = np.linalg.norm(err_vec - vert[:, None] * up[None, :], axis=1)
    step = np.linalg.norm(np.diff(p_g, axis=0), axis=1)
    path = np.concatenate([[0.0], np.cumsum(step)])
    summary.update(
        duration_s=float(t[-1]),
        gt_path_m=float(path[-1]),
        ate_rmse_se3_m=_rmse(ate),
        ate_rmse_sim3_m=_rmse(ate_sim3),
        sim3_scale=float(s3),
        size_error_pct=float(100.0 * (1.0 / s3 - 1.0)),
        ate_horizontal_rmse_m=_rmse(horiz),
        ate_vertical_rmse_m=_rmse(vert),
        ate_pct_of_path=float(100.0 * _rmse(ate) / max(path[-1], 1e-9)),
    )

    # --- constant rotation between the two body frames ----------------------
    E = np.transpose(R_g, (0, 2, 1)) @ (R @ R_e)  # R_gtbody_estbody
    offset = Rotation.from_matrix(E).mean()
    # Drift in heading would leak into that mean. Relative rotations do not
    # see drift: with a constant offset D, rotvec_gt = D @ rotvec_est for the
    # rotation between any two times (the hand-eye relation).
    lag = max(int(round(1.0 / max(np.median(np.diff(t)), 1e-3))), 1)
    if n > 3 * lag:
        rg = Rotation.from_matrix(np.transpose(R_g[:-lag], (0, 2, 1)) @ R_g[lag:]).as_rotvec()
        re = Rotation.from_matrix(np.transpose(R_e[:-lag], (0, 2, 1)) @ R_e[lag:]).as_rotvec()
        turning = (np.linalg.norm(rg, axis=1) > np.radians(2.0)) & (t[lag:] - t[:-lag] < 1.5)
        if turning.sum() >= 30:
            offset = Rotation.align_vectors(rg[turning], re[turning])[0]
    off_m = offset.as_matrix()
    rot_err = _angle_deg(E)
    rot_err_free = _angle_deg(E @ off_m.T)
    summary.update(
        rot_err_median_deg=_med(rot_err),
        body_frame_offset_deg=float(np.degrees(offset.magnitude())),
        rot_err_median_without_offset_deg=_med(rot_err_free),
    )
    # error rotation in the world frame, split about / across gravity
    W = (R @ R_e) @ off_m.T @ np.transpose(R_g, (0, 2, 1))
    w = Rotation.from_matrix(W).as_rotvec()
    yaw_err = np.degrees(w @ up)
    tilt_err = np.degrees(np.linalg.norm(w - (w @ up)[:, None] * up[None, :], axis=1))
    summary.update(
        yaw_err_start_deg=_med(yaw_err[: max(n // 20, 1)]),
        yaw_err_end_deg=_med(yaw_err[-max(n // 20, 1):]),
        tilt_err_median_deg=_med(tilt_err),
    )

    # --- ATE of every prefix, aligned on its own -----------------------------
    edges = np.arange(0.0, t[-1] + 1e-9, segment_s)
    if t[-1] - edges[-1] > 0.3 * segment_s:
        edges = np.append(edges, t[-1] + 1e-6)
    else:
        edges[-1] = t[-1] + 1e-6
    prefix = []
    for end in edges[1:]:
        sel = t < end
        if sel.sum() < 10:
            prefix.append(float("nan"))
            continue
        _, Rp, tp = umeyama(p_e[sel], p_g[sel], with_scale=False)
        prefix.append(_rmse(np.linalg.norm(p_e[sel] @ Rp.T + tp - p_g[sel], axis=1)))
    prefix = np.asarray(prefix)

    # --- per-frame statistics, by time ---------------------------------------
    fs = frame_stats or []
    fs_t = _col(fs, "t_ns")
    fs_cols = {
        name: _col(fs, name)
        for name in ("tracked", "matched", "klt", "new", "stereo", "stereo_dense",
                     "track_age", "sudden_motion", "keyframe", "stereo_depth_m")
    }
    st_t = st_v = st_bg = st_ba = None
    if states is not None:
        st_t, st_v, st_bg, st_ba = states

    # --- segments ----------------------------------------------------------------
    segments: List[Dict] = []
    for k in range(len(edges) - 1):
        a, b = np.searchsorted(t, [edges[k], edges[k + 1]], side="left")
        if b - a < 5:
            continue
        b1 = b - 1
        seg_path = float(path[b1] - path[a])
        seg = dict(
            segment=k,
            t_start_s=float(t[a]),
            t_end_s=float(t[b1]),
            t_start_ns=int(t_ns[a]),
            t_end_ns=int(t_ns[b1]),
            gt_path_m=seg_path,
            gt_speed_mps=seg_path / max(t[b1] - t[a], 1e-9),
            ate_global_m=_rmse(ate[a:b]),
            ate_prefix_m=float(prefix[k]),
        )

        # relative motion over the segment, expressed with the orientation at
        # its start (constant frame offset removed): what dead reckoning adds
        Q = R_g[a] @ off_m @ R_e[a].T  # estimate world -> GT world at the start
        d = Q @ (p_e[b1] - p_e[a]) - (p_g[b1] - p_g[a])
        up_a = Q[:, 2]
        seg["drift_m"] = float(np.linalg.norm(d))
        seg["drift_pct"] = float(100.0 * np.linalg.norm(d) / seg_path) if seg_path > 0.5 else float("nan")
        seg["drift_vertical_m"] = float(d @ up_a)
        seg["drift_horizontal_m"] = float(np.linalg.norm(d - (d @ up_a) * up_a))
        rel_g = R_g[a].T @ R_g[b1]
        rel_e = off_m @ (R_e[a].T @ R_e[b1]) @ off_m.T
        rv = Rotation.from_matrix(rel_e @ rel_g.T).as_rotvec()  # in GT body frame a
        up_body = R_g[a].T @ up_a
        seg["heading_drift_deg"] = float(np.degrees(rv @ up_body))
        seg["tilt_drift_deg"] = float(np.degrees(np.linalg.norm(rv - (rv @ up_body) * up_body)))

        # local size and shape: the segment aligned on its own
        extent = float(np.linalg.norm(p_g[a:b].max(axis=0) - p_g[a:b].min(axis=0)))
        seg["scale_est_over_gt"] = float("nan")
        seg["ate_local_m"] = float("nan")
        if extent > 1.0:
            sl, _, _ = umeyama(p_e[a:b], p_g[a:b], with_scale=True)
            seg["scale_est_over_gt"] = float(1.0 / sl) if sl > 1e-6 else float("nan")
            _, Rl, tl = umeyama(p_e[a:b], p_g[a:b], with_scale=False)
            seg["ate_local_m"] = _rmse(np.linalg.norm(p_e[a:b] @ Rl.T + tl - p_g[a:b], axis=1))

        # what the front end did
        if fs_t is not None:
            sel = (fs_t >= t_ns[a]) & (fs_t <= t_ns[b1])
            for name, values in fs_cols.items():
                if values is None or not sel.any():
                    continue
                v = values[sel]
                if name in ("sudden_motion", "keyframe"):
                    seg[name + "_frames"] = int(np.nansum(v))
                else:
                    seg[name + "_median"] = _med(v)
            if fs_cols["tracked"] is not None and sel.any():
                seg["tracked_min"] = float(np.nanmin(fs_cols["tracked"][sel]))
            if fs_cols["stereo"] is not None and sel.any():
                seg["stereo_zero_frames"] = int(np.sum(fs_cols["stereo"][sel] == 0))
        # what the IMU states did
        if st_t is not None:
            sel = (st_t >= t_ns[a]) & (st_t <= t_ns[b1])
            if sel.sum() >= 2:
                seg["accel_bias_norm"] = float(np.linalg.norm(st_ba[sel].mean(axis=0)))
                seg["accel_bias_change"] = float(np.linalg.norm(st_ba[sel][-1] - st_ba[sel][0]))
                seg["gyro_bias_change_dps"] = float(
                    np.degrees(np.linalg.norm(st_bg[sel][-1] - st_bg[sel][0])))
                seg["est_speed_mps"] = float(np.linalg.norm(st_v[sel], axis=1).mean())

        flags = []
        if np.isfinite(seg["drift_pct"]) and seg["drift_pct"] > 2.0 and seg["drift_m"] > 0.15:
            flags.append("drift")
        sc = seg["scale_est_over_gt"]
        if np.isfinite(sc) and abs(sc - 1.0) > 0.03:
            flags.append("scale+" if sc > 1 else "scale-")
        if abs(seg["heading_drift_deg"]) > 1.0:
            flags.append("heading")
        if abs(seg["drift_vertical_m"]) > 0.10:
            flags.append("height")
        if seg.get("tracked_median", np.inf) < 80:
            flags.append("few-tracks")
        if seg.get("stereo_median", np.inf) < 10:
            flags.append("few-stereo")
        if seg.get("track_age_median", np.inf) < 5:
            flags.append("short-tracks")
        if seg.get("accel_bias_change", 0.0) > 0.05:
            flags.append("bias-jump")
        seg["flags"] = " ".join(flags)
        segments.append(seg)

    def seg_arr(name):
        return np.array([s.get(name, np.nan) for s in segments], dtype=np.float64)

    # --- loop candidates ---------------------------------------------------------
    loops: Dict[str, float] = {}
    cands = candidates or []
    if cands:
        ver = _col(cands, "verified") == 1
        gd, ed = _col(cands, "gt_dist_m"), _col(cands, "est_dist_m")
        loops["retrieved"] = len(cands)
        loops["verified"] = int(ver.sum())
        if gd is not None and ver.any() and np.isfinite(gd[ver]).any():
            okv = ver & np.isfinite(gd)
            true_v = okv & (gd < loop_radius_m)
            loops["verified_true"] = int(true_v.sum())
            loops["verified_false"] = int((okv & ~true_v).sum())
            loops["verified_gt_dist_median_m"] = _med(gd[okv])
            if ed is not None and true_v.any():
                gap = ed[true_v] - gd[true_v]
                loops["drift_seen_median_m"] = _med(gap)
                loops["drift_seen_max_m"] = float(np.nanmax(gap))
            qt = _col(cands, "query_t_ns")
            if true_v.any():
                loops["first_true_loop_s"] = float((np.nanmin(qt[true_v]) - t_ns[0]) * 1e-9)
        # rejected candidates that were true revisits
        if gd is not None:
            miss = (~ver) & np.isfinite(gd) & (gd < loop_radius_m)
            loops["rejected_but_true"] = int(miss.sum())
    kfs = keyframes or []
    kf_t = _col(kfs, "t_ns")
    if kf_t is not None and len(kf_t) > 1:
        # revisits according to the GT: an older keyframe close by, looking the
        # same way
        kf_t = kf_t.astype(np.int64)
        idx = np.clip(np.searchsorted(t_ns, kf_t), 0, n - 1)
        near_gt = np.abs(t_ns[idx] - kf_t) < max_gap_ns
        kp, kR = p_g[idx], R_g[idx]
        dist = np.linalg.norm(kp[:, None, :] - kp[None, :, :], axis=2)
        cosang = (np.einsum("iab,jab->ij", kR, kR) - 1.0) / 2.0
        gap_ok = (kf_t[:, None] - kf_t[None, :]) * 1e-9 >= loop_min_time_gap_s
        revisit = (dist < loop_radius_m) & (cosang > np.cos(np.radians(45.0))) & gap_ok
        revisit &= near_gt[:, None] & near_gt[None, :]
        is_revisit = revisit.any(axis=1)
        loops["keyframes"] = int(len(kf_t))
        loops["revisit_keyframes_gt"] = int(is_revisit.sum())
        if cands and is_revisit.any():
            ver = _col(cands, "verified") == 1
            gd = _col(cands, "gt_dist_m")
            qk = _col(cands, "query_kf")
            good = ver & np.isfinite(gd) & (gd < loop_radius_m) if gd is not None else ver
            found = np.zeros(len(kf_t), dtype=bool)
            kf_ids = _col(kfs, "kf_id")
            for q in np.unique(qk[good]):
                found |= kf_ids == q
            loops["revisit_keyframes_found"] = int((found & is_revisit).sum())

    # --- findings -------------------------------------------------------------------
    S = summary
    findings.append(
        f"ATE rmse {S['ate_rmse_se3_m']:.3f} m over {S['gt_path_m']:.0f} m "
        f"({S['ate_pct_of_path']:.2f} % of the path); horizontal {S['ate_horizontal_rmse_m']:.3f} m, "
        f"vertical {S['ate_vertical_rmse_m']:.3f} m."
    )
    size = S["size_error_pct"]
    if abs(size) > 1.5:
        findings.append(
            f"SCALE: the estimate is {abs(size):.1f} % too {'large' if size > 0 else 'small'} "
            f"overall; with the scale corrected the ATE would be {S['ate_rmse_sim3_m']:.3f} m "
            f"instead of {S['ate_rmse_se3_m']:.3f} m. Scale comes from the stereo baseline and "
            "the accelerometer: check stereo depth and the IMU weighting."
        )
    else:
        findings.append(f"Scale is right overall ({size:+.1f} %).")
    sc = seg_arr("scale_est_over_gt")
    if np.isfinite(sc).sum() >= 3:
        findings.append(
            f"Local scale (estimate / GT) per segment: median {_med(sc):.3f}, "
            f"range {np.nanmin(sc):.3f} .. {np.nanmax(sc):.3f}."
        )
    off = S["body_frame_offset_deg"]
    if off > 1.0:
        findings.append(
            f"FRAME: the estimated body frame is rotated by a constant {off:.2f} deg against "
            f"the GT body frame (orientation error {S['rot_err_median_deg']:.2f} deg, "
            f"{S['rot_err_median_without_offset_deg']:.2f} deg once that is removed). A constant "
            "offset is not drift: it comes from the camera-IMU rotation, from a gravity "
            "direction tilted by an accelerometer bias, or from GT poses that refer to "
            "another frame. It also inflates RTE and RRE."
        )
    yaw = S["yaw_err_end_deg"] - S["yaw_err_start_deg"]
    findings.append(
        f"Heading drifted {yaw:+.2f} deg from start to end; tilt error (roll/pitch) "
        f"median {S['tilt_err_median_deg']:.2f} deg."
    )
    if np.isfinite(prefix).any():
        good = prefix < max(0.15, 2.0 * np.nanmin(prefix))
        last_good = int(np.nonzero(~good)[0][0]) if (~good).any() else len(prefix)
        if last_good < len(prefix):
            findings.append(
                f"WHEN: the ATE of the run so far stays below "
                f"{max(0.15, 2.0 * np.nanmin(prefix)):.2f} m until t = {edges[last_good]:.0f} s "
                f"and reaches {prefix[-1]:.2f} m at the end. First segments after that: "
                + ", ".join(
                    f"{s['t_start_s']:.0f}-{s['t_end_s']:.0f} s [{s['flags'] or 'no flag'}]"
                    for s in segments[last_good:last_good + 3])
                + "."
            )
    dm = seg_arr("drift_m")
    if len(segments):
        order = np.argsort(-np.nan_to_num(dm))[: min(5, len(segments))]
        findings.append("Worst segments by drift of the relative motion:")
        for i in order:
            s = segments[i]
            findings.append(
                f"   {s['t_start_s']:5.0f}-{s['t_end_s']:<5.0f} s  drift {s['drift_m']:.2f} m "
                f"({_fmt(s['drift_pct'], 1)} % of {s['gt_path_m']:.1f} m; horizontal "
                f"{s['drift_horizontal_m']:.2f}, vertical {s['drift_vertical_m']:+.2f} m, heading "
                f"{s['heading_drift_deg']:+.2f} deg, scale {_fmt(s['scale_est_over_gt'], 3)}, "
                f"tracked {_fmt(s.get('tracked_median', np.nan), 0)}, stereo "
                f"{_fmt(s.get('stereo_median', np.nan), 0)})  [{s['flags']}]"
            )
        corr = {}
        for name in ("gt_speed_mps", "tracked_median", "stereo_median", "track_age_median",
                     "sudden_motion_frames", "stereo_zero_frames", "accel_bias_change"):
            c = _spearman(seg_arr("drift_pct"), seg_arr(name))
            if np.isfinite(c):
                corr[name] = c
        if corr:
            findings.append(
                "Drift per segment goes with (rank correlation, -1..1; few segments, "
                "so only values beyond about 0.5 mean something): "
                + ", ".join(f"{k} {v:+.2f}" for k, v in sorted(corr.items(), key=lambda kv: -abs(kv[1])))
            )
            summary.update({f"corr_drift_{k}": v for k, v in corr.items()})
    vsum = float(np.nansum(seg_arr("drift_vertical_m")))
    if abs(vsum) > 0.3:
        findings.append(
            f"HEIGHT: the vertical drift of the segments adds up to {vsum:+.2f} m "
            "(accelerometer bias / gravity direction)."
        )
    if st_t is not None and len(st_t) > 40:
        half = st_ba[len(st_ba) // 2:]
        ba = half.mean(axis=0)
        bg = np.degrees(st_bg[len(st_bg) // 2:].mean(axis=0))
        summary.update(accel_bias_norm=float(np.linalg.norm(ba)),
                       gyro_bias_norm_dps=float(np.linalg.norm(bg)))
        line = (f"IMU biases (second half): accelerometer [{ba[0]:+.3f} {ba[1]:+.3f} {ba[2]:+.3f}] "
                f"m/s^2 (norm {np.linalg.norm(ba):.3f}), gyroscope [{bg[0]:+.3f} {bg[1]:+.3f} "
                f"{bg[2]:+.3f}] deg/s.")
        if np.linalg.norm(ba) > 0.2:
            line += (f" BIAS: {np.linalg.norm(ba):.2f} m/s^2 is large; it tilts gravity by up to "
                     f"{np.degrees(np.arctan(np.linalg.norm(ba) / GRAVITY)):.1f} deg until it is "
                     "estimated. The LaMAria IMU file is raw (not rectified); compare with "
                     "check_calibration.py.")
        findings.append(line)
    ta = fs_cols.get("track_age")
    if ta is not None and np.isfinite(ta).any():
        summary["track_age_median_frames"] = _med(ta)
        findings.append(f"Tracks: median age {_med(ta):.0f} frames"
                        + (f", {np.nanmean(fs_cols['klt']):.0f} per frame continued by optical flow"
                           if fs_cols.get("klt") is not None else "") + ".")
    elif fs_cols.get("tracked") is not None and fs_cols.get("new") is not None:
        tr, nw = np.nanmean(fs_cols["tracked"]), np.nanmean(fs_cols["new"])
        if nw > 0:
            life = (tr + nw) / nw
            summary["track_life_frames"] = float(life)
            findings.append(
                f"Tracks: {tr:.0f} continued and {nw:.0f} started per frame, so a track lives "
                f"about {life:.1f} frames" + (" (SHORT: the bundle adjustment gets little parallax)."
                                              if life < 10 else "."))
    if loops:
        summary.update({f"loop_{k}": v for k, v in loops.items()})
        line = f"Loop candidates: {loops.get('retrieved', 0)} retrieved, {loops.get('verified', 0)} verified"
        if "verified_true" in loops:
            line += (f"; of the verified, {loops['verified_true']} are true revisits "
                     f"(< {loop_radius_m:g} m in the GT) and {loops['verified_false']} are not")
        if "revisit_keyframes_gt" in loops:
            line += (f". The GT has {loops['revisit_keyframes_gt']} keyframes that revisit a place "
                     f"(of {loops['keyframes']})")
            if "revisit_keyframes_found" in loops:
                line += f"; {loops['revisit_keyframes_found']} of them got a true verified candidate"
        if "drift_seen_median_m" in loops:
            line += (f". At the true loops the estimate is off by median "
                     f"{loops['drift_seen_median_m']:.2f} m (max {loops['drift_seen_max_m']:.2f} m): "
                     "this is what a loop-closure correction could remove there")
        if "first_true_loop_s" in loops:
            line += f"; first true loop at t = {loops['first_true_loop_s']:.0f} s"
        findings.append(line + ". (Candidates are reported only; they do not change the trajectory.)")
        if loops.get("verified_false", 0) > 0:
            findings.append(
                f"LOOPS: {loops['verified_false']} verified candidates are wrong; they must be "
                "filtered before loop closures may correct the trajectory.")

    series = dict(t=t, ate=ate, yaw_err=yaw_err, vert=vert, edges=edges, prefix=prefix,
                  fs_t=None if fs_t is None else (fs_t - t_ns[0]) * 1e-9,
                  tracked=fs_cols.get("tracked"), stereo=fs_cols.get("stereo"))
    if cands and _col(cands, "verified") is not None:
        ver = _col(cands, "verified") == 1
        series["loop_t"] = (_col(cands, "query_t_ns")[ver] - t_ns[0]) * 1e-9
    return dict(summary=summary, segments=segments, series=series, findings=findings)


# ------------------------------------------------------------------- output --

SEGMENT_COLUMNS = [
    "segment", "t_start_s", "t_end_s", "gt_path_m", "gt_speed_mps", "drift_m", "drift_pct",
    "drift_horizontal_m", "drift_vertical_m", "heading_drift_deg", "tilt_drift_deg",
    "scale_est_over_gt", "ate_local_m", "ate_global_m", "ate_prefix_m",
    "tracked_median", "tracked_min", "matched_median", "klt_median", "new_median",
    "track_age_median", "stereo_median", "stereo_dense_median", "stereo_zero_frames",
    "stereo_depth_m_median", "sudden_motion_frames", "keyframe_frames",
    "est_speed_mps", "accel_bias_norm", "accel_bias_change", "gyro_bias_change_dps",
    "t_start_ns", "t_end_ns", "flags",
]


def write_segments_csv(segments: List[Dict], path: str) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(SEGMENT_COLUMNS)
        for s in segments:
            row = []
            for c in SEGMENT_COLUMNS:
                v = s.get(c, "")
                if isinstance(v, float):
                    v = f"{v:.4f}" if np.isfinite(v) else ""
                row.append(v)
            w.writerow(row)


def write_plot(result: Dict, path: str, title: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    text, muted, grid = "#191919", "#666666", "#e6e6e6"
    blue, orange, red = "#2a78d6", "#eb6834", "#c0392b"
    se, segs = result["series"], result["segments"]
    mid = np.array([(s["t_start_s"] + s["t_end_s"]) / 2 for s in segs])
    width = np.array([s["t_end_s"] - s["t_start_s"] for s in segs]) * 0.9

    fig, axes = plt.subplots(5, 1, figsize=(12, 13), dpi=140, sharex=True, facecolor="white")
    ax = axes[0]
    ax.plot(se["t"], se["ate"], color=blue, lw=1.8, label="error of each pose (whole run aligned)")
    ax.step(se["edges"][1:], se["prefix"], where="pre", color=orange, lw=1.8,
            label="ATE rmse of the run up to this time (aligned on its own)")
    ax.set_ylabel("position error [m]", color=muted)
    ax.legend(frameon=False, fontsize=9, labelcolor=text, loc="upper left")

    ax = axes[1]
    drift = np.array([s["drift_pct"] for s in segs])
    flagged = np.array(["drift" in s["flags"] for s in segs])
    ax.bar(mid, np.nan_to_num(drift), width=width, color=np.where(flagged, red, blue))
    ax.set_ylabel("drift per segment\n[% of distance]", color=muted)

    ax = axes[2]
    sc = np.array([s["scale_est_over_gt"] for s in segs])
    ax.axhline(1.0, color=muted, lw=1)
    ax.plot(mid, sc, color=blue, lw=1.8, marker="o", ms=5)
    ax.set_ylabel("local scale\nestimate / GT", color=muted)

    ax = axes[3]
    ax.axhline(0.0, color=muted, lw=1)
    ax.plot(se["t"], se["yaw_err"] - np.nanmedian(se["yaw_err"][: max(len(se["t"]) // 20, 1)]),
            color=blue, lw=1.8)
    ax.set_ylabel("heading error\nsince start [deg]", color=muted)

    ax = axes[4]
    if se.get("fs_t") is not None and se.get("tracked") is not None:
        ax.plot(se["fs_t"], se["tracked"], color=blue, lw=1.0, label="tracked points")
        if se.get("stereo") is not None:
            ax.plot(se["fs_t"], se["stereo"], color=orange, lw=1.0, label="with stereo depth")
        ax.legend(frameon=False, fontsize=9, labelcolor=text, loc="lower left",
                  bbox_to_anchor=(0.0, 1.0), ncol=2)
    ax.set_ylabel("points per frame", color=muted)
    ax.set_xlabel("time since start [s]", color=muted)
    loop_t = se.get("loop_t")
    if loop_t is not None and len(loop_t):
        axes[0].plot(loop_t, np.full(len(loop_t), axes[0].get_ylim()[0]), "|", color="#2e8b57",
                     ms=12, mew=1.5, label="verified loop candidate")
        axes[0].legend(frameon=False, fontsize=9, labelcolor=text, loc="upper left")
    for a in axes:
        a.grid(True, color=grid, lw=0.8)
        a.tick_params(colors=muted)
        for sp in a.spines.values():
            sp.set_color(grid)
    if title:
        fig.suptitle(title, x=0.02, ha="left", color=text, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def _load_T_i_c0(calib_json: Path) -> Optional[np.ndarray]:
    if not calib_json.is_file():
        return None
    try:
        c = json.load(open(calib_json))["value0"]["T_imu_cam"][0]
    except (KeyError, IndexError, ValueError):
        return None
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([c["qx"], c["qy"], c["qz"], c["qw"]]).as_matrix()
    T[:3, 3] = [c["px"], c["py"], c["pz"]]
    return T


def diagnose_run(
    run_dir: str,
    gt_path: Optional[str] = None,
    gt_format: str = "auto",
    gt_sensor: Optional[str] = None,
    segment_s: float = 10.0,
    quiet: bool = False,
) -> Dict:
    """Analyse a finished run folder and write the three failure files.

    gt_path / gt_sensor default to what the run itself used (run_config.json,
    metrics.csv)."""
    run = Path(run_dir)
    cfg = {}
    if (run / "run_config.json").is_file():
        cfg = json.load(open(run / "run_config.json"))
    gt_path = gt_path or cfg.get("gt")
    if not gt_path or not Path(gt_path).is_file():
        raise FileNotFoundError(
            f"ground truth not found ({gt_path}); pass it with --gt")
    if gt_sensor in (None, "auto"):
        gt_sensor = "imu"
        for row in _read_csv_plain(run / "metrics.csv"):
            if len(row) >= 2 and row[0] == "gt_sensor" and row[1]:
                gt_sensor = row[1]
    T = _load_T_i_c0(run / "basalt_calib.json") if gt_sensor == "cam0" else None
    if gt_sensor == "cam0" and T is None:
        raise FileNotFoundError("basalt_calib.json is needed when the GT refers to cam0")

    est = load_trajectory(str(run / "estimate.txt"), "tum")
    gt = load_trajectory(gt_path, gt_format)
    result = analyse(
        est, gt, T,
        frame_stats=_read_csv(run / "frame_stats.csv"),
        states=_read_states(run / "states.csv"),
        keyframes=_read_csv(run / "keyframes.csv"),
        candidates=_read_csv(run / "loop_candidates.csv"),
        segment_s=segment_s,
        max_gap_ns=int(float(cfg.get("gt_max_gap_ms", 200.0)) * 1e6),
        loop_radius_m=float(cfg.get("loop_gt_radius_m", 3.0)),
        loop_min_time_gap_s=float(cfg.get("loop_min_time_gap_s", 15.0)),
    )

    lines = [f"Failure report for {run}", f"ground truth: {gt_path} (sensor: {gt_sensor})", ""]
    lines += result["findings"]
    lines += ["", "Flags in failure_segments.csv: drift (> 2 % of the distance), scale+/scale- "
              "(local size off by > 3 %), heading (> 1 deg), height (> 10 cm), few-tracks "
              "(< 80), few-stereo (< 10), short-tracks (median age < 5 frames), bias-jump."]
    (run / "failure_report.txt").write_text("\n".join(lines) + "\n")
    write_segments_csv(result["segments"], str(run / "failure_segments.csv"))
    S = result["summary"]
    write_plot(result, str(run / "failure_plot.png"),
               title=f"{run.parent.name}/{run.name}:  ATE {S['ate_rmse_se3_m']:.2f} m, "
                     f"size {S['size_error_pct']:+.1f} %, frame offset "
                     f"{S['body_frame_offset_deg']:.1f} deg")
    with open(run / "failure_summary.json", "w") as f:
        json.dump(S, f, indent=2)
    if not quiet:
        print("\n".join("  " + ln for ln in result["findings"]))
        print(f"failure report: {run / 'failure_report.txt'}")
    return result


def _read_csv_plain(path: Path) -> List[List[str]]:
    if not path.is_file():
        return []
    with open(path) as f:
        return list(csv.reader(f))
