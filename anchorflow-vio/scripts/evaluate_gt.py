#!/usr/bin/env python3
"""Compare an estimated trajectory with ground truth, the way Basalt-VIO-Kosha
does (kosha_vio/evaluation.py and the evaluation part of run_vio.py).

    evaluate_gt.py RUN_DIR --sequence <data-root>/R_01_easy --calib INPUT/calib.json
    evaluate_gt.py RUN_DIR --gt POSES.txt --calib INPUT/calib.json --out-dir DIR

The estimate is RUN_DIR/trajectory.txt, the poses the estimator produced
(world_from_imu). RUN_DIR/estimate.txt also holds carried-forward poses for
images without an estimate and is therefore not scored here.

Metrics, each with rmse, mean, median, std, min, max:
  ATE           position error [m] after rigid alignment to the ground truth
  APE_rotation  orientation error [deg] of the aligned poses
  RTE, RRE      relative translation [m] / rotation [deg] error over 1 s
The estimate is interpolated at the ground-truth timestamps. The alignment is
rigid (se3) because a visual-inertial estimate has metric scale; the scale a
similarity alignment would choose is reported next to it (1.0 = correct).

Writes metrics.csv, trajectory_plot.png and eval.json; prints eval.json.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

EST_HEX, GT_HEX = '#257de0', '#f47230'
DESCRIPTIONS = {
    'ATE': 'absolute trajectory error = APE translation part, after alignment',
    'APE_rotation': 'absolute pose error, rotation part, after alignment',
    'RTE': 'relative translation error over the relative interval',
    'RRE': 'relative rotation error over the relative interval',
}
UNITS = {'ATE': 'm', 'APE_rotation': 'deg', 'RTE': 'm', 'RRE': 'deg'}
STAT_NAMES = ('rmse', 'mean', 'median', 'std', 'min', 'max', 'count')


def load_trajectory(path, fmt='auto'):
    """``timestamp tx ty tz q...`` separated by spaces or commas.

    Quaternion order qx qy qz qw ("tum": LaMAria pGT, TUM), or qw qx qy qz
    ("euroc"; chosen by "auto" if the header names q_RS_w first). Integer
    timestamps are nanoseconds, timestamps with a decimal point are seconds.
    Returns (t_ns (N,), positions (N,3), quaternions xyzw (N,4))."""
    t_ns, rows = [], []
    with open(path) as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            if line.startswith('#'):
                if fmt == 'auto' and 'q_RS_w' in line:
                    fmt = 'euroc'
                continue
            tok = line.replace(',', ' ').split()
            if len(tok) < 8:
                continue
            try:
                vals = [float(v) for v in tok[1:8]]
            except ValueError:
                continue  # header line without '#'
            t_ns.append(int(tok[0]) if tok[0].lstrip('-').isdigit() else int(round(float(tok[0]) * 1e9)))
            rows.append(vals)
    if not rows:
        raise ValueError(f'No poses found in {path}')
    data = np.asarray(rows, dtype=np.float64)
    quat = data[:, [4, 5, 6, 3]] if fmt == 'euroc' else data[:, 3:7]
    t = np.asarray(t_ns, dtype=np.int64)
    order = np.argsort(t, kind='stable')
    quat = quat[order] / np.linalg.norm(quat[order], axis=1, keepdims=True)
    return t[order], data[order, :3], quat


def interpolate_poses(t_est, p_est, R_est, t_query, max_gap_ns):
    """Estimated poses at the query (GT) timestamps: position linearly,
    orientation on SO(3). Queries outside the estimate's time span, or inside a
    gap longer than `max_gap_ns`, are dropped. Returns (indices into t_query,
    positions (M,3), rotations (M,3,3))."""
    if len(t_est) < 2 or len(t_query) == 0:
        return np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros((0, 3, 3))
    right = np.searchsorted(t_est, t_query, side='left')
    inside = (t_query >= t_est[0]) & (t_query <= t_est[-1])
    right = np.clip(right, 1, len(t_est) - 1)
    left = right - 1
    gap = t_est[right] - t_est[left]
    # a query exactly on an estimate needs no interpolation across the gap
    exact = (t_query == t_est[left]) | (t_query == t_est[right])
    ok = inside & (gap > 0) & ((gap <= max_gap_ns) | exact)
    idx = np.nonzero(ok)[0]
    if idx.size == 0:
        return np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros((0, 3, 3))
    left, right, gap = left[ok], right[ok], gap[ok]
    alpha = ((t_query[idx] - t_est[left]) / gap).astype(np.float64)
    pos = p_est[left] + alpha[:, None] * (p_est[right] - p_est[left])
    rel = np.transpose(R_est[left], (0, 2, 1)) @ R_est[right]
    step = Rotation.from_rotvec(alpha[:, None] * Rotation.from_matrix(rel).as_rotvec())
    return idx, pos, R_est[left] @ step.as_matrix()


def umeyama(src, dst, with_scale):
    """Least-squares s, R, t with dst ~ s * R @ src + t (Umeyama, 1991)."""
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / len(src)
    scale = float(np.trace(np.diag(D) @ S) / var_s) if with_scale and var_s > 0 else 1.0
    return scale, R, mu_d - scale * R @ mu_s


def stats(err):
    if len(err) == 0:
        return dict({k: None for k in STAT_NAMES[:-1]}, count=0)
    return dict(rmse=float(np.sqrt(np.mean(err ** 2))), mean=float(np.mean(err)),
                median=float(np.median(err)), std=float(np.std(err)), min=float(np.min(err)),
                max=float(np.max(err)), count=int(len(err)))


def angle_deg(R):
    return np.degrees(Rotation.from_matrix(R).magnitude())


def evaluate(est, gt, T_body_sensor=None, align='se3', max_gap_ns=200_000_000, delta_s=1.0):
    """est, gt: (t_ns, positions, quaternions xyzw). T_body_sensor (4x4) is
    applied on the right of every estimated pose so that it refers to the
    sensor the GT poses are expressed in (T_imu_cam0 for a cam0 GT)."""
    t_est, p_est, q_est = est
    t_gt, p_gt, q_gt = gt
    R_est = Rotation.from_quat(q_est).as_matrix()
    p_est = p_est.copy()
    if T_body_sensor is not None:
        p_est = p_est + R_est @ T_body_sensor[:3, 3]
        R_est = R_est @ T_body_sensor[:3, :3]
    R_gt = Rotation.from_quat(q_gt).as_matrix()

    ig, p_e, R_e = interpolate_poses(t_est, p_est, R_est, t_gt, max_gap_ns)
    if len(ig) < 3:
        raise ValueError(f'Only {len(ig)} GT poses overlap the estimate in time (estimate '
                         f'{t_est[0]}..{t_est[-1]} ns, GT {t_gt[0]}..{t_gt[-1]} ns); check the clocks')
    p_g, R_g = p_gt[ig], R_gt[ig]
    scale, R, t = umeyama(p_e, p_g, with_scale=(align == 'sim3'))

    ate = np.linalg.norm(scale * p_e @ R.T + t - p_g, axis=1)
    ape_rot = angle_deg(np.transpose(R_g, (0, 2, 1)) @ (R @ R_e))

    tm = t_gt[ig]
    delta_ns = int(delta_s * 1e9)
    j = np.searchsorted(tm, tm + delta_ns, side='left')
    i = np.arange(len(tm))
    ok = j < len(tm)
    i, j = i[ok], j[ok]
    ok = (tm[j] - tm[i]) <= 1.5 * delta_ns
    i, j = i[ok], j[ok]

    def rel(Rm, pm):  # relative motion i -> j expressed in frame i
        return np.transpose(Rm[i], (0, 2, 1)) @ Rm[j], np.einsum('nji,nj->ni', Rm[i], pm[j] - pm[i])

    Rg_rel, pg_rel = rel(R_g, p_g)
    Re_rel, pe_rel = rel(R_e, scale * p_e)
    metrics = {'ATE': stats(ate), 'APE_rotation': stats(ape_rot),
               'RTE': stats(np.linalg.norm(pe_rel - pg_rel, axis=1)),
               'RRE': stats(angle_deg(np.transpose(Rg_rel, (0, 2, 1)) @ Re_rel))}
    path_length = float(np.linalg.norm(np.diff(p_g, axis=0), axis=1).sum())
    return dict(metrics=metrics, scale=scale, R=R, t=t, matched=int(len(ig)),
                est_aligned=scale * p_est @ R.T + t, gt_path_length_m=path_length,
                evaluated_span_s=float((tm[-1] - tm[0]) * 1e-9))


def write_metrics_csv(result, info, path):
    with open(path, 'w', newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['metric', 'unit'] + list(STAT_NAMES) + ['description'])
        for name, s in result['metrics'].items():
            w.writerow([name, UNITS[name]]
                       + ['' if s[c] is None else (s[c] if c == 'count' else f'{s[c]:.6f}') for c in STAT_NAMES]
                       + [DESCRIPTIONS[name]])
        w.writerow([])
        for key, value in info.items():
            w.writerow([key, value])


def plot_trajectories(path, est, gt, title=''):
    """(a) x-z, (b) y-z, (c) x-y and (d) 3D views of the aligned estimate and
    the ground truth (both (N,3), same frame)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    text, muted, grid = '#191919', '#666666', '#e6e6e6'
    fig = plt.figure(figsize=(13, 11), dpi=150, facecolor='white')
    for k, (name, a, b, xl, yl) in enumerate([('(a) x-z', 0, 2, 'x [m]', 'z [m]'), ('(b) y-z', 1, 2, 'y [m]', 'z [m]'),
                                              ('(c) x-y', 0, 1, 'x [m]', 'y [m]')]):
        ax = fig.add_subplot(2, 2, k + 1)
        ax.plot(gt[:, a], gt[:, b], color=GT_HEX, lw=2, ls='--', label='ground truth')
        ax.plot(est[:, a], est[:, b], color=EST_HEX, lw=2, label='estimate (aligned)')
        ax.scatter(est[:1, a], est[:1, b], s=60, color=EST_HEX, edgecolor='white', linewidth=2, zorder=3)
        ax.annotate('start', (est[0, a], est[0, b]), textcoords='offset points', xytext=(8, 8),
                    color=muted, fontsize=9)
        ax.set_title(name, loc='left', color=text, fontsize=12)
        ax.set_xlabel(xl, color=muted)
        ax.set_ylabel(yl, color=muted)
        ax.set_aspect('equal', adjustable='datalim')
        ax.grid(True, color=grid, lw=0.8)
        ax.tick_params(colors=muted)
        for s in ax.spines.values():
            s.set_color(grid)
    ax = fig.add_subplot(2, 2, 4, projection='3d')
    ax.plot(gt[:, 0], gt[:, 1], gt[:, 2], color=GT_HEX, lw=2, ls='--')
    ax.plot(est[:, 0], est[:, 1], est[:, 2], color=EST_HEX, lw=2)
    ax.set_title('(d) 3D', loc='left', color=text, fontsize=12)
    ax.set_xlabel('x [m]', color=muted)
    ax.set_ylabel('y [m]', color=muted)
    ax.set_zlabel('z [m]', color=muted)
    ax.tick_params(colors=muted)
    both = np.vstack([est, gt])
    span = np.maximum(both.max(axis=0) - both.min(axis=0), 1e-3)
    ax.set_box_aspect(tuple(np.maximum(span, 0.15 * span.max())))  # keep flat axes readable
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right', frameon=False, ncol=2, labelcolor=text, fontsize=11)
    if title:
        fig.suptitle(title, x=0.02, ha='left', color=text, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path)
    plt.close(fig)


def find_ground_truth(sequence):
    """gt/pose_gt.txt (Kosha layout) or the pseudo-GT of the LaMAria layout."""
    for pattern in ('gt/pose_gt.txt', 'ground_truth/**/pGT/*.txt', 'ground_truth/**/*.txt'):
        hits = sorted(sequence.glob(pattern))
        if hits:
            return hits[0]
    raise FileNotFoundError(f'No ground truth under {sequence} (gt/pose_gt.txt); pass --gt')


def T_imu_cam0(calib_path):
    entry = json.loads(Path(calib_path).read_text())['value0']['T_imu_cam'][0]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([entry[k] for k in ('qx', 'qy', 'qz', 'qw')]).as_matrix()
    T[:3, 3] = [entry[k] for k in ('px', 'py', 'pz')]
    return T


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path, help='output folder of run_sequence.py')
    parser.add_argument('--calib', type=Path, required=True, help='calib.json of the prepared input (T_imu_cam0)')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--gt', type=Path, help='ground-truth trajectory')
    source.add_argument('--sequence', type=Path, help='sequence folder holding gt/pose_gt.txt')
    parser.add_argument('--gt-format', choices=['auto', 'tum', 'euroc'], default='auto')
    parser.add_argument('--gt-sensor', choices=['auto', 'cam0', 'imu'], default='auto',
                        help='sensor the GT poses refer to; auto picks the one whose orientation agrees with the estimate')
    parser.add_argument('--align', choices=['se3', 'sim3'], default='se3', help='alignment used for metrics.csv')
    parser.add_argument('--gt-max-gap-ms', type=float, default=200.0)
    parser.add_argument('--relative-interval-s', type=float, default=1.0)
    parser.add_argument('--out-dir', type=Path, help='default: RUN/../eval')
    args = parser.parse_args()

    run = args.run.resolve()
    out = (args.out_dir or run.parent/'eval').resolve()
    gt_path = args.gt.resolve() if args.gt else find_ground_truth(args.sequence.resolve())
    est = load_trajectory(run/'trajectory.txt', 'tum')
    gt = load_trajectory(gt_path, args.gt_format)
    T_i_c0 = T_imu_cam0(args.calib)

    def run_eval(sensor, align):
        return evaluate(est, gt, T_i_c0 if sensor == 'cam0' else None, align,
                        int(args.gt_max_gap_ms * 1e6), args.relative_interval_s)

    sensor = args.gt_sensor
    rotation_medians = None
    if sensor == 'auto':
        # cam0 and the IMU differ by a large fixed rotation, so the wrong
        # choice shows up as a constant orientation error of that size.
        trials = {s: run_eval(s, args.align) for s in ('cam0', 'imu')}
        rotation_medians = {s: r['metrics']['APE_rotation']['median'] for s, r in trials.items()}
        sensor = min(rotation_medians, key=rotation_medians.get)
    result = run_eval(sensor, args.align)
    other = run_eval(sensor, 'sim3' if args.align == 'se3' else 'se3')
    sim3, se3 = (other, result) if args.align == 'se3' else (result, other)

    out.mkdir(parents=True, exist_ok=True)
    lo, hi = max(est[0][0], gt[0][0]), min(est[0][-1], gt[0][-1])
    gt_span_s = float((gt[0][-1] - gt[0][0]) * 1e-9)
    gt_inside = int(((gt[0] >= lo) & (gt[0] <= hi)).sum())
    info = dict(alignment=args.align, gt_sensor=sensor, alignment_scale=f"{result['scale']:.6f}",
                sim3_scale=f"{sim3['scale']:.6f}", relative_interval_s=f'{args.relative_interval_s:g}',
                evaluated_gt_poses=result['matched'], estimated_poses=len(est[0]), gt_poses=len(gt[0]))
    write_metrics_csv(result, info, out/'metrics.csv')
    ate = result['metrics']['ATE']
    plot_trajectories(out/'trajectory_plot.png',
                      result['est_aligned'][(est[0] >= lo) & (est[0] <= hi)],
                      gt[1][(gt[0] >= lo) & (gt[0] <= hi)],
                      title=(f'Estimate vs ground truth ({args.align} aligned)  -  '
                             f"ATE rmse {ate['rmse']:.3f} m, median {ate['median']:.3f} m"))

    coverage = json.loads((run/'coverage.json').read_text()) if (run/'coverage.json').is_file() else {}
    run_result = json.loads((run/'result.json').read_text()) if (run/'result.json').is_file() else {}
    summary = dict(
        sequence=run_result.get('sequence'), frontend=run_result.get('frontend'),
        estimate=str(run/'trajectory.txt'), ground_truth=str(gt_path), gt_sensor=sensor,
        gt_sensor_rotation_median_deg=rotation_medians, alignment=args.align,
        ate_rmse_m=ate['rmse'], ate_median_m=ate['median'], ate_max_m=ate['max'],
        ape_rotation_rmse_deg=result['metrics']['APE_rotation']['rmse'],
        rte_rmse_m=result['metrics']['RTE']['rmse'], rre_rmse_deg=result['metrics']['RRE']['rmse'],
        ate_rmse_se3_m=se3['metrics']['ATE']['rmse'], ate_rmse_sim3_m=sim3['metrics']['ATE']['rmse'],
        sim3_scale=sim3['scale'], gt_path_length_m=result['gt_path_length_m'],
        ate_rmse_percent_of_path=(100.0 * ate['rmse'] / result['gt_path_length_m']
                                  if result['gt_path_length_m'] > 0 else None),
        estimated_poses=len(est[0]), images=coverage.get('images'),
        gt_poses=len(gt[0]), gt_poses_in_estimate_span=gt_inside, evaluated_gt_poses=result['matched'],
        gt_span_s=gt_span_s, evaluated_span_s=result['evaluated_span_s'],
        relative_interval_s=args.relative_interval_s)
    (out/'eval.json').write_text(json.dumps(summary, indent=2) + '\n')
    for name, s in result['metrics'].items():
        if s['count']:
            print(f"{name:13s} [{UNITS[name]:3s}] rmse {s['rmse']:.4f}  mean {s['mean']:.4f}  median {s['median']:.4f}")
        else:
            print(f'{name:13s} no samples (the run is shorter than the relative interval)')
    print(f"alignment: {args.align} (GT sensor: {sensor}), {result['matched']} of {len(gt[0])} GT poses evaluated "
          f"over {result['evaluated_span_s']:.1f} s; sim3 scale {sim3['scale']:.4f}, "
          f"ATE rmse sim3 {sim3['metrics']['ATE']['rmse']:.4f} m")
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
