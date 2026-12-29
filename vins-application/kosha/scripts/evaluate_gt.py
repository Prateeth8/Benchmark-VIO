#!/usr/bin/env python3
"""Compare an estimated trajectory with the ground truth.

    python scripts/evaluate_gt.py openvins --input <run>/input \
        --run-dir <run>/openvins/run --out-dir <run>/openvins/eval

The comparison is the one of Basalt-VIO-Kosha (kosha_vio/evaluation.py and the
end of its run_vio.py): the estimate is interpolated at the ground-truth
timestamps, aligned (rigidly; with scale for an estimator without metric
scale) and compared:

    ATE           position error after alignment [m]
    APE_rotation  orientation error after alignment [deg]
    RTE, RRE      relative translation / rotation error over 1 s [m], [deg]

The ground truth of LaMAria may refer to camera 0 or to the IMU; as in
Basalt-VIO-Kosha both are tried and the one with the smaller median rotation
error is used (--gt-sensor fixes it).

Writes metrics.csv, eval.json and trajectory_plot.png.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import _paths  # noqa: F401
from kosha_frontend import systems
from kosha_frontend.calibration import Calibration
from kosha_frontend.evaluation import evaluate, load_trajectory, write_metrics_csv


def sensor_transform(calib: Calibration, estimate_frame: str, gt_sensor: str):
    """4x4 transform applied on the right of the estimated poses so that they
    refer to the sensor of the ground truth, or None if they already do."""
    if estimate_frame == gt_sensor:
        return None
    T_imu_cam0 = calib.T_i_c(0)
    return T_imu_cam0 if estimate_frame == "imu" else np.linalg.inv(T_imu_cam0)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("system", choices=systems.SYSTEMS)
    p.add_argument("--input", required=True, help="prepared input folder (calibration, meta.json)")
    p.add_argument("--run-dir", required=True, help="folder with estimate.txt")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--gt", default=None, help="ground truth (default: the file named in meta.json)")
    p.add_argument("--gt-format", choices=["auto", "tum", "euroc"], default="auto")
    p.add_argument("--gt-sensor", choices=["auto", "cam0", "imu"], default="auto")
    p.add_argument("--align", choices=["auto", "se3", "sim3"], default="auto",
                   help="auto: se3, or sim3 for an estimator without metric scale")
    p.add_argument("--gt-max-gap-ms", type=float, default=200.0)
    p.add_argument("--delta-s", type=float, default=1.0, help="interval of the relative errors")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    module = systems.load(args.system)
    inp, run_dir, out_dir = Path(args.input), Path(args.run_dir), Path(args.out_dir)
    with open(inp / "meta.json") as f:
        meta = json.load(f)
    gt_path = args.gt or meta.get("ground_truth")
    if not gt_path:
        print("no ground truth for this sequence: nothing to compare", file=sys.stderr)
        return 2
    calib = Calibration.load(inp / "calibration.json")
    align = module.ALIGN if args.align == "auto" else args.align

    est = load_trajectory(str(run_dir / "estimate.txt"), "tum")
    gt = load_trajectory(gt_path, args.gt_format)
    max_gap_ns = int(args.gt_max_gap_ms * 1e6)

    def run_eval(sensor: str, how: str):
        return evaluate(est, gt, T_body_sensor=sensor_transform(calib, module.ESTIMATE_FRAME, sensor),
                        align=how, max_gap_ns=max_gap_ns, delta_s=args.delta_s)

    gt_sensor = args.gt_sensor
    try:
        if gt_sensor == "auto":
            trials = {s: run_eval(s, align) for s in ("cam0", "imu")}
            gt_sensor = min(trials, key=lambda s: trials[s].metrics["APE_rotation"]["median"])
            result = trials[gt_sensor]
            print("GT frame auto-detected: " + gt_sensor + " (median rotation error "
                  + ", ".join(f"{s} {trials[s].metrics['APE_rotation']['median']:.2f} deg" for s in trials) + ")")
        else:
            result = run_eval(gt_sensor, align)
        # the scale a similarity alignment would choose: 1 for a correct metric scale
        other = result if align == "sim3" else run_eval(gt_sensor, "sim3")
    except ValueError as e:
        print(f"evaluation failed: {e}", file=sys.stderr)
        return 1
    result.info["gt_sensor"] = gt_sensor

    out_dir.mkdir(parents=True, exist_ok=True)
    write_metrics_csv(result, str(out_dir / "metrics.csv"))

    lo, hi = max(est.t_ns[0], gt.t_ns[0]), min(est.t_ns[-1], gt.t_ns[-1])
    g_sel = (gt.t_ns >= lo) & (gt.t_ns <= hi)
    e_sel = (est.t_ns >= lo) & (est.t_ns <= hi)
    path_length = float(np.linalg.norm(np.diff(gt.pos[g_sel], axis=0), axis=1).sum()) if g_sel.sum() > 1 else 0.0
    gt_in_run = (gt.t_ns >= meta["first_image_ns"]) & (gt.t_ns <= meta["last_image_ns"])

    summary = {
        "system": args.system,
        "title": module.TITLE,
        "tag": meta.get("tag"),
        "alignment": align,
        "gt_sensor": gt_sensor,
        "estimate_frame": module.ESTIMATE_FRAME,
        "alignment_scale": result.scale,
        "sim3_scale": other.scale,
        "ate_rmse_sim3_m": other.metrics["ATE"]["rmse"],
        "evaluated_gt_poses": result.num_matched,
        "gt_poses_in_run": int(gt_in_run.sum()),
        "gt_coverage": float(result.num_matched / gt_in_run.sum()) if gt_in_run.sum() else 0.0,
        "estimated_poses": result.num_estimated,
        "gt_path_length_m": path_length,
        "ate_percent_of_path": 100.0 * result.metrics["ATE"]["rmse"] / path_length if path_length > 0 else None,
        "metrics": result.metrics,
        "units": result.units,
        "ground_truth": str(gt_path),
    }
    with open(out_dir / "eval.json", "w") as f:
        json.dump(summary, f, indent=2)

    if not args.no_plot and e_sel.sum() > 1 and g_sel.sum() > 1:
        from kosha_frontend.plotting import plot_trajectories

        plot_trajectories(
            str(out_dir / "trajectory_plot.png"), result.est_aligned[e_sel], gt.pos[g_sel],
            title=(f"{module.TITLE}, {meta.get('tag', '')}: estimate vs ground truth ({align} aligned)  -  "
                   f"ATE RMSE {result.metrics['ATE']['rmse']:.3f} m"),
        )

    print(f"{module.TITLE} vs ground truth ({align} alignment, GT sensor {gt_sensor}, "
          f"{result.num_matched} of {int(gt_in_run.sum())} GT poses of this stretch, path {path_length:.1f} m):")
    for name, s in result.metrics.items():
        print(f"  {name:<13s} rmse {s['rmse']:9.4f}  mean {s['mean']:9.4f}  median {s['median']:9.4f}  "
              f"max {s['max']:9.4f} {result.units[name]}")
    print(f"  scale of a similarity alignment: {other.scale:.4f} (ATE rmse with it: {other.metrics['ATE']['rmse']:.4f} m)")
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
