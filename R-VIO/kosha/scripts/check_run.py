#!/usr/bin/env python3
"""Check that a run folder of run_rvio.py holds usable output.

    python scripts/check_run.py <run folder> [--frames N]

Exit code 0 if every check passes."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("--frames", type=int, default=0, help="images the run was asked to process")
    p.add_argument("--min-coverage", type=float, default=0.8,
                   help="smallest share of the images with a pose")
    p.add_argument("--min-tracked", type=float, default=30.0,
                   help="smallest median number of tracks continued per image")
    args = p.parse_args()
    run = Path(args.run)
    problems = []

    for name in ("rvio_settings.yaml", "tracks.txt", "frame_stats.csv", "rvio.log",
                 "estimate.txt", "states.csv", "metrics.csv", "metrics_sim3.csv",
                 "trajectory_plot.png", "summary.json"):
        f = run / name
        if not f.is_file() or f.stat().st_size == 0:
            problems.append(f"{name} is missing or empty")
    if problems:
        for msg in problems:
            print("ERROR:", msg)
        return 1

    summary = json.loads((run / "summary.json").read_text())
    stats = list(csv.DictReader(open(run / "frame_stats.csv")))
    states = list(csv.DictReader(open(run / "states.csv")))

    if args.frames and len(stats) != args.frames:
        problems.append(f"the front end processed {len(stats)} images, expected {args.frames}")
    if summary.get("status") != "ok":
        problems.append(f"status is {summary.get('status')!r}")

    tracked = sorted(int(r["tracked"]) for r in stats[1:])
    median_tracked = tracked[len(tracked) // 2] if tracked else 0
    ages = sorted(float(r["track_age"]) for r in stats if r["track_age"])
    age = ages[len(ages) // 2] if ages else float("nan")
    print(f"front end: {len(stats)} images, tracks continued per image: median "
          f"{median_tracked}, min {tracked[0] if tracked else 0}; median track age {age:.0f} frames")
    if median_tracked < args.min_tracked:
        problems.append("tracking is nearly empty")

    coverage = len(states) / max(len(stats), 1)
    used = sorted(int(r["used"]) for r in states)
    updates = sum(1 for u in used if u > 2)
    print(f"filter: {len(states)} poses ({100 * coverage:.0f}% of the images), "
          f"updates with features on {updates} of them, "
          f"median features per update {used[len(used) // 2] if used else 0}")
    if coverage < args.min_coverage:
        problems.append(f"only {100 * coverage:.0f}% of the images have a pose")
    if updates < 0.5 * len(states):
        problems.append("fewer than half of the poses had a visual update")
    last = states[-1] if states else {}
    if last and not all(math.isfinite(float(last[k])) for k in ("px", "py", "pz")):
        problems.append("the last pose is not finite")

    for key in ("ate_rmse_m", "ape_rot_rmse_deg", "rte_rmse_m", "sim3_scale"):
        if key not in summary or not math.isfinite(float(summary[key])):
            problems.append(f"{key} is missing in summary.json")
    if not problems:
        print(f"evaluation: ATE rmse {summary['ate_rmse_m']:.3f} m ({summary['alignment']}), "
              f"rotation rmse {summary['ape_rot_rmse_deg']:.2f} deg, "
              f"RTE rmse {summary['rte_rmse_m']:.3f} m, scale {summary['sim3_scale']:.3f}, "
              f"GT frame {summary['gt_sensor']}")

    for msg in problems:
        print("ERROR:", msg)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
