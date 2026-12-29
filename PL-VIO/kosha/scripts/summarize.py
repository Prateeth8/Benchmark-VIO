#!/usr/bin/env python3
"""Print the results of one run name for several sequences as a table.

    python scripts/summarize.py --run-name full_20261229_120000 R_01_easy R_02_easy R_03_easy
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="+")
    p.add_argument("--run-name", required=True)
    p.add_argument("--output-root", default=os.environ.get(
        "OUTPUT_ROOT", "/workspace/prateeth/lamaria/benchmark-vio-out/plvio"))
    args = p.parse_args()

    print(f"run {args.run_name}  ({args.output_root})")
    print(f"{'sequence':<12}{'images':>7}{'poses':>7}{'cover':>7}{'rest.':>6}{'ATE rmse':>10}"
          f"{'ATE med':>9}{'APE rot':>9}{'RTE rmse':>10}{'RRE rmse':>10}{'scale':>8}  front end")
    print(f"{'':<12}{'':>7}{'':>7}{'[%]':>7}{'':>6}{'[m]':>10}{'[m]':>9}{'[deg]':>9}{'[m]':>10}"
          f"{'[deg]':>10}{'(sim3)':>8}")
    for tag in args.tags:
        out = Path(args.output_root) / tag / args.run_name
        try:
            with open(out / "run_summary.json") as f:
                s = json.load(f)
        except (OSError, ValueError):
            print(f"{tag:<12}  no run_summary.json (see {out / 'run.log'})")
            continue
        fe = s.get("front_end", {})
        note = (f"{s.get('frontend', '?')}: {fe.get('points_median', 0):.0f} points "
                f"({fe.get('tracked_median', 0):.0f} tracked), lines "
                f"{s.get('lines', '?')}: {fe.get('lines_median', 0):.0f}")
        head = (f"{tag:<12}{s.get('frames', 0):>7}{s.get('evaluated_poses', s.get('poses', 0)):>7}"
                f"{100 * s.get('coverage', 0.0):>7.1f}{s.get('restarts', 0):>6}")
        metrics = out / "metrics.csv"
        if not metrics.is_file():
            code = s.get("estimator_exit_code")
            why = "no poses" if not s.get("poses") else "no ground truth / not evaluated"
            if code not in (None, 0):
                why += f", estimator exit code {code}"
            print(f"{head}  {why:<47}  {note}")
            continue
        with open(metrics, newline="") as f:
            rows = {r[0]: r for r in csv.reader(f) if r}
        scale = s.get("sim3_scale")
        crashed = "" if s.get("estimator_exit_code", 0) == 0 else \
            f"  [estimator exit code {s['estimator_exit_code']}]"
        print(f"{head}{float(rows['ATE'][2]):>10.3f}{float(rows['ATE'][4]):>9.3f}"
              f"{float(rows['APE_rotation'][2]):>9.2f}{float(rows['RTE'][2]):>10.3f}"
              f"{float(rows['RRE'][2]):>10.2f}{(f'{scale:.3f}' if scale is not None else '-'):>8}"
              f"  {note}{crashed}")
    print("poses / cover: the evaluated trajectory segment (the longest between two restarts "
          "of the estimator) and its share of the images")


if __name__ == "__main__":
    main()
