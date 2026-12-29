#!/usr/bin/env python3
"""Print the metrics of one run name for several sequences as a table.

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
        "OUTPUT_ROOT", "/workspace/prateeth/lamaria/benchmark-vio-out/okvis2"))
    args = p.parse_args()

    print(f"run {args.run_name}  ({args.output_root})")
    print(f"{'sequence':<14}{'poses':>7}{'frames':>8}{'ATE rmse':>10}{'ATE med':>9}{'APE rot':>9}"
          f"{'RTE rmse':>10}{'RRE rmse':>10}{'scale':>8}{'ATE final':>11}  front end")
    print(f"{'':<14}{'':>7}{'':>8}{'[m]':>10}{'[m]':>9}{'[deg]':>9}{'[m]':>10}{'[deg]':>10}"
          f"{'(sim3)':>8}{'[m]':>11}")
    for tag in args.tags:
        out = Path(args.output_root) / tag / args.run_name
        metrics = out / "metrics.csv"
        if not metrics.is_file():
            print(f"{tag:<14}  no metrics.csv (see {out / 'run.log'})")
            continue
        rows = {r[0]: r for r in csv.reader(open(metrics)) if r}
        info = json.load(open(out / "run_summary.json")) if (out / "run_summary.json").is_file() else {}
        scale = f"{info['sim3_scale']:.3f}" if "sim3_scale" in info else "-"
        final = f"{info['ATE_rmse_final']:.3f}" if "ATE_rmse_final" in info else "-"
        note = info.get("frontend", "")
        if note == "disk" and (out / "frontend_summary.json").is_file():
            fs = json.load(open(out / "frontend_summary.json"))
            note = (f"disk: track length median {fs['track_length_median']:.0f} frames, "
                    f"{fs['tracks_in_all_cameras']} of {fs['tracks']} tracks in both cameras")
        elif note == "brisk":
            note = f"brisk, loop closures {info.get('loop_closures', '?')}"
        print(f"{tag:<14}{rows['estimated_poses'][1]:>7}{str(info.get('frames', '-')):>8}"
              f"{float(rows['ATE'][2]):>10.3f}{float(rows['ATE'][4]):>9.3f}"
              f"{float(rows['APE_rotation'][2]):>9.2f}{float(rows['RTE'][2]):>10.3f}"
              f"{float(rows['RRE'][2]):>10.2f}{scale:>8}{final:>11}  {note}")
    print("ATE / APE / RTE / RRE: the estimate at the time of each frame (estimate.txt). "
          "ATE final: all states after the last optimisation (estimate_final.txt).")


if __name__ == "__main__":
    main()
