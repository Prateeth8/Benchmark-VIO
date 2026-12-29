#!/usr/bin/env python3
"""Print the metrics of one run name for several sequences as a table.

    python scripts/summarize.py --run-name full_20261229_120000 R_01_easy R_02_easy R_03_easy
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="+")
    p.add_argument("--run-name", required=True)
    p.add_argument("--output-root", default=os.environ.get(
        "OUTPUT_ROOT", "/workspace/prateeth/lamaria/benchmark-vio-out/kimera"))
    args = p.parse_args()

    print(f"run {args.run_name}  ({args.output_root})")
    print(f"{'sequence':<14}{'frames':>7}{'poses':>7}{'ATE rmse':>10}{'ATE med':>9}{'APE rot':>9}"
          f"{'RTE rmse':>10}{'RRE rmse':>10}{'scale':>8}  front end (median per frame)")
    print(f"{'':<14}{'':>7}{'(kf)':>7}{'[m]':>10}{'[m]':>9}{'[deg]':>9}{'[m]':>10}{'[deg]':>10}"
          f"{'(sim3)':>8}")
    for tag in args.tags:
        out = Path(args.output_root) / tag / args.run_name
        metrics = out / "metrics.csv"
        if not metrics.is_file():
            print(f"{tag:<14}  no metrics.csv (see {out / 'run.log'})")
            continue
        rows = {r[0]: r for r in csv.reader(open(metrics)) if r}
        log = open(out / "run.log", errors="replace").read() if (out / "run.log").is_file() else ""
        scale = re.search(r"scale check \(sim3\): scale ([\d.]+)", log)
        frames, note = "-", ""
        summary = out / "frontend_summary.json"
        if summary.is_file():
            info = json.load(open(summary))
            frames = str(info.get("frames", "-"))
            if "tracks_median" in info:
                note = (f"{info['tracks_median']:.0f} tracks, age {info['track_age_median']:.0f}, "
                        f"{info['stereo_used_median']:.0f} stereo")
            elif "reused_tracks" in info:
                note = "tracks of " + info["reused_tracks"]
        print(f"{tag:<14}{frames:>7}{rows['estimated_poses'][1]:>7}{float(rows['ATE'][2]):>10.3f}"
              f"{float(rows['ATE'][4]):>9.3f}{float(rows['APE_rotation'][2]):>9.2f}"
              f"{float(rows['RTE'][2]):>10.3f}{float(rows['RRE'][2]):>10.2f}"
              f"{(scale.group(1) if scale else '-'):>8}  {note}")


if __name__ == "__main__":
    main()
