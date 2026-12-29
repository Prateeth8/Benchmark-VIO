#!/usr/bin/env python3
"""Table of the runs with one name over several sequences.

    python scripts/summarize.py <output root> <run name> [TAG ...] [--csv file]

Reads <output root>/<tag>/<run name>/summary.json."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

COLUMNS = [
    ("sequence", "sequence", "{}"),
    ("status", "status", "{}"),
    ("frames", "frames", "{}"),
    ("poses", "poses", "{}"),
    ("ate_rmse_m", "ATE rmse [m]", "{:.3f}"),
    ("ate_median_m", "ATE med [m]", "{:.3f}"),
    ("ape_rot_rmse_deg", "rot rmse [deg]", "{:.2f}"),
    ("rte_rmse_m", "RTE rmse [m]", "{:.3f}"),
    ("rre_rmse_deg", "RRE rmse [deg]", "{:.2f}"),
    ("sim3_scale", "scale", "{:.3f}"),
    ("ate_rmse_sim3_m", "ATE sim3 [m]", "{:.3f}"),
    ("gt_path_length_m", "path [m]", "{:.1f}"),
    ("tracked_per_frame_median", "tracked", "{:.0f}"),
    ("track_age_median_frames", "age", "{:.0f}"),
    ("frontend_fps", "fps", "{:.1f}"),
]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output_root")
    p.add_argument("run_name")
    p.add_argument("tags", nargs="*")
    p.add_argument("--csv", default=None)
    args = p.parse_args()

    root = Path(args.output_root)
    tags = args.tags or sorted(d.name for d in root.iterdir() if (d / args.run_name).is_dir())
    rows = []
    for tag in tags:
        f = root / tag / args.run_name / "summary.json"
        if f.is_file():
            row = json.loads(f.read_text())
        else:
            row = {"status": "no summary"}
        row["sequence"] = tag
        rows.append(row)
    if not rows:
        print(f"no run named {args.run_name} under {root}")
        return 1

    def cell(row, key, fmt):
        value = row.get(key)
        if value is None:
            return "-"
        try:
            return fmt.format(value)
        except (ValueError, TypeError):
            return str(value)

    table = [[title for _, title, _ in COLUMNS]]
    table += [[cell(r, key, fmt) for key, _, fmt in COLUMNS] for r in rows]
    widths = [max(len(line[i]) for line in table) for i in range(len(COLUMNS))]
    print(f"\nrun {args.run_name} (ATE, rotation, RTE, RRE after the alignment of each run; "
          "scale and 'ATE sim3' from a similarity alignment)")
    for line in table:
        print("  ".join(c.ljust(w) for c, w in zip(line, widths)))

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([key for key, _, _ in COLUMNS] + ["output"])
            for r in rows:
                w.writerow([r.get(key, "") for key, _, _ in COLUMNS] + [r.get("output", "")])
        print(f"written: {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
