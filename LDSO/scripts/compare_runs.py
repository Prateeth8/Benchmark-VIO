#!/usr/bin/env python3
"""Table of finished runs against the ground truth.

    python scripts/compare_runs.py <run folder> [<run folder> ...]
        [--basalt-root DIR] [--output table.md]

Each run folder holds the summary.json written by run_ldso.py. With
--basalt-root, the newest run of the same sequence under
DIR/<sequence>/<run>/metrics.csv (Basalt-VIO-Kosha) is shown next to it.
"""

import argparse
import csv
import json
from pathlib import Path


def basalt_ate(root: Path, sequence: str):
    runs = sorted((root / sequence).glob("*/metrics.csv"), key=lambda p: p.stat().st_mtime)
    if not runs:
        return None
    with open(runs[-1]) as f:
        for row in csv.reader(f):
            if row and row[0] == "ATE":
                return float(row[2]), runs[-1].parent.name
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--basalt-root")
    p.add_argument("--output")
    args = p.parse_args()

    head = ["sequence", "frames", "GT path [m]", "ATE [m]", "ATE [% of path]",
            "ATE smoother only [m]", "rotation [deg]", "RTE [m]", "RRE [deg]", "loops", "fps"]
    if args.basalt_root:
        head.append("Basalt-VIO-Kosha ATE [m]")
    rows = []
    for run in args.runs:
        run = Path(run)
        file = run / "summary.json"
        if not file.is_file():
            rows.append([run.parent.name, "failed (no summary.json)"] + [""] * (len(head) - 2))
            continue
        s = json.loads(file.read_text())
        if "ATE" not in s:
            row = [s["sequence"], s["frames"], "no ground truth"] + [""] * 6 + [s["loops"], f"{s['fps']:.1f}"]
        else:
            row = [s["sequence"], s["frames"], f"{s['gt_path_m']:.1f}", f"{s['ATE']:.3f}",
                   f"{100 * s['ATE'] / s['gt_path_m']:.2f}", f"{s['ATE_vio']:.3f}",
                   f"{s['APE_rotation']:.2f}", f"{s['RTE']:.3f}", f"{s['RRE']:.3f}",
                   s["loops"], f"{s['fps']:.1f}"]
        if args.basalt_root:
            found = basalt_ate(Path(args.basalt_root), s["sequence"])
            row.append(f"{found[0]:.3f} ({found[1]})" if found else "")
        rows.append(row)

    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    lines += ["", "ATE, rotation (APE), RTE and RRE are RMSE after alignment to the ground truth; "
              "RTE and RRE over 1 s. \"GT path\" is the length of the ground truth over the "
              "part of the sequence that was run."]
    text = "\n".join(lines)
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n")
        print(f"\nwritten to {args.output}")


if __name__ == "__main__":
    main()
