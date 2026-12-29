#!/usr/bin/env python3
"""Table of finished runs against the ground truth.

    python scripts/compare_runs.py <run folder> [<run folder> ...]
    python scripts/compare_runs.py /workspace/.../dso/version1/R_0*_easy/20261229_120000
    python scripts/compare_runs.py <run folders> --basalt-root /workspace/.../basalt-vio-out/version4
    python scripts/compare_runs.py <run folders> --output comparison.md

Per run folder (written by run_dso.py) it reads summary.json and the metrics
files, and prints for every sequence:

    final    estimate.txt          sliding window + pose graph with loop closures
    online   estimate_online.txt   as known when each frame arrived
    DSO      dso_trajectory.txt    DSO alone: one camera, no metric scale, so it
                                   is aligned with a similarity (sim3) and only
                                   over its longest stretch without a restart

With --basalt-root the newest run of the same sequence under that folder
(Basalt-VIO-Kosha's <output-root>/<tag>/<run-name>/metrics.csv) is added.

Needs only the Python standard library.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional


def read_metrics_csv(path: Path) -> Optional[Dict]:
    """metrics.csv (kosha evaluation format) -> {metric: {rmse, ...}, info}."""
    if not path.is_file():
        return None
    out: Dict = {"info": {}}
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return None
    header = rows[0]
    for row in rows[1:]:
        if not row:
            continue
        if len(row) >= len(header) - 1 and row[0] in ("ATE", "APE_rotation", "RTE", "RRE"):
            out[row[0]] = {k: float(v) for k, v in zip(header[2:8], row[2:8])}
        elif len(row) >= 2:
            out["info"][row[0]] = row[1]
    return out if "ATE" in out else None


def newest_run(folder: Path) -> Optional[Path]:
    runs = [d for d in folder.iterdir() if (d / "metrics.csv").is_file()] if folder.is_dir() else []
    return max(runs, key=lambda d: (d / "metrics.csv").stat().st_mtime) if runs else None


def cell(v, digits=3) -> str:
    return "-" if v is None else f"{v:.{digits}f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("runs", nargs="+", help="run folders written by run_dso.py")
    p.add_argument("--basalt-root", default=None,
                   help="Basalt-VIO-Kosha output root (<root>/<tag>/<run>/metrics.csv)")
    p.add_argument("--output", default=None, help="also write the table to this file")
    args = p.parse_args()

    lines: List[str] = []
    head = ("| sequence | trajectory | align | ATE rmse [m] | ATE median [m] | ATE max [m] | "
            "rot rmse [deg] | RTE rmse [m] | RRE rmse [deg] | scale | GT poses |")
    lines += [head, "|" + "---|" * 11]
    notes: List[str] = []

    for run in [Path(r) for r in args.runs]:
        tag = run.parent.name
        summary = {}
        if (run / "summary.json").is_file():
            summary = json.load(open(run / "summary.json"))
        found = False
        for label, name in (("final", "metrics.csv"), ("online", "metrics_online.csv"),
                            ("DSO alone", "metrics_dso.csv")):
            m = read_metrics_csv(run / name)
            if m is None:
                continue
            found = True
            info = m["info"]
            lines.append(
                f"| {tag} | {label} | {info.get('alignment', '')} | {cell(m['ATE']['rmse'])} | "
                f"{cell(m['ATE']['median'])} | {cell(m['ATE']['max'])} | "
                f"{cell(m['APE_rotation']['rmse'], 2)} | {cell(m['RTE']['rmse'])} | "
                f"{cell(m['RRE']['rmse'], 2)} | {info.get('alignment_scale', '')} | "
                f"{info.get('evaluated_gt_poses', '')} |")
        if not found:
            lines.append(f"| {tag} | no metrics in {run} | | | | | | | | | |")
        if args.basalt_root:
            b = newest_run(Path(args.basalt_root) / tag)
            m = read_metrics_csv(b / "metrics.csv") if b else None
            if m:
                info = m["info"]
                lines.append(
                    f"| {tag} | Basalt-VIO-Kosha ({b.name}) | {info.get('alignment', '')} | "
                    f"{cell(m['ATE']['rmse'])} | {cell(m['ATE']['median'])} | "
                    f"{cell(m['ATE']['max'])} | {cell(m['APE_rotation']['rmse'], 2)} | "
                    f"{cell(m['RTE']['rmse'])} | {cell(m['RRE']['rmse'], 2)} | "
                    f"{info.get('alignment_scale', '')} | {info.get('evaluated_gt_poses', '')} |")
        if summary:
            notes.append(
                f"- {tag}: {summary.get('frames')} frames at {summary.get('fps')} fps; DSO "
                + (f"tracked {summary.get('dso_tracked_frames')} frames, "
                   f"{summary.get('dso_keyframes')} keyframes, {summary.get('dso_restarts')} restarts"
                   if summary.get("dso") else "off")
                + f"; back end {summary.get('backend_keyframes')} keyframes, landmarks "
                f"{summary.get('landmarks_stereo')} from the stereo head + "
                f"{summary.get('landmarks_mono')} over time; loop closures "
                f"{summary.get('loops_accepted')}  ({run})")

    text = "\n".join(lines + [""] + notes) + "\n"
    print(text)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text)
        print(f"written to {args.output}")


if __name__ == "__main__":
    main()
