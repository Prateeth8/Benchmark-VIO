#!/usr/bin/env python3
"""Comparison with the ground truth of one run name over several sequences.

    python scripts/summarize_runs.py <output-root> <run-name> [TAG ...]

Reads <output-root>/<tag>/<run-name>/summary.json (written by run_larvio.py),
prints one line per sequence and writes <output-root>/summary_<run-name>.csv.
Without tags, every sequence that has this run name is listed.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

COLUMNS = [
    # header, width, value
    ("sequence", 12, lambda s: s.get("sequence", "")),
    ("frames", 7, lambda s: s.get("frontend", {}).get("frames")),
    ("poses", 6, lambda s: s.get("estimator", {}).get("poses")),
    ("init_s", 7, lambda s: s.get("estimator", {}).get("initialization_delay_s")),
    ("path_m", 8, lambda s: s.get("estimator", {}).get("path_length_m")),
    ("ATE_rmse_m", 11, lambda s: _metric(s, "ATE", "rmse")),
    ("ATE_median_m", 13, lambda s: _metric(s, "ATE", "median")),
    ("rot_rmse_deg", 13, lambda s: _metric(s, "APE_rotation", "rmse")),
    ("RTE_rmse_m", 11, lambda s: _metric(s, "RTE", "rmse")),
    ("RRE_rmse_deg", 13, lambda s: _metric(s, "RRE", "rmse")),
    ("sim3_ATE_m", 11, lambda s: s.get("evaluation", {}).get("sim3_ate_rmse_m")),
    ("scale", 7, lambda s: s.get("evaluation", {}).get("sim3_scale")),
    ("coverage", 9, lambda s: s.get("evaluation", {}).get("coverage")),
    ("note", 0, lambda s: _note(s)),
]


def _metric(summary: dict, name: str, stat: str):
    return summary.get("evaluation", {}).get("metrics", {}).get(name, {}).get(stat)


def _note(summary: dict) -> str:
    if "error" in summary:
        return summary["error"]
    notes = []
    if summary.get("estimator", {}).get("state_became_non_finite"):
        notes.append("filter diverged")
    if "estimator" in summary and "evaluation" not in summary:
        notes.append("no ground truth")
    return "; ".join(notes)


def _cell(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}" if abs(value) < 100 else f"{value:.1f}"
    return str(value)


def main(argv) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 1
    root, run_name, tags = Path(argv[1]), argv[2], argv[3:]
    if not tags:
        tags = sorted(p.parent.parent.name for p in root.glob(f"*/{run_name}/summary.json"))
    rows = []
    for tag in tags:
        path = root / tag / run_name / "summary.json"
        if path.is_file():
            summary = json.loads(path.read_text())
            summary.setdefault("sequence", tag)
        else:
            summary = {"sequence": tag, "error": "no summary.json (the run failed; see run.log)"}
        rows.append([_cell(value(summary)) for _, _, value in COLUMNS])

    print(f"LARVIO + DISK/LightGlue/MAGSAC++ vs ground truth, run {run_name}")
    print("(ATE / rot / RTE / RRE after a rigid alignment; sim3_ATE and scale after an "
          "alignment with scale;\n coverage: share of the GT poses of the processed time "
          "span that have an estimate)")
    print("  ".join(h.ljust(w) for h, w, _ in COLUMNS))
    for row in rows:
        print("  ".join(c.ljust(w) for c, (_, w, _) in zip(row, COLUMNS)))

    if rows and root.is_dir():
        out = root / f"summary_{run_name}.csv"
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([h for h, _, _ in COLUMNS])
            w.writerows(rows)
        print(f"written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
