#!/usr/bin/env python3
"""Table of the runs of one stage: every sequence, estimator and front end.

    python scripts/summarize_runs.py $OUTPUT_ROOT full_20261229_120000 [--csv FILE]

Reads  $OUTPUT_ROOT/<tag>/<run-name>/<system>[_native]/{run/run.json,eval/eval.json}
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

COLUMNS = [
    "tag", "system", "frontend", "status", "frames", "poses", "coverage_percent", "alignment",
    "ate_rmse_m", "ate_percent_of_path", "ape_rotation_rmse_deg", "rte_rmse_m", "rre_rmse_deg",
    "sim3_scale", "ate_rmse_sim3_m", "gt_path_length_m", "seconds",
]


def load(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def collect(output_root: Path, run_name: str):
    rows = []
    for run_dir in sorted(output_root.glob(f"*/{run_name}")):
        tag = run_dir.parent.name
        for sys_dir in sorted(p for p in run_dir.iterdir() if p.is_dir()):
            run = load(sys_dir / "run" / "run.json")
            if run is None:
                if (sys_dir / "run").is_dir():
                    rows.append({"tag": tag, "system": sys_dir.name, "status": "no result"})
                continue
            ev = load(sys_dir / "eval" / "eval.json")
            ok = run.get("returncode") == 0 and run.get("poses", 0) >= 3
            row = {
                "tag": tag, "system": run["system"], "frontend": run["frontend"],
                "status": ("ok" if ev else "not evaluated") if ok else "failed",
                "frames": run.get("frames"), "poses": run.get("poses"),
                "coverage_percent": round(100 * run.get("coverage", 0.0), 1),
                "seconds": round(run.get("seconds", 0.0), 1),
            }
            if ev:
                m = ev["metrics"]
                pct = ev.get("ate_percent_of_path")
                row.update({
                    "alignment": ev["alignment"],
                    "ate_rmse_m": round(m["ATE"]["rmse"], 4),
                    "ate_percent_of_path": round(pct, 3) if pct is not None else "",
                    "ape_rotation_rmse_deg": round(m["APE_rotation"]["rmse"], 3),
                    "rte_rmse_m": round(m["RTE"]["rmse"], 4),
                    "rre_rmse_deg": round(m["RRE"]["rmse"], 3),
                    "sim3_scale": round(ev["sim3_scale"], 4),
                    "ate_rmse_sim3_m": round(ev["ate_rmse_sim3_m"], 4),
                    "gt_path_length_m": round(ev["gt_path_length_m"], 1),
                })
            rows.append(row)
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("output_root")
    p.add_argument("run_name")
    p.add_argument("--csv", default=None)
    args = p.parse_args(argv)

    rows = collect(Path(args.output_root), args.run_name)
    if not rows:
        print(f"no runs named {args.run_name} under {args.output_root}", file=sys.stderr)
        return 1
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            for row in rows:
                w.writerow({c: row.get(c, "") for c in COLUMNS})

    shown = ["tag", "system", "frontend", "status", "poses", "coverage_percent", "alignment",
             "ate_rmse_m", "ape_rotation_rmse_deg", "rte_rmse_m", "rre_rmse_deg", "sim3_scale", "ate_rmse_sim3_m", "seconds"]
    head = ["sequence", "estimator", "front end", "status", "poses", "cover %", "align",
            "ATE m", "APE rot deg", "RTE m", "RRE deg", "scale", "ATE sim3 m", "time s"]
    table = [head] + [[str(row.get(c, "")) for c in shown] for row in rows]
    widths = [max(len(r[i]) for r in table) for i in range(len(head))]
    print(f"run {args.run_name} (errors are RMSE; ATE after alignment to the ground truth, "
          "RTE/RRE over 1 s; scale and ATE sim3: of a similarity alignment, scale 1 = metric scale correct)")
    for k, r in enumerate(table):
        print("  ".join(v.ljust(w) for v, w in zip(r, widths)).rstrip())
        if k == 0:
            print("  ".join("-" * w for w in widths))
    if args.csv:
        print(f"wrote {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
