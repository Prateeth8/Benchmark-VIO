#!/usr/bin/env python3
"""Table of the runs of one name: <output-root>/<tag>/<run-name>/run_info.json.

    python scripts/summarize.py <output-root> <run-name>[,<run-name>...] TAG [TAG ...]

One line per sequence and run: frames, poses, part of the sequence covered,
ATE / RTE rmse [m], APE rotation / RRE rmse [deg], tracks per frame, speed.
"""

import json
import sys
from pathlib import Path


def row(root: Path, tag: str, name: str) -> str:
    path = root / tag / name / "run_info.json"
    label = f"{tag:12s} {name:28s}"
    if not path.is_file():
        return f"{label} no run_info.json"
    info = json.loads(path.read_text())
    res, vio, front = info.get("result"), info.get("openvio") or {}, info.get("frontend") or {}
    if not res:
        why = (vio.get("stopped") or {}).get("reason") or "no trajectory"
        return f"{label} FAILED ({why})"
    m = res.get("metrics")
    cells = [f"{res['frames']:6d}", f"{res['poses']:6d}", f"{100 * res['covered_fraction']:6.1f}%"]
    if m:
        cells += [f"{m['ATE']['rmse']:8.3f}", f"{m['RTE']['rmse']:8.3f}",
                  f"{m['APE_rotation']['rmse']:8.2f}", f"{m['RRE']['rmse']:8.2f}"]
    else:
        cells += ["       -"] * 4
    tracks = (front.get("mean_per_frame") or {}).get("tracks")
    cells.append(f"{tracks:7.0f}" if tracks is not None else "    klt")
    fps = front.get("frames_per_s")
    cells.append(f"{fps:6.1f}" if fps else "     -")
    wall = vio.get("wall_s")
    cells.append(f"{res['frames'] / wall:6.1f}" if wall else "     -")
    note = "" if vio.get("returncode") == 0 else "  (vio did not finish)"
    return f"{label} " + " ".join(cells) + note


def main() -> None:
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    root, names, tags = Path(sys.argv[1]), sys.argv[2].split(","), sys.argv[3:]
    print(f"{'sequence':12s} {'run':28s} frames  poses covered  ATE[m]   RTE[m] APE[deg] RRE[deg]  tracks "
          f"fe fps vio fps")
    for tag in tags:
        for name in names:
            print(row(root, tag, name))
    print("ATE/APE: after SE(3) alignment unless --align sim3 was given; RTE/RRE over 1 s; rmse. "
          "fe fps: front end, vio fps: OpenVIO estimator.")


if __name__ == "__main__":
    main()
