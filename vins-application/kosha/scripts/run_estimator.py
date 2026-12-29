#!/usr/bin/env python3
"""Run one estimator on a prepared input folder and its track files.

    python scripts/run_estimator.py openvins --input <run>/input --tracks <run>/tracks \
        --run-dir <run>/openvins/run --bin-dir $BUILD_ROOT/bin

Writes the estimator's configuration (kosha_frontend/systems/<system>.py),
starts the native runner kosha_<system> and checks what it wrote:

    <run-dir>/estimate.txt   timestamp_ns tx ty tz qx qy qz qw
    <run-dir>/stats.txt      counters of the runner
    <run-dir>/native.log     its output
    <run-dir>/run.json       command, duration, number of poses, coverage

--native-frontend runs the estimator's original front end instead of the
track files (the reference). --set key=value passes an option to the
system's configuration writer; see kosha/native/<system>/README.md.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import _paths  # noqa: F401
from kosha_frontend import systems
from kosha_frontend.calibration import Calibration


def read_stats(path: Path) -> dict:
    stats = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            key, _, value = line.strip().partition(" ")
            if key:
                stats[key] = value.strip()
    return stats


def read_estimate_stamps(path: Path) -> list:
    stamps = []
    if path.is_file():
        with open(path) as f:
            for line in f:
                tok = line.split()
                if len(tok) >= 8 and tok[0].isdigit():
                    stamps.append(int(tok[0]))
    return stamps


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("system", choices=systems.SYSTEMS)
    p.add_argument("--input", required=True)
    p.add_argument("--tracks", default=None)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--bin-dir", required=True, help="folder with the kosha_<system> binaries")
    p.add_argument("--native-frontend", action="store_true")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", dest="options")
    p.add_argument("--timeout-s", type=float, default=0.0, help="stop the runner after this time (0: no limit)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    module = systems.load(args.system)
    inp, run_dir = Path(args.input).resolve(), Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    binary = Path(args.bin_dir) / f"kosha_{args.system}"
    if not binary.is_file():
        print(f"{binary} does not exist: build it with  bash scripts/setup_runpod.sh native", file=sys.stderr)
        return 2
    if not args.native_frontend and not args.tracks:
        print("--tracks is required unless --native-frontend is given", file=sys.stderr)
        return 2

    options = {}
    for item in args.options:
        key, sep, value = item.partition("=")
        if not sep or not key:
            print(f"--set expects KEY=VALUE, got {item!r}", file=sys.stderr)
            return 2
        options[key.strip()] = value.strip()

    calib = Calibration.load(inp / "calibration.json")
    if calib.num_cams < module.CAMERAS:
        print(f"{module.TITLE} needs {module.CAMERAS} cameras, the input has {calib.num_cams}", file=sys.stderr)
        return 2
    extra = [str(a) for a in module.write_config(calib, inp, run_dir, dict(options))]

    cmd = [str(binary), "--input", str(inp), "--output", str(run_dir)]
    if args.tracks:
        cmd += ["--tracks", str(Path(args.tracks).resolve())]
    if args.native_frontend:
        cmd += ["--native-frontend"]
    cmd += extra

    for stale in ("estimate.txt", "stats.txt"):
        (run_dir / stale).unlink(missing_ok=True)
    print("$ " + " ".join(cmd))
    start = time.time()
    timed_out = False
    with open(run_dir / "native.log", "w") as log:
        try:
            code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=run_dir,
                                  timeout=args.timeout_s or None).returncode
        except subprocess.TimeoutExpired:
            code, timed_out = -1, True
    seconds = time.time() - start

    with open(inp / "meta.json") as f:
        meta = json.load(f)
    stamps = read_estimate_stamps(run_dir / "estimate.txt")
    stats = read_stats(run_dir / "stats.txt")
    frames = int(meta["frames"])
    covered_s = (stamps[-1] - stamps[0]) * 1e-9 if len(stamps) > 1 else 0.0
    result = {
        "system": args.system,
        "title": module.TITLE,
        "frontend": "native" if args.native_frontend else "disk_lightglue",
        "command": cmd,
        "options": options,
        "returncode": code,
        "timed_out": timed_out,
        "seconds": seconds,
        "frames": frames,
        "poses": len(stamps),
        "coverage": len(stamps) / frames if frames else 0.0,
        "covered_s": covered_s,
        "duration_s": meta["duration_s"],
        "images_per_second": frames / seconds if seconds > 0 else 0.0,
        "stats": stats,
    }
    with open(run_dir / "run.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"{module.TITLE}: exit status {code}{' (timeout)' if timed_out else ''}, {seconds:.1f} s, "
          f"{len(stamps)} poses for {frames} images ({100 * result['coverage']:.0f} %), "
          f"{covered_s:.1f} of {meta['duration_s']:.1f} s covered")
    if stats:
        print("stats: " + ", ".join(f"{k} {v}" for k, v in stats.items()))

    problems = []
    if code != 0:
        problems.append(f"the runner stopped with status {code}")
    if len(stamps) < 3:
        problems.append("fewer than 3 poses were written")
    if not args.native_frontend and stats.get("frontend") not in (None, "disk_lightglue"):
        problems.append(f"the runner reports frontend '{stats.get('frontend')}'")
    if not args.native_frontend and stats.get("track_observations") in ("0", None):
        problems.append("the runner did not report any track observations")
    if problems:
        print("FAILED: " + "; ".join(problems), file=sys.stderr)
        try:
            tail = (run_dir / "native.log").read_text(errors="replace").splitlines()[-25:]
            print("--- last lines of native.log", file=sys.stderr)
            print("\n".join(tail), file=sys.stderr)
        except OSError:
            pass
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
