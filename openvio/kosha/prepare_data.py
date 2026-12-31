#!/usr/bin/env python3
"""Optional: extract sequences ahead of a run. run_openvio.py does this itself
for the sequence it runs (kosha_openvio/prepare.py), so this command is only
needed for Ego4D clips, or to fill the cache in advance.

    python prepare_data.py ego4d --video V.mp4 --imu V.csv --name CLIP [--max-seconds 120] [--scale 0.5]
    python prepare_data.py tumvi [corridor1 ...]        into $DATA_CACHE (default /root/openvio/data)
    python prepare_data.py euroc [MH_01_easy ...]
    python prepare_data.py euroc_calib

Ego4D has no calibration and no ground truth: write <clip>/openvio.yaml from
configs/ego4d_template.yaml before running.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from kosha_openvio import datasets, prepare


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", choices=["tumvi", "euroc", "euroc_calib", "ego4d"])
    p.add_argument("sequences", nargs="*", help="sequence names (default: all of the dataset)")
    p.add_argument("--max-frames", type=int, default=0, help="tumvi, euroc: the first frames only (0: all)")
    p.add_argument("--force", action="store_true", help="extract again what is already there")
    p.add_argument("--video", type=Path, help="ego4d: the video file")
    p.add_argument("--imu", type=Path, help="ego4d: the IMU csv of the video")
    p.add_argument("--name", help="ego4d: name of the clip (default: the video file name)")
    p.add_argument("--max-seconds", type=float, default=0.0, help="ego4d: use the first seconds only (0: all)")
    p.add_argument("--scale", type=float, default=1.0, help="ego4d: resize factor of the frames")
    args = p.parse_args()

    if args.dataset == "ego4d":
        if not args.video or not args.imu:
            p.error("ego4d needs --video and --imu")
        out = datasets.prepared("ego4d", args.name or args.video.stem)
        if prepare.cached_frames(out) is not None and not args.force:
            print(f"ego4d {out.name}: already there ({out}); --force converts again")
            return
        prepare.extract_ego4d(args.video, args.imu, out, args.max_seconds, args.scale)
        return
    failed = []
    for seq in args.sequences or datasets.sequences(args.dataset):
        try:
            print(f"{args.dataset} {seq}: {prepare.ensure(args.dataset, seq, args.max_frames, args.force)}")
        except Exception as exc:  # one broken source must not stop the others
            print(f"{args.dataset} {seq}: FAILED: {exc}", file=sys.stderr)
            failed.append(seq)
    if failed:
        raise SystemExit("FAILED: " + " ".join(failed))


if __name__ == "__main__":
    main()
