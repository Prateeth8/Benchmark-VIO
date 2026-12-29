#!/usr/bin/env python3
"""Sanity check of a track folder (used by the simple test).

    python scripts/check_tracks.py <run>/input <run>/tracks

Fails if the front end produced files the estimators cannot use: a missing
file for an image, an id twice in one image, a stereo record without its
camera-0 record, positions outside the image, almost no tracks, or tracks
that do not survive from one image to the next.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import _paths  # noqa: F401
from kosha_frontend.calibration import Calibration
from kosha_frontend.tracks_io import read_frames_csv, read_tracks, track_path


def check(input_dir, tracks_dir, min_tracks: float = 30.0, min_continued: float = 0.3):
    """Returns (list of errors, dict of statistics)."""
    input_dir, tracks_dir = Path(input_dir), Path(tracks_dir)
    calib = Calibration.load(input_dir / "calibration.json")
    stamps = [int(line.split(",", 1)[0])
              for line in (input_dir / "images.csv").read_text().splitlines() if line[:1].isdigit()]
    errors = []
    frames = read_frames_csv(tracks_dir / "frames.csv") if (tracks_dir / "frames.csv").is_file() else []
    if [f["timestamp_ns"] for f in frames] != stamps:
        errors.append("frames.csv does not list exactly the images of images.csv")

    counts, continued, stereo = [], [], []
    prev = None
    for t in stamps:
        path = track_path(tracks_dir, t)
        if not path.is_file():
            errors.append(f"no track file for image {t}")
            break
        rec = read_tracks(path)
        cam0, cam1 = rec[rec["cam"] == 0], rec[rec["cam"] == 1]
        if len(rec) != len(cam0) + len(cam1):
            errors.append(f"{path.name}: camera index other than 0 or 1")
        if len(cam0) and not (np.diff(rec["cam"]) >= 0).all():
            errors.append(f"{path.name}: camera-0 records are not first")
        for name, part in (("0", cam0), ("1", cam1)):
            if len(np.unique(part["id"])) != len(part):
                errors.append(f"{path.name}: an id appears twice in camera {name}")
            cam = calib.cameras[min(int(name), calib.num_cams - 1)]
            if len(part) and (part["x"].min() < 0 or part["y"].min() < 0
                              or part["x"].max() > cam.width - 1 or part["y"].max() > cam.height - 1):
                errors.append(f"{path.name}: position outside the image of camera {name}")
        ids0 = set(cam0["id"].tolist())
        if not set(cam1["id"].tolist()) <= ids0:
            errors.append(f"{path.name}: stereo record without its camera-0 record")
        counts.append(len(cam0))
        stereo.append(len(cam1))
        if prev is not None and prev:
            continued.append(len(ids0 & prev) / len(prev))
        prev = ids0
        if len(errors) > 20:
            break

    stats = {
        "images": len(stamps),
        "tracks_median": float(np.median(counts)) if counts else 0.0,
        "continued_median": float(np.median(continued)) if continued else 0.0,
        "stereo_median": float(np.median(stereo)) if stereo else 0.0,
        "relative_pose_valid": int(sum(1 for f in frames if f["rel_valid"])),
    }
    if not errors:
        if stats["tracks_median"] < min_tracks:
            errors.append(f"median of {stats['tracks_median']:.0f} tracks per image (expected at least {min_tracks:.0f})")
        if stats["continued_median"] < min_continued:
            errors.append(f"only {100 * stats['continued_median']:.0f} % of the tracks continue into the next image")
    return errors, stats


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__)
        return 2
    errors, stats = check(argv[0], argv[1])
    print(f"tracks: {stats['images']} images, median {stats['tracks_median']:.0f} tracks per image, "
          f"{100 * stats['continued_median']:.0f} % continue into the next image, "
          f"median {stats['stereo_median']:.0f} stereo matches, relative pose on {stats['relative_pose_valid']} pairs")
    if stats["stereo_median"] == 0 and Calibration.load(Path(argv[0]) / "calibration.json").num_cams > 1:
        print("WARNING: no stereo matches on a typical image; the stereo estimators get one camera only")
    for e in errors:
        print("ERROR: " + e, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
