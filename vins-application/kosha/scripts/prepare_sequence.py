#!/usr/bin/env python3
"""Turn one LaMAria sequence into the input folder all estimators read.

    python scripts/prepare_sequence.py <data-root>/<tag> <run>/input [--max-frames N]

Reads   <sequence>/{cam0,cam1,imu0,calibration.json} (ASL layout, as
        Basalt-VIO-Kosha's run_vio.py does) and gt/pose_gt.txt if present.
Writes  images.csv        #timestamp_ns,cam0,cam1   absolute paths
        imu.csv           #timestamp_ns,wx,wy,wz,ax,ay,az
        calib.txt         for the C++ runners
        calibration.json  the same numbers for Python
        meta.json         what was read, image rate, ground-truth file

The calibration handling is that of Basalt-VIO-Kosha (kosha_vio/lamaria.py):
the pinhole calibration of the ASL folder, the IMU frame as the body frame,
and by default the "tuned" IMU noise model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import _paths  # noqa: F401
from kosha_frontend.calibration import load_lamaria_calibration
from kosha_frontend.dataset import EurocDataset

IMU_MARGIN_NS = 1_000_000_000


def load_imu_intrinsics(path: str):
    """imu_intrinsics.json of Basalt-VIO-Kosha's check_calibration.py ->
    (gyro matrix 3x3, gyro bias, accel bias)."""
    with open(path) as f:
        d = json.load(f)
    M = np.asarray(d.get("gyro_matrix", np.eye(3)), dtype=np.float64).reshape(3, 3)
    bg = np.asarray(d.get("gyro_bias", [0, 0, 0]), dtype=np.float64).reshape(3)
    ba = np.asarray(d.get("accel_bias", [0, 0, 0]), dtype=np.float64).reshape(3)
    if not (np.isfinite(M).all() and np.isfinite(bg).all() and np.isfinite(ba).all()):
        raise ValueError(f"{path}: values are not finite")
    if np.abs(M - np.eye(3)).max() > 0.1 or np.abs(bg).max() > 0.2 or np.abs(ba).max() > 3.0:
        raise ValueError(f"{path}: implausible IMU intrinsics")
    return M, bg, ba


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sequence", help="sequence folder: <data-root>/<tag>")
    p.add_argument("output", help="input folder to write")
    p.add_argument("--max-frames", type=int, default=0, help="use only the first N images (0: all)")
    p.add_argument("--calib", default=None, help="LaMAria pinhole calibration (default: <sequence>/calibration.json)")
    p.add_argument("--gt", default=None, help="ground truth (default: <sequence>/gt/pose_gt.txt if it exists)")
    p.add_argument("--imu-noise", choices=["tuned", "datasheet"], default="tuned",
                   help="tuned: the noise model Basalt-VIO-Kosha uses since version 3 (default); "
                        "datasheet: the densities of the calibration file")
    p.add_argument("--imu-noise-scale", type=float, default=1.0)
    p.add_argument("--imu-intrinsics", default=None,
                   help="imu_intrinsics.json written by Basalt-VIO-Kosha's check_calibration.py: "
                        "corrects the raw IMU samples (gyroscope matrix, both biases)")
    p.add_argument("--imu-time-shift-ns", type=int, default=0,
                   help="added to every IMU timestamp")
    p.add_argument("--cam-time-offset-s", type=float, default=0.0,
                   help="t_imu = t_cam + offset, passed on to estimators that model it")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    seq = Path(args.sequence).resolve()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    dataset = EurocDataset(str(seq))
    n = len(dataset)
    if args.max_frames > 0:
        n = min(n, args.max_frames)
    if n < 2:
        raise SystemExit(f"{seq}: fewer than two images")
    stamps = dataset.image_t_ns[:n]
    if not (np.diff(stamps) > 0).all():
        raise SystemExit(f"{seq}: image timestamps do not increase")

    # --- calibration --------------------------------------------------------
    calib_path = args.calib or str(seq / "calibration.json")
    calib = load_lamaria_calibration(calib_path, args.imu_noise, args.imu_noise_scale,
                                     num_cams=2 if dataset.stereo else 1)
    calib.cam_time_offset_s = float(args.cam_time_offset_s)
    calib.image_rate = float(1e9 / np.median(np.diff(stamps)))

    first = dataset.load_images(0)
    for cam, (img, c) in enumerate(zip(first, calib.cameras)):
        h, w = img.shape[:2]
        if (w, h) != (c.width, c.height):
            raise SystemExit(f"cam{cam}: image is {w} x {h} but the calibration says "
                             f"{c.width} x {c.height}: wrong calibration file for these images?")
    image_info = f"{first[0].dtype}, shape {first[0].shape}"

    # --- IMU ----------------------------------------------------------------
    t_imu = dataset.imu_t_ns + int(args.imu_time_shift_ns)
    gyro, accel = dataset.gyro, dataset.accel
    if args.imu_intrinsics:
        M, bg, ba = load_imu_intrinsics(args.imu_intrinsics)
        gyro = gyro @ M.T - bg
        accel = accel - ba
    keep = (t_imu >= stamps[0] - IMU_MARGIN_NS) & (t_imu <= stamps[-1] + IMU_MARGIN_NS)
    t_imu, gyro, accel = t_imu[keep], gyro[keep], accel[keep]
    if len(t_imu) < 10 or t_imu[0] > stamps[0] or t_imu[-1] < stamps[-1]:
        print(f"WARNING: the IMU samples ({len(t_imu)}) do not cover the images "
              f"({stamps[0]}..{stamps[-1]} ns)", file=sys.stderr)
    imu_rate = float(1e9 / np.median(np.diff(t_imu))) if len(t_imu) > 1 else 0.0
    if imu_rate > 0 and abs(imu_rate - calib.imu_rate) > 0.2 * calib.imu_rate:
        print(f"note: IMU rate from the timestamps is {imu_rate:.1f} Hz, the calibration says "
              f"{calib.imu_rate:.1f} Hz; using the measured rate")
        calib.imu_rate = imu_rate

    # --- write --------------------------------------------------------------
    with open(out / "images.csv", "w") as f:
        f.write("#timestamp_ns,cam0,cam1\n")
        for i in range(n):
            paths = [str(Path(p).resolve()) for p in dataset._paths[i]]
            if any("," in p for p in paths):
                raise SystemExit(f"image path contains a comma: {paths}")
            f.write(f"{int(stamps[i])}," + ",".join(paths) + "\n")
    with open(out / "imu.csv", "w") as f:
        f.write("#timestamp_ns,wx,wy,wz,ax,ay,az\n")
        for t, g, a in zip(t_imu.tolist(), gyro.tolist(), accel.tolist()):
            f.write(f"{t},{g[0]!r},{g[1]!r},{g[2]!r},{a[0]!r},{a[1]!r},{a[2]!r}\n")
    calib.save(out / "calibration.json")
    calib.save_text(out / "calib.txt")

    gt = args.gt or (str(seq / "gt" / "pose_gt.txt") if (seq / "gt" / "pose_gt.txt").is_file() else None)
    if gt and not Path(gt).is_file():
        raise SystemExit(f"--gt: {gt} does not exist")
    meta = {
        "sequence": str(seq),
        "tag": seq.name,
        "frames": int(n),
        "frames_in_sequence": int(len(dataset)),
        "cameras": calib.num_cams,
        "first_image_ns": int(stamps[0]),
        "last_image_ns": int(stamps[-1]),
        "duration_s": float((stamps[-1] - stamps[0]) * 1e-9),
        "image_rate_hz": calib.image_rate,
        "image": image_info,
        "imu_samples": int(len(t_imu)),
        "imu_rate_hz": imu_rate,
        "calibration": str(Path(calib_path).resolve()),
        "imu_noise": args.imu_noise,
        "imu_noise_scale": args.imu_noise_scale,
        "imu_intrinsics": args.imu_intrinsics,
        "imu_time_shift_ns": args.imu_time_shift_ns,
        "ground_truth": str(Path(gt).resolve()) if gt else None,
    }
    with open(out / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"{seq.name}: {n} of {len(dataset)} images, {meta['duration_s']:.1f} s at "
          f"{calib.image_rate:.1f} Hz, {calib.num_cams} camera(s), {image_info}; "
          f"{len(t_imu)} IMU samples at {imu_rate:.0f} Hz")
    c0 = calib.cameras[0]
    print(f"cam0: {c0.width} x {c0.height}, fx {c0.fx:.2f} fy {c0.fy:.2f} cx {c0.cx:.2f} cy {c0.cy:.2f}"
          + (f"; stereo baseline {calib.baseline() * 100:.1f} cm" if calib.num_cams > 1 else ""))
    print(f"IMU noise ({args.imu_noise}, x{args.imu_noise_scale:g}): accelerometer {calib.acc_noise:.2e}, "
          f"gyroscope {calib.gyr_noise:.2e}, bias walks {calib.acc_walk:.2e} / {calib.gyr_walk:.2e}")
    print(f"ground truth: {gt or 'none'}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
