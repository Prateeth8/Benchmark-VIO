#!/usr/bin/env python3
"""Run the unmodified OpenVINS estimator (the baseline) on a sequence and
compare the trajectory with the ground truth.

    python run_openvins.py R_01_easy                     one LaMAria sequence
    python run_openvins.py R_01_easy R_03_easy           several
    python run_openvins.py R_01_easy --max-frames 400    the first 400 frames
    python run_openvins.py R_01_easy --cameras 1         monocular
    python run_openvins.py R_01_easy --frontend disk     DISK + LightGlue tracks in place of OpenVINS's KLT tracker
    python run_openvins.py R_01_easy --frontend disk_magsac      the same with MAGSAC++ outlier rejection (custom2)
    python run_openvins.py R_01_easy --frontend disk_ransac      the same with RANSAC in place of MAGSAC++ (custom3)
    python run_openvins.py R_01_easy --frontend eloftr           Efficient LoFTR (Hugging Face) tracks, no outlier rejection
    python run_openvins.py --dataset euroc --frontend disk       the same on EuRoC (stereo, as its configuration)
    python run_openvins.py --dataset euroc               EuRoC machine hall, MH_01 ... MH_05
    python run_openvins.py --dataset euroc MH_01_easy    one of them
    python run_openvins.py --dataset tumvi               TUM-VI: every corridor / room bag that is there
    python run_openvins.py --dataset tumvi --frontend disk       DISK + LightGlue tracks on TUM-VI (stereo, masks)
    python run_openvins.py --dataset monado MIO09 --frontend disk   Monado SLAM dataset (Valve Index, fisheye stereo)
    python run_openvins.py --dataset kosha seg0 --frontend disk  a Kosha recording (rectified stereo video + IMU):
                                                         one segment of its existing VIO, compared with that VIO

    reads   $LAMARIA_ROOT/<tag>/{cam0,cam1,imu0,calibration.json,gt/pose_gt.txt}
            (default /workspace/prateeth/lamaria/data/training)
    euroc:  $EUROC_ZIPS/machine_hall.zip (default /workspace/prateeth/Euroc-Mav-Hall); a sequence is unpacked
            when a run needs it into $DATA_CACHE/euroc (default /root/openvins/data). It runs with the
            configuration OpenVINS ships for EuRoC (config/euroc_mav), unchanged.
    tumvi:  $TUMVI_BAGS/dataset-<sequence>_512_16.bag (default /workspace/prateeth/tum-vi-v1-data), read into
            $DATA_CACHE/tumvi when a run needs it; configuration config/tum_vi of OpenVINS, unchanged.
    kosha:  $KOSHA_ROOT/<session>/{video,spans,vio} (default /workspace/prateeth/kosha-v1-data, the first session
            or $KOSHA_SESSION); a segment is decoded into $DATA_CACHE/kosha (kosha_openvins/kosha.py). The
            reference of the metrics is the trajectory of the existing VIO (vio/0000.mcap), not a ground truth.

OpenVINS (ov_core, ov_init, ov_msckf) is built without ROS and is not changed:
its own KLT tracker, initializer and MSCKF run. kosha_serial_msckf feeds it
the image files and the IMU the way its ROS serial node does from a bag.

--frontend disk: the front end of Basalt-VIO-Kosha (DISK keypoints, LightGlue matching, KLT optical flow for the
tracks LightGlue does not match; kornia; no MAGSAC++ unless --magsac)
finds the tracks of every image first (kosha_openvins/disk_tracks.py, on the GPU), and kosha_serial_msckf gives
them to OpenVINS in place of the points of its KLT tracker. Everything after the tracker is the same.

Results: <output-root>/<run-name>/<dataset>/<sequence>/<baseline|disk>/  (the files of openvio/kosha)
    metrics.csv              ATE, APE rotation, RTE, RRE (rmse/mean/median/std/min/max)
    imu_report.csv           gyroscope / accelerometer bias over the run, and the online
    imu_bias_plot.png        corrections: camera-IMU time offset, extrinsic rotation and translation
    trajectory_plot.png      x-z, y-z, x-y and 3D: estimate vs ground truth
    reconstruction.ply       features OpenVINS triangulated (active tracks, SLAM features), colored
                             with the image intensity (world frame of the estimate)
    latency.csv              ms per frame of every stage, its share, CPU cores in use
    config/                  the OpenVINS configuration of the run (estimator + Kalibr files)
    openvins.log, frames.csv, timing.txt   output of the estimator; state per image; its own stage times
    estimate.txt, trajectory_tum.txt       poses (world_from_imu), time in ns / in s
    run_info.json            options and the numbers printed at the end
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shlex
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OPENVINS = HERE.parent

DEFAULT_LAMARIA_ROOT = "/workspace/prateeth/lamaria/data/training"
DEFAULT_OUTPUT_ROOT = "/workspace/prateeth/benchmark-vio-out/openvins"
LAMARIA_SEQUENCES = ["R_01_easy", "R_03_easy"]
# --frontend -> name of the result folder. disk = custom1 (DISK + LightGlue), disk_magsac = custom2 (+ MAGSAC++),
# disk_ransac = custom3 (+ RANSAC)
VARIANTS = {"klt": "baseline", "disk": "disk", "disk_magsac": "disk_magsac", "disk_ransac": "disk_ransac",
            "eloftr": "eloftr"}  # eloftr = Efficient LoFTR (Hugging Face) in place of DISK + LightGlue


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OpenVINS (unmodified) on LaMAria, with the outputs of the benchmark")
    p.add_argument("tags", nargs="*", metavar="SEQUENCE",
                   help=f"default: {' '.join(LAMARIA_SEQUENCES)} (lamaria), MH_01_easy ... MH_05_difficult (euroc), "
                        "the corridor and room bags that are there (tumvi)")
    p.add_argument("--dataset", choices=["lamaria", "euroc", "tumvi", "kosha", "monado"], default="lamaria")
    p.add_argument("--data-root", default=os.environ.get("LAMARIA_ROOT", DEFAULT_LAMARIA_ROOT))
    p.add_argument("--output-root", default=os.environ.get("OUTPUT_ROOT", DEFAULT_OUTPUT_ROOT))
    p.add_argument("--run-name", default=None,
                   help="results go to <output-root>/<run-name>/<dataset>/<sequence>/baseline (default: date_time)")
    p.add_argument("--max-frames", type=int, default=0, help="0 = all frames")

    g = p.add_argument_group("ground truth / evaluation (as in Basalt-VIO-Kosha)")
    g.add_argument("--gt", default=None, help="ground-truth trajectory (default: <sequence>/gt/pose_gt.txt)")
    g.add_argument("--gt-format", choices=["auto", "tum", "euroc"], default="auto")
    g.add_argument("--gt-sensor", choices=["auto", "cam0", "imu", "marker"], default="auto",
                   help="frame of the GT poses; marker: an unknown fixed rotation against the IMU, estimated from the data")
    g.add_argument("--align", choices=["se3", "sim3"], default="se3")
    g.add_argument("--gt-max-gap-ms", type=float, default=200.0)
    g.add_argument("--relative-interval-s", type=float, default=1.0)

    g = p.add_argument_group("front end")
    g.add_argument("--frontend", choices=["klt", "disk", "disk_magsac", "disk_ransac", "eloftr"], default="klt",
                   help="klt: OpenVINS's own KLT tracker (the baseline); disk: DISK + LightGlue tracks, unmatched tracks "
                        "followed by KLT optical flow (the front end of Basalt-VIO-Kosha without MAGSAC++), in place of it")
    g.add_argument("--device", default=None, help="disk: cuda / cuda:0 / cpu (default: cuda when available)")
    g.add_argument("--max-detections", type=int, default=1024, help="disk: DISK keypoints per image")
    g.add_argument("--grid-size", type=int, default=40, help="disk: a new track at most once per cell of this size [px]")
    g.add_argument("--magsac", action="store_true",
                   help="disk: add MAGSAC++ outlier rejection (default: none, every LightGlue match and flow track is kept)")
    g.add_argument("--fp32-matcher", action="store_true",
                   help="disk: LightGlue in single precision (default: half precision on the GPU, faster)")
    g.add_argument("--no-preprocess", action="store_true", help="disk: no CLAHE / bilateral / unsharp mask")
    g.add_argument("--io-workers", type=int, default=16, help="disk: threads reading images ahead")

    g = p.add_argument_group("OpenVINS")
    g.add_argument("--binary", default=os.environ.get(
        "OPENVINS_BIN", str(OPENVINS / "build_kosha" / "kosha_serial_msckf")), help="the runner executable")
    g.add_argument("--init", choices=["openvins", "standstill"], default="openvins",
                   help="openvins: OpenVINS's own initializer (with its dynamic method); standstill: start 0.5 s "
                        "after the first image at rest, attitude from the accelerometer, for a recording on which "
                        "the initializer does not succeed")
    g.add_argument("--cameras", type=int, choices=[1, 2], default=2,
                   help="2: both cameras, each tracked on its own (binocular); 1: cam0 only")
    g.add_argument("--imu-noise", choices=["openvins", "kosha", "datasheet"], default=None,
                   help="default: openvins, and datasheet (the values of calib.json) for --dataset kosha. openvins: the noise OpenVINS ships for a hand-held consumer IMU "
                        "(config/tum_vi/kalibr_imu_chain.yaml); kosha: the model of Basalt-VIO-Kosha; "
                        "datasheet: the densities of the calibration file")
    g.add_argument("--imu-noise-scale", type=float, default=1.0)
    g.add_argument("--ov-set", action="append", default=[], metavar="KEY=VALUE",
                   help="set a key of estimator_config.yaml, e.g. --ov-set num_pts=300 (may be repeated)")
    p.add_argument("--list", action="store_true", help="print the sequences this call would run and stop")
    args = p.parse_args()
    if not args.tags:
        from kosha_openvins import euroc, kosha, monado, tumvi
        args.tags = list({"lamaria": lambda: LAMARIA_SEQUENCES, "euroc": lambda: euroc.SEQUENCES,
                          "tumvi": tumvi.available, "kosha": kosha.default_tags,
                          "monado": monado.default_tags}[args.dataset]())
        if not args.tags and args.dataset == "monado":
            p.error(f"no Monado sequence zip under {monado.root()}")
        if not args.tags:
            p.error(f"no TUM-VI bag (dataset-<sequence>_512_16.bag) in {tumvi.bag_path('x').parent}")
    args.ransac = args.frontend == "disk_ransac"  # custom3: the same check with plain RANSAC
    if args.frontend in ("disk_magsac", "disk_ransac"):
        args.magsac = True  # custom2 / custom3: the matches and flow tracks of every frame are checked
    if args.imu_noise is None:
        args.imu_noise = "datasheet" if args.dataset == "kosha" else "openvins"
    if args.list:
        print(" ".join(args.tags))
        sys.exit(0)
    args.run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    args.command = " ".join(shlex.quote(a) for a in sys.argv)
    if args.gt and len(args.tags) > 1:
        p.error("--gt applies to a single sequence")
    args.overrides = {}
    for item in args.ov_set:
        key, sep, value = item.partition("=")
        if not sep or not re.fullmatch(r"[a-z0-9_]+", key):
            p.error(f"--ov-set {item!r}: expected KEY=VALUE")
        args.overrides[key] = value
    return args


def run_estimator(args, config: Path, frames_csv: Path, imu_csv: Path, out_dir: Path, tracks_dir=None) -> dict:
    """Run kosha_serial_msckf; its output goes to the terminal and to openvins.log."""
    from kosha_openvins.reports import ResourceMonitor, parse_stage_times

    for stale in ("estimate.txt", "frames.csv", "reconstruction.ply", "timing.txt"):
        if (out_dir / stale).exists():
            (out_dir / stale).unlink()
    cmd = [args.binary, str(config), str(frames_csv), str(imu_csv), str(out_dir), args.init]
    if tracks_dir is not None:
        cmd.append(str(tracks_dir))
    print("running: " + " ".join(shlex.quote(c) for c in cmd), flush=True)
    info = {"command": cmd, "initialized_image": None, "stopped": None, "map_points": None, "summary": {}}
    started = time.perf_counter()
    monitor = ResourceMonitor(gpu=False)
    shown = 0
    with monitor, open(out_dir / "openvins.log", "w") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                errors="replace", bufsize=1)
        for line in proc.stdout:
            log.write(line)
            log.flush()
            # OpenVINS prints several lines per image: the log has all, the terminal the runner's and the errors
            plain = re.sub(r"\x1b\[[0-9;]*m", "", line)
            if "[kosha]" in plain or "ERROR" in plain.upper() or "[init]" in plain.lower() or shown < 60:
                sys.stdout.write(line)
                sys.stdout.flush()
                shown += 1
            m = re.search(r"Initialized \((.*?)\) at image (\d+)", plain)
            if m and info["initialized_image"] is None:
                info["initialized_image"] = int(m.group(2))
            m = re.search(r"Odometry stopped at image (\d+): (.*)", plain)
            if m:
                info["stopped"] = {"image": int(m.group(1)), "reason": m.group(2).strip()}
            m = re.search(r"Map: (\d+) points", plain)
            if m:
                info["map_points"] = int(m.group(1))
            m = re.search(r"Run summary: (.*)", plain)
            if m:
                info["summary"] = dict(re.findall(r"(\w+)=([-+0-9.eE]+)", m.group(1)))
        info["returncode"] = proc.wait()
    info["wall_s"] = time.perf_counter() - started
    info["utilization"] = monitor.summary()
    info["stage_ms"] = parse_stage_times((out_dir / "openvins.log").read_text(errors="replace"))
    sys.stdout.flush()
    return info


def evaluate_run(args, rig, gt_path, out_dir: Path, num_frames: int, dataset) -> dict:
    """Compare estimate.txt with the ground truth (as run_vio.py of Basalt-VIO-Kosha):
    metrics.csv, trajectory_plot.png, trajectory_tum.txt."""
    from kosha_openvins.evaluation import (Trajectory, body_rotation_offset, evaluate, load_trajectory,
                                           write_metrics_csv)
    from kosha_openvins.plotting import plot_trajectories, plot_xyz_time

    est = load_trajectory(str(out_dir / "estimate.txt"), "tum")
    with open(out_dir / "trajectory_tum.txt", "w") as f:
        for t, p, q in zip(est.t_ns, est.pos, est.quat):
            f.write(f"{int(t) / 1e9:.9f} " + " ".join(f"{float(v):.9f}" for v in (*p, *q)) + "\n")

    span_ns = int(dataset.image_t_ns[num_frames - 1] - dataset.image_t_ns[0])
    covered = float((est.t_ns[-1] - est.t_ns[0]) / span_ns) if span_ns > 0 else float("nan")
    steps = np.linalg.norm(np.diff(est.pos, axis=0), axis=1)
    out = {"poses": len(est), "frames": num_frames, "covered_fraction": covered,
           "path_length_m": float(steps.sum())}
    print(f"trajectory: {len(est)} poses for {num_frames} frames, "
          f"{100.0 * covered:.1f} % of the sequence time, path length {out['path_length_m']:.1f} m")
    if not gt_path:
        print("no ground truth: no metrics.csv; trajectory_plot.png shows the estimate only")
        plot_trajectories(str(out_dir / "trajectory_plot.png"), est.pos, est.pos[:1],
                          title="Estimate (no ground truth for this sequence; world frame of the estimate)")
        plot_xyz_time(str(out_dir / "trajectory_xyz_time.png"), est.t_ns, est.pos,
                      title="Estimate against time (no ground truth for this sequence)")
        return out
    gt = load_trajectory(str(gt_path), args.gt_format)
    ref_label = "existing VIO" if args.dataset == "kosha" else "ground truth"
    T_i_c0 = rig.T_i_c(0) if rig is not None else None

    def run_eval(sensor: str):
        T = T_i_c0 if sensor == "cam0" else None
        if sensor == "marker":
            # the frame of the ground truth is rotated against the IMU by an unknown fixed rotation
            # (the motion-capture marker of TUM-VI): that rotation is taken from the data
            T = body_rotation_offset(Trajectory(est.t_ns, est.pos, est.quat), gt, args.align,
                                     int(args.gt_max_gap_ms * 1e6))
            angle = np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)))
            print(f"GT frame: motion-capture marker, rotated {angle:.2f} deg against the IMU frame "
                  "(fixed rotation estimated from the data and removed; the lever arm is not)")
        return evaluate(
            Trajectory(est.t_ns, est.pos, est.quat), gt,
            T_body_sensor=T,
            align=args.align, max_gap_ns=int(args.gt_max_gap_ms * 1e6), delta_s=args.relative_interval_s,
        )

    gt_sensor = args.gt_sensor
    if gt_sensor == "auto" and args.dataset == "kosha":
        gt_sensor = "imu"  # /vio/pose of the existing VIO is the pose of the IMU
    if gt_sensor == "auto" and rig is None:
        # EuRoC: the ground truth is the pose of the IMU (body) frame; TUM-VI bags: of the motion-capture marker
        gt_sensor = "marker" if args.dataset == "tumvi" else "imu"
    try:
        if gt_sensor == "auto":
            # cam0 and the IMU differ by a large fixed rotation, so the wrong
            # choice shows up as a constant orientation error of that size.
            trials = {s: run_eval(s) for s in ("cam0", "imu")}
            gt_sensor = min(trials, key=lambda s: trials[s].metrics["APE_rotation"]["median"])
            result = trials[gt_sensor]
            print("GT frame auto-detected: " + gt_sensor + " (median rotation error "
                  + ", ".join(f"{s}: {r.metrics['APE_rotation']['median']:.1f} deg" for s, r in trials.items()) + ")")
        else:
            result = run_eval(gt_sensor)
    except ValueError as exc:  # too few poses, or no overlap in time with the GT
        print(f"no comparison with the ground truth: {exc}")
        plot_xyz_time(str(out_dir / "trajectory_xyz_time.png"), est.t_ns, est.pos,
                      title="Estimate against time (no comparison: " + str(exc)[:80] + ")")
        out["evaluation_error"] = str(exc)
        return out
    result.info["gt_sensor"] = gt_sensor
    write_metrics_csv(result, str(out_dir / "metrics.csv"))
    for name, s in result.metrics.items():
        print(f"{name:13s} [{result.units[name]:3s}] rmse {s['rmse']:.4f}  mean {s['mean']:.4f}  median {s['median']:.4f}")
    in_span = int(((gt.t_ns >= dataset.image_t_ns[0]) & (gt.t_ns <= dataset.image_t_ns[num_frames - 1])).sum())
    print(f"alignment: {args.align}, scale {result.scale:.4f}, {result.num_matched} GT poses evaluated "
          f"of {in_span} in the processed part of the sequence")
    lo, hi = max(est.t_ns[0], gt.t_ns[0]), min(est.t_ns[-1], gt.t_ns[-1])
    e_sel = (est.t_ns >= lo) & (est.t_ns <= hi)
    g_sel = (gt.t_ns >= lo) & (gt.t_ns <= hi)
    ate = result.metrics["ATE"]
    plot_trajectories(
        str(out_dir / "trajectory_plot.png"), result.est_aligned[e_sel], gt.pos[g_sel],
        title=(("OpenVINS vs the existing VIO" if args.dataset == "kosha" else "OpenVINS vs ground truth")
               + f" ({args.align} aligned)  -  "
               f"ATE rmse {ate['rmse']:.3f} m, median {ate['median']:.3f} m"),
    )
    plot_xyz_time(str(out_dir / "trajectory_xyz_time.png"), est.t_ns[e_sel], result.est_aligned[e_sel],
                  gt.t_ns[g_sel], gt.pos[g_sel], ref_label=ref_label,
                  title=f"Position against time: OpenVINS ({args.align} aligned) and the {ref_label}  -  "
                        f"ATE rmse {ate['rmse']:.3f} m")
    out.update({"metrics": result.metrics, "gt_sensor": gt_sensor, "alignment": args.align,
                "alignment_scale": result.scale, "evaluated_gt_poses": result.num_matched,
                "gt_poses_in_span": in_span})
    return out


def run_sequence(args: argparse.Namespace, tag: str) -> bool:
    """One sequence. Returns False when OpenVINS did not finish it (what it wrote is still evaluated)."""
    from kosha_openvins import reports
    from kosha_openvins.calibration import imu_noise, load_rig
    from kosha_openvins.config import (KOSHA_SETTINGS, LAMARIA_SETTINGS, copy_openvins_config, read_timing,
                                       write_openvins_config)
    from kosha_openvins.dataset import EurocDataset

    if args.dataset == "euroc":
        from kosha_openvins import euroc
        seq = euroc.ensure(tag, args.max_frames)
        calib = None  # the calibration is in OpenVINS's config/euroc_mav
        gt_path = Path(args.gt) if args.gt else (seq / "mav0" / "state_groundtruth_estimate0" / "data.csv")
    elif args.dataset == "tumvi":
        from kosha_openvins import tumvi
        seq = tumvi.ensure(tag, args.max_frames)
        calib = None  # the calibration is in OpenVINS's config/tum_vi
        gt_path = Path(args.gt) if args.gt else (seq / "gt" / "pose_gt.txt")
    elif args.dataset == "monado":
        from kosha_openvins import monado
        seq = monado.ensure(tag, args.max_frames)
        calib = None  # fisheye cameras: extras/calibration.json of the dataset, written as a Kalibr file below
        gt_path = Path(args.gt) if args.gt else monado.gt_file(seq)
    elif args.dataset == "kosha":
        from kosha_openvins import kosha
        seq = kosha.ensure(tag, args.max_frames)  # rectified pinhole pair, in the layout of a LaMAria sequence
        calib = seq / "calibration.json"
        gt_path = Path(args.gt) if args.gt else (seq / "gt" / "pose_gt.txt")
    else:
        seq = Path(args.data_root) / tag
        calib = seq / "calibration.json"
        gt_path = Path(args.gt) if args.gt else (seq / "gt" / "pose_gt.txt")
        for path in (seq, calib):
            if not path.exists():
                raise FileNotFoundError(f"{path} does not exist")
    gt_path = gt_path if gt_path.is_file() else None
    variant = VARIANTS[args.frontend]
    out_dir = Path(args.output_root) / args.run_name / args.dataset / tag / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"dataset {args.dataset}, sequence {tag}, OpenVINS "
          + ("(unmodified, its own KLT tracker)" if args.frontend == "klt" else "with Efficient LoFTR tracks" if args.frontend == "eloftr"
             else "with DISK + LightGlue tracks"
             + (" + RANSAC" if args.ransac else " + MAGSAC++" if args.magsac else "")))
    print(f"output folder: {out_dir}")
    info = {"dataset": args.dataset, "sequence": tag, "frontend_key": variant,
            "options": {k: v for k, v in sorted(vars(args).items())}, "machine": reports.machine()}

    def save_info():
        with open(out_dir / "run_info.json", "w") as f:
            json.dump(info, f, indent=2, default=str)

    save_info()
    if not Path(args.binary).is_file():
        raise SystemExit(f"{args.binary} does not exist. Build it once with:\n  bash {HERE / 'scripts' / 'setup_pod.sh'}")

    # --- data ---------------------------------------------------------------------
    rig = load_rig(str(calib)) if calib else None
    dataset = EurocDataset(str(seq))
    cameras = min(args.cameras, rig.num_cams if rig else 2, 2 if dataset.stereo else 1)
    num_frames = len(dataset) if args.max_frames <= 0 else min(len(dataset), args.max_frames)
    duration = (dataset.image_t_ns[num_frames - 1] - dataset.image_t_ns[0]) / 1e9
    imu_rate = (len(dataset.imu_t_ns) - 1) / max((dataset.imu_t_ns[-1] - dataset.imu_t_ns[0]) / 1e9, 1e-9)
    print(f"data: {dataset.root}, {num_frames} of {len(dataset)} frames ({duration:.1f} s), "
          f"IMU {imu_rate:.0f} Hz, cameras used: {cameras}")
    for cam in range(cameras if rig else 0):
        fx, fy, cx, cy = rig.K[cam]
        print(f"camera {cam}: pinhole {rig.size[cam][0]} x {rig.size[cam][1]}, "
              f"fx {fx:.2f} fy {fy:.2f} cx {cx:.2f} cy {cy:.2f}")

    # the images and the IMU as the runner reads them
    frames_csv, imu_csv = out_dir / "input_frames.csv", out_dir / "input_imu.csv"
    with open(frames_csv, "w") as f:
        f.write("#timestamp [ns],cam0 image,cam1 image\n")
        for i in range(num_frames):
            f.write(",".join([str(int(dataset.image_t_ns[i]))] + [str(p) for p in dataset._paths[i][:cameras]]) + "\n")
    t_end = int(dataset.image_t_ns[num_frames - 1]) + 1_000_000_000  # a second past the last image
    with open(imu_csv, "w") as f:
        f.write("#timestamp [ns],w_x,w_y,w_z [rad/s],a_x,a_y,a_z [m/s^2]\n")
        for t, g, a in zip(dataset.imu_t_ns, dataset.gyro, dataset.accel):
            if int(t) > t_end:
                break
            # float(): the repr of a numpy scalar is "np.float64(...)" from numpy 2 on
            f.write(f"{int(t)}," + ",".join(repr(float(v)) for v in (*g, *a)) + "\n")

    # --- configuration ------------------------------------------------------------
    extra = (", " + ", ".join(f"{k}={v}" for k, v in args.overrides.items())) if args.overrides else ""
    if args.dataset == "monado":
        m_rig, m_noise, m_path = monado.load_calibration()
        noise = imu_noise(monado.noise_source(m_noise, m_path), args.imu_noise, args.imu_noise_scale)
        print(f"calibration: {m_path}: {monado.describe(m_rig)}")
        print(monado.check_imu(dataset.gyro, dataset.accel))
        config = write_openvins_config(out_dir / "config", m_rig, noise, cameras, round(imu_rate),
                                       out_dir / "timing.txt", args.overrides, args.init, settings=monado.SETTINGS)
        print(f"OpenVINS configuration: {config} (config/tum_vi/estimator_config.yaml with: "
              + ", ".join(f"{k}={v[0]}" for k, v in monado.SETTINGS.items()) + extra + f"); start: {args.init}")
        print(f"IMU noise model ({args.imu_noise}, x{args.imu_noise_scale:g}): gyroscope {noise['gyro_noise']:.2e}, "
              f"accelerometer {noise['accel_noise']:.2e}, bias random walks {noise['gyro_walk']:.2e} / "
              f"{noise['accel_walk']:.2e}")
    elif rig is None:
        shipped = {"euroc": "euroc_mav", "tumvi": "tum_vi"}[args.dataset]
        config = copy_openvins_config(out_dir / "config", shipped, cameras, out_dir / "timing.txt",
                                      args.overrides, args.init)
        print(f"OpenVINS configuration: {config} (config/{shipped} as OpenVINS ships it{extra}); start: {args.init}")
    else:
        noise = imu_noise(rig, args.imu_noise, args.imu_noise_scale)
        settings, timeshift = LAMARIA_SETTINGS, 0.0
        if args.dataset == "kosha":
            settings = KOSHA_SETTINGS
            timeshift = float(json.loads(calib.read_text())["kosha"]["timeshift_cam_imu_s"])
            print(f"camera-IMU time offset (start value, estimated online): {1000.0 * timeshift:.3f} ms; "
                  f"stereo baseline {100.0 * rig.baseline():.2f} cm")
        config = write_openvins_config(out_dir / "config", rig, noise, cameras, round(imu_rate),
                                       out_dir / "timing.txt", args.overrides, args.init, settings=settings,
                                       timeshift_cam_imu=timeshift)
        print(f"OpenVINS configuration: {config} (config/tum_vi/estimator_config.yaml with: "
              + ", ".join(f"{k}={v[0]}" for k, v in settings.items()) + extra + f"); start: {args.init}")
        print(f"IMU noise model ({args.imu_noise}, x{args.imu_noise_scale:g}): gyroscope {noise['gyro_noise']:.2e}, "
              f"accelerometer {noise['accel_noise']:.2e}, bias random walks {noise['gyro_walk']:.2e} / "
              f"{noise['accel_walk']:.2e}")

    # --- estimator ----------------------------------------------------------------
    front, tracks_dir = {}, None
    if args.frontend != "klt":
        from kosha_openvins.disk_tracks import run_frontend
        front_rig, stereo = rig, args.dataset == "kosha"  # kosha: a rectified stereo pair (use_stereo: true)
        if rig is None:
            # the calibration and the camera use (stereo) of the OpenVINS configuration of this run
            from kosha_openvins.cameras import rig_from_kalibr
            front_rig = rig_from_kalibr(str(config.parent / "kalibr_imucam_chain.yaml"), cameras)
            stereo = re.search(r"^use_stereo:\s*true", config.read_text(), re.M) is not None
        # the track files go to the pod's local disk (the results folder is a slow network volume)
        tracks_dir = (Path(os.environ.get("TRACKS_SCRATCH", "/root/openvins/scratch")) / args.run_name
                      / args.dataset / tag / variant / "tracks")
        front = run_frontend(args, dataset, front_rig, cameras, num_frames, out_dir, info["machine"]["cpu_count"],
                             stereo, tracks_dir)
        info["frontend"] = front
        save_info()
    est = run_estimator(args, config, frames_csv, imu_csv, out_dir, tracks_dir)
    info["openvio"] = est  # the key summarize.py of openvio/kosha reads
    save_info()
    init = est["initialized_image"]
    print(f"OpenVINS: exit code {est['returncode']} after {est['wall_s']:.1f}s"
          + (f" ({num_frames / est['wall_s']:.1f} frames per second)" if est["wall_s"] > 0 else "")
          + (f", initialized at image {init}" if init is not None else ", NOT initialized"))
    if est["stopped"]:
        print(f"OpenVINS stopped at image {est['stopped']['image']}: {est['stopped']['reason']}")
    if est["map_points"] is not None:
        print(f"reconstruction.ply: {est['map_points']} points with intensity colors")

    # --- latency table (also for a run without a trajectory) -----------------------
    stages = dict(est["stage_ms"])
    own = read_timing(out_dir / "timing.txt")  # OpenVINS's own times of its stages
    if own:
        stages.pop("openvins", None)
        stages.update(own)
    info["openvio"]["stage_ms"] = stages
    rows = reports.write_latency(out_dir / "latency.csv", num_frames, front.get("mean_stage_ms") or {}, stages,
                                 est["wall_s"], front.get("utilization"), est["utilization"],
                                 info["machine"]["cpu_count"])
    reports.print_latency(rows)

    # --- speed and the cores / GPU in use, per phase ---------------------------------
    with open(out_dir / "performance.csv", "w") as f:
        f.write("phase,frames,wall_s,frames_per_s,cpu_cores_mean,cpu_cores_max,cpu_cores_available,"
                "gpu_util_mean_percent,gpu_util_max_percent,gpu_mem_max_mb\n")
        phases = [("OpenVINS (C++, CPU)", est["wall_s"], est["utilization"])]
        if front:
            phases.insert(0, ("front end DISK + LightGlue (Python, GPU)", front["wall_s"], front["utilization"]))
        for name, wall, use in phases:
            cell = lambda v, digits=2: "" if v is None else f"{v:.{digits}f}"
            fps = num_frames / wall if wall > 0 else None
            f.write(",".join([name, str(num_frames), cell(wall, 1), cell(fps), cell(use.get("cpu_cores_mean")),
                              cell(use.get("cpu_cores_max")), str(info["machine"]["cpu_count"] or ""),
                              cell(use.get("gpu_util_mean"), 0), cell(use.get("gpu_util_max"), 0),
                              cell(use.get("gpu_mem_max_mb"), 0)]) + "\n")
            print(f"{name}: {cell(fps)} frames/s, {cell(use.get('cpu_cores_mean'))} CPU cores "
                  f"(max {cell(use.get('cpu_cores_max'))}) of {info['machine']['cpu_count']}"
                  + (f", GPU {cell(use.get('gpu_util_mean'), 0)} % (max {cell(use.get('gpu_util_max'), 0)} %), "
                     f"{cell(use.get('gpu_mem_max_mb'), 0)} MB" if use.get("gpu_util_mean") is not None else ""))

    estimate = out_dir / "estimate.txt"
    if not estimate.is_file() or sum(1 for line in open(estimate) if not line.startswith("#")) < 2:
        save_info()
        raise RuntimeError(f"OpenVINS wrote no poses (see {out_dir / 'openvins.log'})")

    # --- IMU biases and corrections ---------------------------------------------------
    imu = reports.imu_report(out_dir / "frames.csv", out_dir / "openvins.log", out_dir)
    info["imu"] = imu
    if imu:
        c = imu["corrections"]
        print(f"IMU: gyroscope bias {imu['gyro_bias_norm']['last']:.4f} deg/s (change over the run "
              f"{imu['gyro_bias_norm']['change']:+.4f}), accelerometer bias {imu['accel_bias_norm']['last']:.4f} "
              f"m/s^2 ({imu['accel_bias_norm']['change']:+.4f}); time offset {imu['time_offset_ms']['last']:.3f} ms"
              + (f"; extrinsics corrected by {np.linalg.norm(c['extrinsic_rotation_deg']):.4f} deg, "
                 f"{np.linalg.norm(c['extrinsic_translation_cm']):.4f} cm"
                 if "extrinsic_rotation_deg" in c and "extrinsic_translation_cm" in c else ""))

    # --- evaluation -----------------------------------------------------------------
    info["result"] = evaluate_run(args, rig, gt_path, out_dir, num_frames, dataset)
    save_info()
    print(f"results written to {out_dir.resolve()}")
    return est["returncode"] == 0


def main() -> None:
    args = parse_args()
    failed = []
    for tag in args.tags:
        print(f"\n=== {args.dataset} {tag} OpenVINS {VARIANTS[args.frontend]}")
        try:
            if not run_sequence(copy.copy(args), tag):
                failed.append(tag)
        except Exception:
            if len(args.tags) <= 1:
                raise
            traceback.print_exc()
            failed.append(tag)
    if failed:
        raise SystemExit(f"FAILED: {' '.join(failed)}")


if __name__ == "__main__":
    main()
