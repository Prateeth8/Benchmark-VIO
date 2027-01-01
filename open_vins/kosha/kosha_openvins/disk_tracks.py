"""DISK + LightGlue tracks for OpenVINS (--frontend disk), and Efficient LoFTR tracks (--frontend eloftr:
eloftr_hf.py, frontend_loftr.py; for its per-frame numbers "detected" is the number of matches of the image pair
and "matched" the tracks with matches around them).

The front end of Basalt-VIO-Kosha (frontend.py: DISK keypoints and LightGlue
matching from kornia, new tracks on a grid, unmatched tracks followed by KLT
optical flow; its MAGSAC++ outlier rejection is off unless --magsac) takes the place of OpenVINS's KLT
tracker; everything after the tracker is OpenVINS, unchanged.

The cameras are used as the KLT tracker uses them in the same configuration:
  * `use_stereo: false` (LaMAria): every camera is tracked on its own, one
    front end per camera with separate track ids;
  * `use_stereo: true` (EuRoC, TUM-VI): the tracks of cam0 are matched into cam1 with
    LightGlue and checked against the epipolar geometry of the calibrated
    rig; a matched track is observed in both cameras under one id.
The images are
preprocessed as in Basalt-VIO-Kosha (CLAHE, bilateral filter, unsharp mask).

run_frontend writes tracks/<image name>.bin for every image (tracks_io.py:
track id, camera, x, y), which kosha_serial_msckf reads in place of running
KLT, and frame_stats.csv and tracks.json.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ID_STRIDE = 1 << 28  # ids of camera c are c * ID_STRIDE + the id its front end gave


def _to_gray_tensor(img, device):
    """uint8 / uint16 / float image (H,W) or (H,W,3) -> (1,1,H,W) in [0,1]
    (from Basalt-VIO-Kosha, kosha_vio/pipeline.py)."""
    import cv2
    import torch

    a = np.asarray(img)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[:, :, 0]
    elif a.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if a.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        a = cv2.cvtColor(a, code)
    if a.dtype == np.uint16:
        scale = 65535.0
    elif np.issubdtype(a.dtype, np.integer):
        scale = 255.0
    else:
        scale = 1.0
    t = torch.from_numpy(a.astype(np.float32) / scale).to(device)
    return t[None, None]


def _single_camera(rig, cam: int):
    """The rig with camera `cam` only (the front end then tracks that camera alone)."""
    if hasattr(rig, "cameras"):  # cameras.CameraRig
        return type(rig)(rig.cameras[cam:cam + 1], rig.T_imu_cam[cam:cam + 1], rig.source)
    return type(rig)(rig.K[cam:cam + 1], rig.size[cam:cam + 1], rig.T_imu_cam[cam:cam + 1],
                     dict(rig.imu_noise), rig.source)


def run_frontend(args, dataset, rig, cameras: int, num_frames: int, out_dir: Path, cpu_count,
                 stereo: bool = False, tracks_dir: Path = None) -> dict:
    """DISK + LightGlue over the first `num_frames` frames of `cameras` cameras. Returns the summary
    (also written to tracks.json). stereo: cam0 tracks matched into cam1 (else every camera on its own)."""
    import cv2
    import torch

    from .frontend import FrontendConfig, LearnedFrontend
    from .preprocess import ImagePreprocessor, PreprocessConfig
    from .reports import ResourceMonitor
    from .stereo import StereoConfig
    from .tracks_io import write_tracks

    torch.manual_seed(0)
    if cpu_count:
        torch.set_num_threads(int(cpu_count))
        cv2.setNumThreads(int(cpu_count))

    torch.backends.cudnn.benchmark = True  # the images of a run have one size
    cfg = FrontendConfig(max_detections=args.max_detections, grid_size=args.grid_size, magsac=args.magsac,
                         outlier_method="ransac" if getattr(args, "ransac", False) else "magsac",
                         lg_mixed_precision=not args.fp32_matcher)
    pre_cfg = PreprocessConfig(enable=not args.no_preprocess)
    stereo = stereo and cameras == 2
    eloftr = getattr(args, "frontend", "disk") == "eloftr"
    name = "Efficient LoFTR" if eloftr else "DISK + LightGlue"
    if eloftr:
        # Efficient LoFTR (Hugging Face transformers, zju-community/efficientloftr), detector-free: the matches of
        # the previous and the current image carry the tracks, optical flow refines them (frontend_loftr.py)
        from .eloftr_hf import SemiDenseMatcher
        from .frontend_loftr import SemiDenseConfig, SemiDenseFrontend

        cfg = SemiDenseConfig(grid_size=args.grid_size, verifier="none")
        matcher = SemiDenseMatcher(args.device, amp=cfg.amp, positions=cfg.positions, border=4)  # one model
        if stereo:
            frontends = [SemiDenseFrontend(rig, cfg, args.device, StereoConfig(mode="sgbm"), matcher=matcher)]
        else:
            frontends = [SemiDenseFrontend(_single_camera(rig, cam), cfg, args.device, matcher=matcher)
                         for cam in range(cameras)]
    elif stereo:
        frontends = [LearnedFrontend(rig, cfg, args.device, StereoConfig(mode="lightglue"))]
    else:
        frontends = [LearnedFrontend(_single_camera(rig, cam), cfg, args.device) for cam in range(cameras)]
    preprocessor = ImagePreprocessor(pre_cfg)
    device = frontends[0].device
    if eloftr:
        description = ("Efficient LoFTR (Hugging Face): matches of consecutive images carry the tracks, optical flow "
                       "refines them, new tracks on corners of empty grid cells, no outlier rejection"
                       + ("; cam0 tracked, cam1 positions from dense stereo (SGBM)" if stereo
                          else f"; {cameras} camera(s), each tracked on its own"))
    else:
        description = ("DISK + LightGlue"
                       + ((" + RANSAC" if cfg.outlier_method == "ransac" else " + MAGSAC++") if cfg.magsac
                          else " (no outlier rejection)")
                       + (f", unmatched tracks followed by optical flow for up to {cfg.klt_max_age} frames"
                          if cfg.klt_fallback else "")
                       + ("; cam0 tracked, its tracks matched into cam1 (LightGlue, epipolar check)" if stereo
                          else f"; {cameras} camera(s), each tracked on its own"))
    print(f"front end: {description}")
    print(f"device: {device}, frames: {num_frames}, preprocessing: "
          + ("CLAHE -> bilateral -> unsharp mask" if pre_cfg.enable else "off"))
    if device.type != "cuda":
        print("WARNING: the front end runs on the CPU; this is slow")

    # one small file per image: on the pod's local disk (tracks_dir), not on the network volume of the results,
    # where creating a file takes longer than the front end needs for the image and gets slower as the folder fills
    tracks_dir = Path(tracks_dir) if tracks_dir is not None else out_dir / "tracks"
    print(f"track files: {tracks_dir}")
    if tracks_dir.exists():
        shutil.rmtree(tracks_dir)
    tracks_dir.mkdir(parents=True)

    def timings():
        total = {}
        for fe in frontends:
            for key, value in fe.timings.items():
                total[key] = total.get(key, 0.0) + value
        return total

    imu_t = dataset.imu_t_ns
    totals = {"image_load": 0.0, "preprocess": 0.0, "write": 0.0}
    sums = np.zeros(6)  # detected, matched, tracked, optical flow, new, tracks  (all cameras)
    num_stereo = 0
    ages, records, num_sudden, prev_t = [], 0, 0, None
    started = last_print = time.perf_counter()
    loader = dataset.iter_images(range(num_frames), workers=args.io_workers)
    monitor = ResourceMonitor()
    with monitor, open(out_dir / "frame_stats.csv", "w") as stats:
        stats.write("frame,t_ns," + ",".join(f"cam{c}_{k}" for c in range(len(frontends))
                                             for k in ("detected", "tracked", "matched", "klt", "new", "tracks"))
                    + ",track_age,sudden_motion,total_ms\n")
        for i in range(num_frames):
            t_ns = int(dataset.image_t_ns[i])
            t_frame = time.perf_counter()
            _, images = next(loader)  # read ahead by background threads
            totals["image_load"] += time.perf_counter() - t_frame

            gyro = None  # gyroscope samples since the previous frame (sudden-motion flag)
            if prev_t is not None:
                lo, hi = np.searchsorted(imu_t, [prev_t, t_ns], side="right")
                gyro = dataset.gyro[lo:hi]
            prev_t = t_ns

            t0 = time.perf_counter()
            pre = preprocessor([_to_gray_tensor(img, device) for img in images[:cameras]], gyro)
            totals["preprocess"] += time.perf_counter() - t0

            ids, points, cells, frame_ages = [], [], [], []
            for cam, fe in enumerate(frontends):
                if stereo:
                    obs = fe.process(pre.images, sudden_motion=pre.sudden_motion)
                    ids = [np.asarray(v, dtype=np.int64) for v in obs.ids]  # cam1: the ids of its cam0 tracks
                    points = list(obs.points)
                    num_stereo += len(ids[1]) if len(ids) > 1 else 0
                else:
                    obs = fe.process([pre.images[cam]], sudden_motion=pre.sudden_motion)
                    ids.append(np.asarray(obs.ids[0], dtype=np.int64) + cam * ID_STRIDE)
                    points.append(obs.points[0])
                sums += [obs.num_detected, obs.num_matched, obs.num_tracked, obs.num_klt, obs.num_new, len(obs.ids[0])]
                cells += [obs.num_detected, obs.num_tracked, obs.num_matched, obs.num_klt, obs.num_new, len(obs.ids[0])]
                if np.isfinite(obs.track_age):
                    frame_ages.append(obs.track_age)
            t0 = time.perf_counter()
            records += write_tracks(tracks_dir, Path(dataset._paths[i][0]).stem, ids, points)
            totals["write"] += time.perf_counter() - t0
            num_sudden += int(pre.sudden_motion)
            age = float(np.mean(frame_ages)) if frame_ages else float("nan")
            if frame_ages:
                ages.append(age)
            stats.write(f"{i},{t_ns}," + ",".join(str(int(v)) for v in cells)
                        + f",{age:.1f},{int(pre.sudden_motion)},{1000.0 * (time.perf_counter() - t_frame):.1f}\n")
            now = time.perf_counter()
            if now - last_print > 10.0 or i + 1 == num_frames:
                last_print = now
                stage = {**totals, **timings()}
                stage["other"] = max((now - started) - sum(stage.values()), 0.0)  # bookkeeping between the stages
                print(f"front end: frame {i + 1} / {num_frames}, {(i + 1) / (now - started):.1f} frames/s, "
                      f"{sum(len(v) for v in ids)} tracks (ms per frame: "
                      + ", ".join(f"{k} {1000.0 * v / (i + 1):.0f}" for k, v in stage.items() if v > 0) + ")",
                      flush=True)
    loader.close()
    elapsed = time.perf_counter() - started

    n = max(num_frames, 1)
    summary = {
        "frontend": name,
        "description": description,
        "utilization": monitor.summary(),
        "frames": num_frames,
        "cameras": cameras,
        "stereo": (("dense stereo (SGBM) for the cam0 tracks" if eloftr else "LightGlue matches of the cam0 tracks in cam1")
                   if stereo else "off (every camera on its own)"),
        "stereo_per_frame": num_stereo / n if stereo else None,
        "records": records,
        "device": str(device),
        "config": asdict(cfg),
        "preprocess": asdict(pre_cfg),
        "versions": {"torch": torch.__version__, "opencv": cv2.__version__, "numpy": np.__version__},
        "mean_per_frame": {"detected": sums[0] / n, "matched": sums[1] / n, "tracked": sums[2] / n,
                           "optical_flow": sums[3] / n, "new": sums[4] / n, "tracks": sums[5] / n},
        "median_track_age_frames": float(np.median(ages)) if ages else None,
        "sudden_motion_frames": num_sudden,
        "wall_s": elapsed,
        "frames_per_s": num_frames / max(elapsed, 1e-9),
        "mean_stage_ms": {k: 1000.0 * v / n for k, v in {**totals, **timings()}.items()},
    }
    with open(out_dir / "tracks.json", "w") as f:
        json.dump(summary, f, indent=2)

    m, u = summary["mean_per_frame"], summary["utilization"]
    print(f"front end: {num_frames} frames in {elapsed:.1f}s ({summary['frames_per_s']:.1f} fps)")
    print("time per frame [ms]: " + ", ".join(f"{k} {v:.1f}" for k, v in summary["mean_stage_ms"].items()))
    print(f"tracks per frame (all cameras): {m['tracks']:.1f} ({m['tracked']:.1f} continued, of them "
          f"{m['optical_flow']:.1f} by plain optical flow; {m['new']:.1f} new); "
          f"median track age {summary['median_track_age_frames']} frames")
    if stereo:
        print(f"stereo: {num_stereo / n:.1f} of the cam0 tracks per frame also observed in cam1")
    if u.get("samples"):
        print(f"utilization: {u['cpu_cores_mean']:.1f} CPU cores (max {u['cpu_cores_max']:.1f})"
              + (f", GPU {u['gpu_util_mean']:.0f} % (max {u['gpu_util_max']:.0f} %), "
                 f"{u['gpu_mem_max_mb']:.0f} MB" if u.get("gpu_util_mean") is not None else ""))
    sys.stdout.flush()

    # give the GPU memory back before the estimator runs
    del frontends, preprocessor
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary
