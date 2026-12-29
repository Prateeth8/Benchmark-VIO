"""LaMAria ASL sequence -> BAD SLAM dataset (ETH3D / TUM RGB-D layout), plus
the relative poses of the learned front end.

    <dataset>/
      rgb/000000.png ...       cam0 images (links to the originals)
      depth/000000.png ...     16-bit depth of cam0 from stereo, depth_scaling * meters
      associated.txt           timestamp rgb-file timestamp depth-file
      calibration.txt          fx fy cx cy of cam0
      frontend_poses.txt       frame status tx ty tz qx qy qz qw inliers   (previous_T_frame)
      frames.csv               per frame: timestamp, depth and front-end statistics
      prepare.json             settings and number of finished frames

The conversion is incremental: a later call with more frames and the same
settings continues where the earlier one stopped (the 1000-frame test reuses
the frames of the smoke test, the full run those of the 1000-frame test).
"""

from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from .calibration import Rig
from .dataset import EurocDataset
from .depth import StereoDepthImage
from .stereo import StereoConfig

FRAME_COLUMNS = [
    "frame", "timestamp_ns", "depth_valid_fraction", "depth_median_m", "status",
    "detected", "matches", "inliers", "depth_points", "scale_inliers",
    "rotation_deg", "translation_m",
]


def timestamp_string(t_ns: int) -> str:
    """Seconds with nanosecond digits, exact (BAD SLAM echoes this string)."""
    return f"{t_ns // 1_000_000_000}.{t_ns % 1_000_000_000:09d}"


def to_gray_u8(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    if image.dtype == np.uint16:
        image = (image >> 8).astype(np.uint8)
    elif image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def _read_lines(path: Path) -> List[str]:
    if not path.is_file():
        return []
    with open(path) as f:
        return [ln.rstrip("\n") for ln in f if ln.strip() and not ln.startswith("#")]


def _link_or_write(src: Path, dst: Path, image: np.ndarray) -> None:
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    if src.suffix.lower() == ".png":
        os.symlink(src.resolve(), dst)
    elif not cv2.imwrite(str(dst), image):
        raise IOError(f"could not write {dst}")


def prepare_dataset(
    dataset: EurocDataset,
    rig: Rig,
    out_dir: str,
    num_frames: int,
    use_frontend: bool = True,
    frontend_cfg=None,
    stereo_cfg: Optional[StereoConfig] = None,
    max_depth_m: float = 15.0,
    depth_scaling: float = 1000.0,
    device=None,
    io_workers: int = 16,
) -> Dict:
    """Make sure `out_dir` holds the first `num_frames` frames. Returns a
    summary (also stored in prepare.json)."""
    if max_depth_m * depth_scaling >= 1 << 15:
        raise ValueError("max_depth * depth_scaling must stay below 32768 "
                         "(BAD SLAM uses the top bit of the 16-bit depth as a flag)")
    out = Path(out_dir)
    (out / "rgb").mkdir(parents=True, exist_ok=True)
    (out / "depth").mkdir(parents=True, exist_ok=True)
    num_frames = min(int(num_frames), len(dataset))

    stereo_cfg = stereo_cfg or StereoConfig(mode="sgbm")
    depth_maker = StereoDepthImage(rig, stereo_cfg, max_depth_m=max_depth_m)

    frontend = None
    if use_frontend:
        from .frontend import FrontendConfig, PoseFrontend  # needs torch + kornia

        frontend_cfg = frontend_cfg or FrontendConfig()
        frontend = PoseFrontend(rig, frontend_cfg, device=device)

    settings = {
        "source": str(dataset.root.resolve()),
        "frontend": "disk" if use_frontend else "none",
        "frontend_config": asdict(frontend_cfg) if use_frontend else None,
        "stereo_config": asdict(stereo_cfg),
        "max_depth_m": float(max_depth_m),
        "depth_scaling": float(depth_scaling),
        "cam0": [float(v) for v in rig.K[0]],
        "cam1": [float(v) for v in rig.K[1]],
        "T_cam0_cam1": np.round(rig.T_cam0_cam1, 12).tolist(),
    }

    # --- what is already there? -------------------------------------------------
    state_path = out / "prepare.json"
    done = 0
    if state_path.is_file():
        with open(state_path) as f:
            state = json.load(f)
        if state.get("settings") == settings:
            done = int(state.get("frames", 0))
        else:
            print(f"{out}: settings changed, converting again from the first frame")
    names = ("associated.txt", "frontend_poses.txt", "frames.csv")
    kept = {n: _read_lines(out / n) for n in names}
    header = ",".join(FRAME_COLUMNS)
    kept["frames.csv"] = [ln for ln in kept["frames.csv"] if ln != header]
    done = min([done] + [len(kept[n]) for n in names])
    for n in names:
        with open(out / n, "w") as f:
            if n == "frames.csv":
                f.write(header + "\n")
            elif n == "frontend_poses.txt":
                f.write("# frame status tx ty tz qx qy qz qw inliers   previous_T_frame; "
                        "status 0 none, 1 scale carried over, 2 metric\n")
            f.writelines(ln + "\n" for ln in kept[n][:done])
    with open(out / "calibration.txt", "w") as f:
        f.write(" ".join(f"{v:.10g}" for v in rig.K[0]) + "\n")

    print(f"stereo depth: {depth_maker.describe()}")
    summary = {
        "settings": settings, "frames": done, "baseline_fx": depth_maker.baseline_fx,
        "image_size": list(rig.size[0]), "dataset_dir": str(out.resolve()),
    }
    if done >= num_frames:
        print(f"{out}: {done} frames already converted, {num_frames} needed")
        return summary

    # --- convert the missing frames -----------------------------------------------
    files = {n: open(out / n, "a") for n in names}
    start = max(done - 1, 0)  # the frame before the first new one primes the front end
    t_start = time.perf_counter()
    try:
        bar = tqdm(dataset.iter_images(range(start, num_frames), workers=io_workers),
                   total=num_frames - start, desc="prepare", unit="frame")
        for i, images in bar:
            img0, img1 = to_gray_u8(images[0]), to_gray_u8(images[1])
            if i == start and (img0.shape[1], img0.shape[0]) != tuple(rig.size[0]):
                raise ValueError(
                    f"cam0 images are {img0.shape[1]}x{img0.shape[0]} but the calibration "
                    f"says {rig.size[0][0]}x{rig.size[0][1]}; wrong calibration file?")
            depth = depth_maker.compute(img0, img1)
            pose = frontend.process(img0, depth) if frontend else None
            if i < done:
                continue  # priming only

            t_ns = int(dataset.image_t_ns[i])
            name = f"{i:06d}.png"
            _link_or_write(dataset._paths[i][0], out / "rgb" / name, img0)
            raw = np.rint(depth * depth_scaling).astype(np.uint16)
            if not cv2.imwrite(str(out / "depth" / name), raw):
                raise IOError(f"could not write {out / 'depth' / name}")

            ts = timestamp_string(t_ns)
            files["associated.txt"].write(f"{ts} rgb/{name} {ts} depth/{name}\n")

            status, T, inliers = 0, np.eye(4), 0
            stats = ["", "", "", "", "", "", ""]
            if pose is not None:
                inliers = pose.num_inliers
                if pose.status > 0:
                    status, T = pose.status, pose.T_prev_cur
                stats = [pose.num_detected, pose.num_matches, pose.num_inliers, pose.num_depth,
                         pose.num_scale_inliers, f"{pose.rotation_deg:.4f}", f"{pose.translation_m:.5f}"]
            q = Rotation.from_matrix(T[:3, :3]).as_quat()  # xyzw
            files["frontend_poses.txt"].write(
                f"{i} {status} " + " ".join(f"{v:.9g}" for v in list(T[:3, 3]) + list(q))
                + f" {inliers}\n")

            valid = depth > 0
            frac = float(valid.mean())
            med = float(np.median(depth[valid])) if valid.any() else float("nan")
            files["frames.csv"].write(",".join(str(v) for v in [
                i, t_ns, f"{frac:.5f}", f"{med:.3f}", status] + stats) + "\n")

            if (i + 1) % 200 == 0:
                for f in files.values():
                    f.flush()
                summary["frames"] = i + 1
                with open(state_path, "w") as f:
                    json.dump(summary, f, indent=2)
    finally:
        for f in files.values():
            f.close()

    summary["frames"] = num_frames
    with open(state_path, "w") as f:
        json.dump(summary, f, indent=2)
    dt = time.perf_counter() - t_start
    print(f"converted frames {done}..{num_frames - 1} in {dt:.1f} s "
          f"({(num_frames - done) / max(dt, 1e-9):.1f} fps)")
    if frontend:
        n = max(num_frames - start, 1)
        print("front end time per frame [ms]: " + ", ".join(
            f"{k} {1000.0 * v / n:.1f}" for k, v in frontend.timings.items()))
    return summary


def read_frames_csv(dataset_dir: str, num_frames: Optional[int] = None) -> List[Dict[str, str]]:
    with open(Path(dataset_dir) / "frames.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return rows if num_frames is None else rows[:num_frames]


def describe_frames(rows: List[Dict[str, str]], use_frontend: bool) -> Dict[str, float]:
    """Numbers that tell whether the inputs BAD SLAM gets are usable."""
    def col(name):
        return np.array([float(r[name]) for r in rows if r[name] not in ("", "nan")])

    info = {
        "frames": len(rows),
        "depth_valid_fraction_median": float(np.median(col("depth_valid_fraction"))) if rows else float("nan"),
        "depth_median_m": float(np.median(col("depth_median_m"))) if len(col("depth_median_m")) else float("nan"),
        "frames_without_depth": int((col("depth_valid_fraction") < 0.005).sum()) if rows else 0,
    }
    if use_frontend and len(rows) > 1:
        status = np.array([int(r["status"]) for r in rows[1:]])
        info.update({
            "frontend_metric": int((status == 2).sum()),
            "frontend_scale_carried": int((status == 1).sum()),
            "frontend_none": int((status == 0).sum()),
            "matches_median": float(np.median(col("matches")[1:])),
            "inliers_median": float(np.median(col("inliers")[1:])),
            "depth_points_median": float(np.median(col("depth_points")[1:])),
        })
    return info
