"""Monado SLAM datasets (Valve Index: fisheye stereo 960 x 960 at 54 Hz, IMU at 1000 Hz, ground truth from the
lighthouse tracking) as sequences for run_openvins.py.

$MONADO_ROOT (default /workspace/prateeth/monado-slam-datasets, the Hugging Face repository
collabora/monado-slam-datasets) holds

    M_monado_datasets/MI_valve_index/<group>/<sequence>.zip     <sequence>/mav0/{cam0,cam1,imu0,gt}  (EuRoC layout)
    M_monado_datasets/MI_valve_index/extras/calibration.json    Basalt calibration: two kb4 cameras, T_imu_cam

The sequences are post-processed by their authors (README of the dataset): camera and ground-truth timestamps are
on the IMU clock, imu0/data.csv has the scale / misalignment / bias corrections applied, gt/data.csv is the pose of
the IMU. So the IMU needs no model and the camera-IMU time offset starts at 0.

A sequence is named by the stem of its zip or the code in front of it ("MIO09_short_1_updown" or "MIO09").
`ensure` unpacks it once to $DATA_CACHE/monado/<sequence>/mav0 (default /root/openvins/data: the local disk).

Environment: MONADO_ROOT, MONADO_CALIBRATION (another calibration file), DATA_CACHE.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

MARKER = "prepared.txt"
# run when no sequence is named: 28 s, 76 s and 87 s (MIO09 ... MIO11, "short", are 3 to 11 s: too short to evaluate)
DEFAULT = ["MIO08_mapping_hard", "MIO07_mapping_easy", "MIO02_hand_puncher_2"]

# key -> (value, reason), on top of config/tum_vi/estimator_config.yaml (config.write_openvins_config)
SETTINGS = {
    "use_stereo": ("true", "the two cameras of the headset overlap: stereo tracks, as the template"),
    "use_mask": ("false", "the masks of the TUM-VI fisheye images do not apply"),
    "gravity_mag": ("9.81", "the template has the value of the TUM-VI site"),
    "track_frequency": ("55.0", "every image of the 54 Hz cameras is used (the template has 21 for 20 Hz images)"),
    # The headset moves from the first image on, so OpenVINS starts with its dynamic initializer. With the template's
    # limits (0.05 s, 50 iterations) its optimization stops before it converges ("opt failed: Maximum solver time
    # reached" on every attempt: about 500 features in the window), and a stop at a limit counts as a failure.
    "init_dyn_mle_max_time": ("1.0", "the dynamic initializer needs more than the template's 0.05 s here"),
    "init_dyn_mle_max_iter": ("200", "and more than the template's 50 iterations"),
}


def root() -> Path:
    return Path(os.environ.get("MONADO_ROOT", "/workspace/prateeth/monado-slam-datasets"))


def _zips() -> dict:
    """stem -> zip of every sequence (not the calibration recordings, not an archive split into .z01, .z02, ...)."""
    out = {}
    for path in sorted(root().rglob("*.zip")):
        if ".cache" in path.parts or "MIC_calibration" in path.parts:
            continue
        if path.with_suffix(".z01").exists():
            continue  # a split archive: join it first (zip -s 0 <name>.zip --out joined.zip)
        out[path.stem] = path
    return out


def available() -> list:
    return list(_zips())


def default_tags() -> list:
    have = _zips()
    return [t for t in DEFAULT if t in have] or list(have)[:3]


def resolve(tag: str) -> Path:
    """The zip of "MIO09_short_1_updown" or of "MIO09"."""
    zips = _zips()
    if tag in zips:
        return zips[tag]
    hits = [p for stem, p in zips.items() if stem.split("_", 1)[0] == tag]
    if len(hits) == 1:
        return hits[0]
    raise FileNotFoundError(f"no Monado sequence {tag!r} in {root()} ({len(zips)} sequences: "
                            + " ".join(list(zips)[:8]) + (" ..." if len(zips) > 8 else "") + ")")


def calibration_path() -> Path:
    path = os.environ.get("MONADO_CALIBRATION")
    if path:
        return Path(path)
    hits = sorted(p for p in root().rglob("extras/calibration.json") if ".cache" not in p.parts)
    if not hits:
        raise FileNotFoundError(f"no extras/calibration.json under {root()}")
    return hits[0]


def load_calibration():
    """(cameras.CameraRig with the two kb4 cameras, IMU noise of the file, path)."""
    from .calibration import _pose
    from .cameras import Camera, CameraRig

    path = calibration_path()
    v = json.loads(path.read_text())["value0"]
    cams, poses = [], []
    for pose, intr, res in zip(v["T_imu_cam"], v["intrinsics"], v["resolution"]):
        if intr["camera_type"] != "kb4":
            raise ValueError(f"{path}: camera type {intr['camera_type']} (expected kb4; OpenVINS has no 8-parameter "
                             "radial-tangential model)")
        k = intr["intrinsics"]
        # kb4 of Basalt = Kalibr's pinhole + equidistant = OpenVINS's fisheye model, the same four coefficients
        cams.append(Camera("FISHEYE_EQUIDISTANT", int(res[0]), int(res[1]),
                           tuple(float(k[n]) for n in ("fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4"))))
        poses.append(_pose([pose["qx"], pose["qy"], pose["qz"], pose["qw"]], [pose["px"], pose["py"], pose["pz"]]))
    if abs(float(v.get("cam_time_offset_ns", 0))) > 0:
        print(f"monado: NOTE {path} has cam_time_offset_ns {v['cam_time_offset_ns']}: not applied "
              "(OpenVINS estimates the offset online, from 0)")
    for name in ("calib_accel_bias", "calib_gyro_bias"):
        if any(abs(float(x)) > 0 for x in v.get(name, [])):
            print(f"monado: NOTE {path} has a non-zero {name}: not applied (imu0/data.csv is used as it is)")
    noise = {"gyro_noise": float(v["gyro_noise_std"][0]), "gyro_walk": float(v["gyro_bias_std"][0]),
             "accel_noise": float(v["accel_noise_std"][0]), "accel_walk": float(v["accel_bias_std"][0])}
    return CameraRig(cams, poses, str(path)), noise, path


def noise_source(noise: dict, path) -> SimpleNamespace:
    """What calibration.imu_noise reads of a rig (for --imu-noise datasheet)."""
    return SimpleNamespace(imu_noise=dict(noise), source=str(path))


def _is_enough(folder: Path, max_frames: int) -> bool:
    marker = folder / MARKER
    if not marker.is_file():
        return False
    have = None
    for line in marker.read_text().splitlines():
        if line.startswith("frames_limit:"):
            have = int(line.split(":", 1)[1])
    return have is not None and (have == 0 or (max_frames > 0 and have >= max_frames))


def ensure(tag: str, max_frames: int = 0) -> Path:
    """The folder of a sequence (it holds mav0/), unpacked from its zip when it is not in the cache.
    max_frames > 0: only the first max_frames images of each camera (all of the IMU and the ground truth)."""
    archive = resolve(tag)
    out = Path(os.environ.get("DATA_CACHE", "/root/openvins/data")) / "monado" / archive.stem
    if _is_enough(out, max_frames):
        return out
    started = time.perf_counter()
    with zipfile.ZipFile(archive) as z:
        members = [m for m in z.infolist() if not m.is_dir()]
        anchor = next((m.filename for m in members if m.filename.endswith("mav0/cam0/data.csv")), None)
        if anchor is None:
            raise ValueError(f"{archive}: no mav0/cam0/data.csv inside")
        prefix = anchor[: -len("cam0/data.csv")]  # "<sequence>/mav0/"
        members = [m for m in members if m.filename.startswith(prefix)]
        chosen, images = [], 0
        for cam in ("cam0", "cam1"):
            pngs = sorted((m for m in members if m.filename.startswith(prefix + cam + "/data/")),
                          key=lambda m: m.filename)
            if max_frames > 0:
                pngs = pngs[:max_frames]
            chosen += pngs
            images += len(pngs)
        chosen += [m for m in members if "/data/" not in m.filename[len(prefix):]]  # the csv files
        size = sum(m.file_size for m in chosen)
        out.parent.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(out.parent).free
        print(f"monado: unpacking {archive.name}: {images} images, {size / 1e9:.2f} GB -> {out} "
              f"({free / 1e9:.0f} GB free)", flush=True)
        if free < size + 2e9:
            raise OSError(f"not enough space in {out.parent} for {size / 1e9:.1f} GB: set DATA_CACHE to a folder "
                          "with room (e.g. DATA_CACHE=/workspace/prateeth/openvins-data)")
        if out.exists():
            shutil.rmtree(out)
        last = time.perf_counter()
        for i, m in enumerate(chosen):
            target = out / "mav0" / m.filename[len(prefix):]
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            if time.perf_counter() - last > 15:
                last = time.perf_counter()
                print(f"monado: {i + 1} / {len(chosen)} files", flush=True)
    mav = out / "mav0"
    for need in ("cam0/data.csv", "cam1/data.csv", "imu0/data.csv"):
        if not (mav / need).is_file():
            raise FileNotFoundError(f"{archive}: mav0/{need} is missing")
    gt = mav / "gt" / "data.csv"
    header = ""
    if gt.is_file():
        with open(gt) as f:
            header = f.readline().strip()
    with open(mav / "imu0" / "data.csv") as f:
        imu_header = f.readline().strip()
    (out / MARKER).write_text(f"archive: {archive}\nimages: {images}\n"
                              f"frames_limit: {max_frames if max_frames > 0 else 0}\n")
    print(f"monado: unpacked in {time.perf_counter() - started:.0f}s")
    print(f"monado: imu0/data.csv header: {imu_header[:160]}")
    print(f"monado: gt/data.csv header:   {header[:160] or '(no ground truth file)'}")
    return out


def gt_file(seq: Path) -> Path:
    """Pose of the IMU on the IMU clock (EuRoC column order when the header names q_RS_w first)."""
    return seq / "mav0" / "gt" / "data.csv"


def describe(rig) -> str:
    c0, c1 = rig.cameras[0], rig.cameras[1]
    return (f"kb4 fisheye {c0.width} x {c0.height} / {c1.width} x {c1.height}, fx {c0.params[0]:.1f} / "
            f"{c1.params[0]:.1f}, baseline {100.0 * rig.baseline():.2f} cm, optical axes "
            f"{rig.axes_angle_deg():.1f} deg apart")


def check_imu(gyro: np.ndarray, accel: np.ndarray) -> str:
    """Units of imu0/data.csv as a line for the log (rad/s and m/s^2 are expected)."""
    g = float(np.median(np.linalg.norm(accel, axis=1)))
    w = float(np.percentile(np.linalg.norm(gyro, axis=1), 99))
    note = "" if 8.0 < g < 11.5 else "  <-- NOT about 9.81: the accelerometer columns are not m/s^2 as expected"
    return f"IMU check: median |accel| {g:.2f} m/s^2, 99th percentile |gyro| {w:.2f} rad/s{note}"
