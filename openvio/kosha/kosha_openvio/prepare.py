"""Sequences straight from their sources: a TUM-VI ROS bag, an EuRoC zip
archive, an Ego4D video. run_openvio.py calls `ensure` for the sequence it is
about to run, so there is no separate preparation step.

`vio` (C++) reads PNG files, so the images have to exist as files. They are
written once per sequence into a cache on the pod's local disk
($DATA_CACHE, default /root/openvio/data), which is much faster than the
network volume, and only as many frames as the run needs (--max-frames).
A cached sequence is reused when it holds enough frames.

  TUM-VI  dataset-<seq>_512_16.bag is read with the `rosbags` package (no ROS):
          /cam0/image_raw, /cam1/image_raw -> cam0, cam1 (16-bit images are
          written as 8-bit PNG, the high byte, which is also what OpenVIO
          reads of a 16-bit PNG), /imu0 -> imu0/data.csv,
          /vrpn_client/raw_transform -> gt/pose_gt.txt. Topics are found by
          message type. PNG files are written by a pool of threads.
  EuRoC   machine_hall.zip / calibration_datasets.zip hold one zip per
          sequence; only its cam0, cam1, imu0 and ground-truth files are
          unpacked.
  Ego4D   frames of the video and the IMU csv (prepare_data.py ego4d ...).
"""

from __future__ import annotations

import os
import shutil
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional

import numpy as np

from . import datasets

MARKER = "prepared.txt"
PNG_FAST = None  # [cv2.IMWRITE_PNG_COMPRESSION, 1], set on first use


def _png_params():
    global PNG_FAST
    if PNG_FAST is None:
        import cv2

        PNG_FAST = [cv2.IMWRITE_PNG_COMPRESSION, 1]  # fast to write; the files are a cache
    return PNG_FAST


def cached_frames(folder: Path) -> Optional[int]:
    """Frames a cached sequence holds: 0 = the whole sequence, None = not there."""
    marker = folder / MARKER
    if not marker.is_file():
        return None
    for line in marker.read_text().splitlines():
        if line.startswith("frames_limit:"):
            try:
                return int(line.split(":", 1)[1])
            except ValueError:
                return None
    return 0  # written by an earlier version: complete


def is_enough(folder: Path, max_frames: int) -> bool:
    have = cached_frames(folder)
    return have is not None and (have == 0 or (max_frames > 0 and have >= max_frames))


# ------------------------------------------------------------------ TUM-VI ---


def _stamp_ns(stamp) -> int:
    sec = int(getattr(stamp, "sec", getattr(stamp, "secs", 0)))
    nsec = int(getattr(stamp, "nanosec", getattr(stamp, "nsec", getattr(stamp, "nsecs", 0))))
    return sec * 1_000_000_000 + nsec


def _image_u8(msg) -> np.ndarray:
    """sensor_msgs/Image (mono8, mono16 or 8-bit color) -> (H,W) uint8."""
    h, w = int(msg.height), int(msg.width)
    data = np.asarray(msg.data, dtype=np.uint8)
    encoding = str(msg.encoding).lower()
    if encoding in ("mono16", "16uc1"):
        order = ">u2" if int(getattr(msg, "is_bigendian", 0)) else "<u2"
        return (data.view(order).reshape(h, w) >> 8).astype(np.uint8)
    if encoding in ("mono8", "8uc1"):
        return data.reshape(h, int(msg.step))[:, :w].copy()
    if encoding in ("bgr8", "rgb8"):
        import cv2

        color = data.reshape(h, int(msg.step))[:, : 3 * w].reshape(h, w, 3)
        return cv2.cvtColor(color, cv2.COLOR_BGR2GRAY if encoding == "bgr8" else cv2.COLOR_RGB2GRAY)
    raise ValueError(f"image encoding {msg.encoding!r} is not supported")


def _write_png(path: str, image: np.ndarray) -> None:
    import cv2

    if not cv2.imwrite(path, image, _png_params()):
        raise OSError(f"could not write {path}")


def extract_tumvi(sequence: str, out: Path, max_frames: int = 0, workers: int = 8) -> None:
    from rosbags.highlevel import AnyReader

    bag = datasets.tumvi_bag(sequence)
    if not bag.is_file():
        raise FileNotFoundError(f"{bag} not found (TUMVI_BAGS)")
    if out.exists():
        shutil.rmtree(out)
    mav = out / "mav0"
    started = time.perf_counter()
    print(f"tumvi {sequence}: reading {bag}" + (f" (first {max_frames} frames)" if max_frames > 0 else "")
          + f" -> {out}", flush=True)

    with AnyReader([bag]) as reader, ThreadPoolExecutor(max_workers=workers) as pool:
        by_type = {}
        for c in reader.connections:
            by_type.setdefault(c.msgtype.split("/")[-1], set()).add(c.topic)
        image_topics = sorted(by_type.get("Image", ()))
        imu_topics = sorted(by_type.get("Imu", ()))
        pose_topics = sorted(by_type.get("TransformStamped", ())) or sorted(by_type.get("PoseStamped", ()))
        if len(image_topics) < 1 or len(imu_topics) < 1:
            raise ValueError(f"{bag}: expected image and IMU topics, found {by_type}")
        cams = {topic: f"cam{i}" for i, topic in enumerate(image_topics[:2])}
        for name in cams.values():
            (mav / name / "data").mkdir(parents=True)
        (mav / "imu0").mkdir(parents=True)
        (out / "gt").mkdir(parents=True)
        stamps = {name: [] for name in cams.values()}
        imu_rows, gt_rows, pending = [], [], []
        stop_after = None  # time [ns] of the last wanted image
        wanted = set(cams) | {imu_topics[0]} | set(pose_topics[:1])
        connections = [c for c in reader.connections if c.topic in wanted]
        for connection, bag_time, raw in reader.messages(connections=connections):
            # the bag is in time order: a second after the last wanted image nothing more is needed
            if stop_after is not None and bag_time > stop_after + 1_000_000_000:
                break
            msg = reader.deserialize(raw, connection.msgtype)
            t = _stamp_ns(msg.header.stamp)
            if connection.topic in cams:
                name = cams[connection.topic]
                if max_frames > 0 and len(stamps[name]) >= max_frames:
                    if stop_after is None and all(len(v) >= max_frames for v in stamps.values()):
                        stop_after = bag_time
                    continue
                pending.append(pool.submit(_write_png, str(mav / name / "data" / f"{t}.png"), _image_u8(msg)))
                stamps[name].append(t)
                if len(pending) >= 256:  # bounds the images held in memory
                    for job in pending:
                        job.result()
                    pending = []
            elif connection.topic == imu_topics[0]:
                w, a = msg.angular_velocity, msg.linear_acceleration
                imu_rows.append((t, w.x, w.y, w.z, a.x, a.y, a.z))
            else:
                if hasattr(msg, "transform"):
                    p, q = msg.transform.translation, msg.transform.rotation
                else:
                    p, q = msg.pose.position, msg.pose.orientation
                gt_rows.append((t, p.x, p.y, p.z, q.x, q.y, q.z, q.w))
        for job in pending:
            job.result()

    for name, ts in stamps.items():
        ts = sorted(set(ts))
        with open(mav / name / "data.csv", "w") as f:
            f.write("#timestamp [ns],filename\n")
            f.writelines(f"{t},{t}.png\n" for t in ts)
    imu_rows.sort()
    with open(mav / "imu0" / "data.csv", "w") as f:
        f.write("#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
                "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n")
        f.writelines(f"{r[0]}," + ",".join(repr(float(v)) for v in r[1:]) + "\n" for r in imu_rows)
    gt_rows.sort()
    note = ""
    if gt_rows:
        # The calibrated TUM-VI bags have the motion capture on the IMU clock. In the raw bags it is on its own clock
        # (the web page lists an offset per sequence, e.g. corridor1: -2649339151542 ns) and in the marker frame.
        offset = int(os.environ.get("TUMVI_MOCAP_OFFSET_NS", "0"))
        if offset:
            gt_rows = [(r[0] + offset, *r[1:]) for r in gt_rows]
        images = sorted(stamps["cam0"])
        if images and (gt_rows[-1][0] < images[0] or gt_rows[0][0] > images[-1]):
            note = ("WARNING: the motion-capture times do not overlap the image times, so this is a raw bag: no "
                    "error metrics. Use the calibrated bags (https://vision.in.tum.de/tumvi/calibrated/512_16/), "
                    "or set TUMVI_MOCAP_OFFSET_NS=<offset of the sequence from the TUM-VI page> and run with "
                    "--refresh-data.\n")
            print(f"tumvi {sequence}: {note}", file=sys.stderr)
        with open(out / "gt" / "pose_gt.txt", "w") as f:
            f.write("# timestamp[ns] tx ty tz qx qy qz qw (motion capture topic of the bag)\n")
            f.writelines(f"{r[0]} " + " ".join(repr(float(v)) for v in r[1:]) + "\n" for r in gt_rows)
    (out / MARKER).write_text(
        f"source: {bag}\nframes_limit: {max_frames}\nimages: "
        + ", ".join(f"{n} {len(set(t))}" for n, t in stamps.items())
        + f"\nimu samples: {len(imu_rows)}\nground-truth poses: {len(gt_rows)}\n"
        + f"image topics: {image_topics}\nimu topic: {imu_topics[0]}\npose topic: {pose_topics[:1]}\n" + note)
    print(f"tumvi {sequence}: {len(stamps['cam0'])} frames, {len(imu_rows)} IMU samples, {len(gt_rows)} "
          f"ground-truth poses in {time.perf_counter() - started:.0f} s", flush=True)


# ------------------------------------------------------------------- EuRoC ---

EUROC_PARTS = ("cam0", "cam1", "imu0", "state_groundtruth_estimate0")


def euroc_archive(dataset: str) -> Path:
    return datasets.root("EUROC_ZIPS") / ("machine_hall.zip" if dataset == "euroc" else "calibration_datasets.zip")


def euroc_members(dataset: str) -> List[str]:
    """Names of the sequences in an EuRoC archive: its inner <name>.zip
    members (reads the archive's directory only)."""
    archive = euroc_archive(dataset)
    if not archive.is_file():
        return []
    with zipfile.ZipFile(archive) as outer:
        return sorted(Path(n).stem for n in outer.namelist() if n.lower().endswith(".zip"))


def extract_euroc(dataset: str, sequence: str, out: Path, max_frames: int = 0) -> None:
    """Unpack cam0, cam1, imu0 and the ground truth of one sequence (the
    first `max_frames` images of each camera when given)."""
    archive = euroc_archive(dataset)
    if not archive.is_file():
        raise FileNotFoundError(f"{archive} not found (EUROC_ZIPS)")
    started = time.perf_counter()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    print(f"{dataset} {sequence}: unpacking from {archive}"
          + (f" (first {max_frames} frames)" if max_frames > 0 else "") + f" -> {out}", flush=True)
    with zipfile.ZipFile(archive) as outer:
        member = next((n for n in outer.namelist()
                       if n.lower().endswith(".zip") and Path(n).stem == sequence), None)
        if member is None:
            raise FileNotFoundError(f"{archive} has no {sequence}.zip (it has: {euroc_members(dataset)})")
        # the inner zip is copied to the local disk first: zipfile needs to seek in it
        tmp = out.parent / f".{sequence}.zip"
        with outer.open(member) as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst, length=64 * 1024 * 1024)
    try:
        with zipfile.ZipFile(tmp) as z:
            names = [n for n in z.namelist() if not n.endswith("/") and "mav0/" in n]
            wanted, images = [], {}
            for n in names:
                rel = n[n.index("mav0/") + 5:]
                part = rel.split("/", 1)[0]
                if part not in EUROC_PARTS:
                    continue  # leica0, pointcloud0, ...
                if part in ("cam0", "cam1") and "/data/" in rel:
                    images.setdefault(part, []).append(n)
                else:
                    wanted.append(n)
            for part, files in images.items():
                files.sort()
                wanted += files[:max_frames] if max_frames > 0 else files
            for n in wanted:
                target = out / n[n.index("mav0/"):]
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(n) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
    finally:
        tmp.unlink(missing_ok=True)
    counts = {p: len(v[:max_frames] if max_frames > 0 else v) for p, v in images.items()}
    has_imu = (out / "mav0" / "imu0" / "data.csv").is_file()
    (out / MARKER).write_text(f"source: {archive}:{member}\nframes_limit: {max_frames}\nimages: {counts}\n"
                              f"imu: {has_imu}\n")
    print(f"{dataset} {sequence}: {counts} images, IMU {'yes' if has_imu else 'NO'} in "
          f"{time.perf_counter() - started:.0f} s", flush=True)


# ------------------------------------------------------------------- Ego4D ---


def extract_ego4d(video: Path, imu: Path, out: Path, max_seconds: float = 0.0, scale: float = 1.0) -> None:
    import csv

    import cv2

    keep = out / "openvio.yaml"
    saved = keep.read_text() if keep.is_file() else None
    if out.exists():
        shutil.rmtree(out)
    (out / "cam0" / "data").mkdir(parents=True)
    (out / "imu0").mkdir(parents=True)
    if saved is not None:
        keep.write_text(saved)

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise FileNotFoundError(f"could not open the video {video}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    stamps, index = [], 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        t_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
        if not t_ms > 0.0 and index > 0:
            t_ms = 1000.0 * index / fps  # containers without frame times
        index += 1
        if max_seconds > 0 and t_ms > 1000.0 * max_seconds:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if scale != 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        t = int(round(t_ms * 1e6))
        if stamps and t <= stamps[-1]:
            continue
        _write_png(str(out / "cam0" / "data" / f"{t:015d}.png"), gray)
        stamps.append(t)
    capture.release()
    with open(out / "cam0" / "data.csv", "w") as f:
        f.write("#timestamp [ns],filename\n")
        f.writelines(f"{t},{t:015d}.png\n" for t in stamps)

    # Ego4D IMU csv: component_idx, component_timestamp_ms, canonical_timestamp_ms, gyro_x..z, accl_x..z.
    # canonical_timestamp_ms is the time in the canonical video (it may be empty in some rows).
    rows = []
    with open(imu, newline="") as f:
        for r in csv.DictReader(f):
            try:
                t = float(r["canonical_timestamp_ms"])
                values = [float(r[k]) for k in ("gyro_x", "gyro_y", "gyro_z", "accl_x", "accl_y", "accl_z")]
            except (KeyError, TypeError, ValueError):
                continue
            if np.isfinite(t) and np.isfinite(values).all():
                rows.append((int(round(t * 1e6)), *values))
    rows.sort()
    rows = [r for i, r in enumerate(rows) if i == 0 or r[0] > rows[i - 1][0]]
    if max_seconds > 0:
        rows = [r for r in rows if r[0] <= (max_seconds + 1.0) * 1e9]
    with open(out / "imu0" / "data.csv", "w") as f:
        f.write("#timestamp [ns],w_x [rad s^-1],w_y,w_z,a_x [m s^-2],a_y,a_z\n")
        f.writelines(f"{r[0]}," + ",".join(repr(v) for v in r[1:]) + "\n" for r in rows)
    rate = (len(rows) - 1) / max((rows[-1][0] - rows[0][0]) / 1e9, 1e-9) if len(rows) > 1 else 0.0
    accel = float(np.median([np.linalg.norm(r[4:7]) for r in rows])) if rows else float("nan")
    (out / MARKER).write_text(
        f"source: {video}, {imu}\nframes_limit: 0\nframes: {len(stamps)} ({fps:.2f} fps, scale {scale})\n"
        f"imu samples: {len(rows)} ({rate:.1f} Hz), median |accel| {accel:.2f}\n")
    print(f"ego4d {out.name}: " + (out / MARKER).read_text().replace("\n", "; "))
    if rows and not 8.0 < accel < 12.0:
        print(f"WARNING: the median accelerometer norm is {accel:.2f}; OpenVIO expects m/s^2 (about 9.8 at rest). "
              "Check the units of this IMU file.")
    if not keep.is_file():
        print(f"next: write {keep} from {datasets.KOSHA / 'configs' / 'ego4d_template.yaml'} "
              "(camera intrinsics for this image size, rig.imu_from_camera)")


# ------------------------------------------------------------------ ensure ---


def ensure(dataset: str, sequence: str, max_frames: int = 0, refresh: bool = False) -> Path:
    """The folder of a sequence, extracted from its source when it is not in
    the cache with enough frames. An earlier conversion under $PREPARED_ROOT
    is used when it is complete."""
    old = datasets.prepared(dataset, sequence)
    if not refresh and is_enough(old, max_frames):
        return old
    out = datasets.cache(dataset, sequence)
    if not refresh and is_enough(out, max_frames):
        return out
    if dataset == "tumvi":
        extract_tumvi(sequence, out, max_frames)
    elif dataset in ("euroc", "euroc_calib"):
        extract_euroc(dataset, sequence, out, max_frames)
    else:
        raise FileNotFoundError(
            f"{dataset} sequence {sequence} is not there ({old}, {out}). Run:\n"
            f"  python {datasets.KOSHA / 'prepare_data.py'} ego4d --video ... --imu ... --name {sequence}")
    return out
