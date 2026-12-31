"""TUM-VI sequences straight from their ROS bags (no ROS: the `rosbags` package).

dataset-<sequence>_512_16.bag is read once, when a run needs it, into
$DATA_CACHE/tumvi/<sequence> (default /root/openvins/data, the pod's local
disk) in the ASL layout: /cam0/image_raw, /cam1/image_raw -> mav0/cam0, cam1
(16-bit images are written as 8-bit PNG, the high byte), /imu0 ->
mav0/imu0/data.csv, the motion-capture topic -> gt/pose_gt.txt. Topics are
found by message type. Only the first --max-frames images when given; a
cached sequence is reused when it holds enough frames.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SEQUENCES = [f"corridor{i}" for i in range(1, 7)] + [f"room{i}" for i in range(1, 7)]
MARKER = "prepared.txt"


def bag_path(sequence: str) -> Path:
    return Path(os.environ.get("TUMVI_BAGS", "/workspace/prateeth/tum-vi-v1-data")) / f"dataset-{sequence}_512_16.bag"


def available() -> list:
    """The sequences of SEQUENCES whose bag is in $TUMVI_BAGS."""
    return [s for s in SEQUENCES if bag_path(s).is_file()]


def cache(sequence: str) -> Path:
    return Path(os.environ.get("DATA_CACHE", "/root/openvins/data")) / "tumvi" / sequence


def _png_params():
    import cv2

    return [cv2.IMWRITE_PNG_COMPRESSION, 1]  # fast to write; the files are a cache


def _is_enough(folder: Path, max_frames: int) -> bool:
    marker = folder / MARKER
    if not marker.is_file():
        return False
    have = None
    for line in marker.read_text().splitlines():
        if line.startswith("frames_limit:"):
            have = int(line.split(":", 1)[1])
    return have is not None and (have == 0 or (max_frames > 0 and have >= max_frames))


def ensure(sequence: str, max_frames: int = 0) -> Path:
    """The folder of a sequence (mav0/, gt/), read from the bag when it is not in the cache."""
    out = cache(sequence)
    if _is_enough(out, max_frames):
        print(f"tumvi {sequence}: using {out}")
        return out
    extract(sequence, out, max_frames)
    return out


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


def extract(sequence: str, out: Path, max_frames: int = 0, workers: int = 8) -> None:
    from rosbags.highlevel import AnyReader

    bag = bag_path(sequence)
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
                    "delete " + str(out) + ".\n")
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
