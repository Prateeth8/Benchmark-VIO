#!/usr/bin/env python3
"""Convert the benchmark datasets that are not ASL folders into ASL folders
under $PREPARED_ROOT (default /workspace/prateeth/benchmark-vio-data). Run
once; a sequence that is already there is skipped (--force converts again).

    python prepare_data.py tumvi                      the six corridor bags
    python prepare_data.py tumvi corridor1 corridor2  chosen sequences
    python prepare_data.py euroc                      machine_hall.zip        -> euroc/MH_0x_*/mav0
    python prepare_data.py euroc_calib                calibration_datasets.zip -> euroc_calib/<name>/mav0
    python prepare_data.py ego4d --video V.mp4 --imu V.csv --name CLIP [--max-seconds 120]
    python prepare_data.py all                        tumvi, euroc, euroc_calib

Sources (environment variables, see kosha_openvio/datasets.py):
    TUMVI_BAGS  /workspace/prateeth/tum-vi-v1-data    dataset-corridor<i>_512_16.bag
    EUROC_ZIPS  /workspace/prateeth/Euroc-Mav-Hall    machine_hall.zip, calibration_datasets.zip

TUM-VI: the bag is read with the `rosbags` package (no ROS needed). The two
image topics become cam0 and cam1 (16-bit images are written as 8-bit PNG, the
high byte, which is also what OpenVIO reads of a 16-bit PNG), the IMU topic
imu0/data.csv, and the motion-capture topic gt/pose_gt.txt (time[ns] x y z qx
qy qz qw). The topics are found by their message type, not by name. The pose
topic of the calibrated TUM-VI bags is in the IMU frame and on the IMU clock
(TUM-VI web page); run_openvio.py detects the frame as for LaMAria.

EuRoC: the archives of the ETH Research Collection hold one zip per sequence
(and its bag); the inner zips are unpacked, bags are skipped.

Ego4D: frames of the video (grayscale PNG, time stamps from the video) and
the IMU csv of the Ego4D download (columns canonical_timestamp_ms, gyro_x..z,
accl_x..z). Ego4D has no calibration and no ground truth: write
<clip>/openvio.yaml from configs/ego4d_template.yaml before running.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

from kosha_openvio import datasets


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


def prepare_tumvi(sequence: str, force: bool) -> None:
    import cv2
    from rosbags.highlevel import AnyReader

    bag = datasets.tumvi_bag(sequence)
    out = datasets.prepared("tumvi", sequence)
    done = out / "prepared.txt"
    if done.is_file() and not force:
        print(f"tumvi {sequence}: already prepared ({out})")
        return
    if not bag.is_file():
        raise FileNotFoundError(f"{bag} not found (TUMVI_BAGS)")
    if out.exists():
        shutil.rmtree(out)
    mav = out / "mav0"

    with AnyReader([bag]) as reader:
        by_type = {}
        for c in reader.connections:
            by_type.setdefault(c.msgtype.split("/")[-1], set()).add(c.topic)
        image_topics = sorted(by_type.get("Image", ()))
        imu_topics = sorted(by_type.get("Imu", ()))
        pose_topics = sorted(by_type.get("TransformStamped", ())) or sorted(by_type.get("PoseStamped", ()))
        print(f"tumvi {sequence}: topics {dict((k, sorted(v)) for k, v in by_type.items())}")
        if len(image_topics) < 1 or len(imu_topics) < 1:
            raise ValueError(f"{bag}: expected image and IMU topics")
        cams = {topic: f"cam{i}" for i, topic in enumerate(image_topics[:2])}
        for name in cams.values():
            (mav / name / "data").mkdir(parents=True)
        (mav / "imu0").mkdir(parents=True)
        (out / "gt").mkdir(parents=True)
        stamps = {name: [] for name in cams.values()}
        imu_rows, gt_rows = [], []
        wanted = set(cams) | {imu_topics[0]} | set(pose_topics[:1])
        connections = [c for c in reader.connections if c.topic in wanted]
        for connection, _, raw in reader.messages(connections=connections):
            msg = reader.deserialize(raw, connection.msgtype)
            t = _stamp_ns(msg.header.stamp)
            if connection.topic in cams:
                name = cams[connection.topic]
                if not cv2.imwrite(str(mav / name / "data" / f"{t}.png"), _image_u8(msg)):
                    raise OSError(f"could not write an image to {mav / name}")
                stamps[name].append(t)
            elif connection.topic == imu_topics[0]:
                w, a = msg.angular_velocity, msg.linear_acceleration
                imu_rows.append((t, w.x, w.y, w.z, a.x, a.y, a.z))
            else:
                if hasattr(msg, "transform"):
                    p, q = msg.transform.translation, msg.transform.rotation
                else:
                    p, q = msg.pose.position, msg.pose.orientation
                gt_rows.append((t, p.x, p.y, p.z, q.x, q.y, q.z, q.w))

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
        if gt_rows[-1][0] < images[0] or gt_rows[0][0] > images[-1]:
            note = ("WARNING: the motion-capture times do not overlap the image times, so this is a raw bag: no "
                    "error metrics. Use the calibrated bags (https://vision.in.tum.de/tumvi/calibrated/512_16/), "
                    "or convert again with TUMVI_MOCAP_OFFSET_NS=<offset of the sequence from the TUM-VI page>.\n")
            print(f"tumvi {sequence}: {note}", file=sys.stderr)
        with open(out / "gt" / "pose_gt.txt", "w") as f:
            f.write("# timestamp[ns] tx ty tz qx qy qz qw (motion capture topic of the bag)\n")
            f.writelines(f"{r[0]} " + " ".join(repr(float(v)) for v in r[1:]) + "\n" for r in gt_rows)
    done.write_text(
        f"source: {bag}\nimages: " + ", ".join(f"{n} {len(set(t))}" for n, t in stamps.items())
        + f"\nimu samples: {len(imu_rows)}\nground-truth poses: {len(gt_rows)}\n"
        + f"image topics: {image_topics}\nimu topic: {imu_topics[0]}\npose topic: {pose_topics[:1]}\n"
        + note)
    print(f"tumvi {sequence}: " + done.read_text().replace("\n", "; "))


# ------------------------------------------------------------------- EuRoC ---


def _unpack_euroc(archive: Path, dataset: str, wanted, force: bool) -> None:
    """Unpack the sequences of an EuRoC archive. Its members are either one
    zip per sequence (<name>.zip, holding mav0/) or the mav0 trees
    themselves; bags are skipped."""
    if not archive.is_file():
        raise FileNotFoundError(f"{archive} not found (EUROC_ZIPS)")
    base = datasets.prepared(dataset)
    base.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as outer:
        names = outer.namelist()
        inner = [n for n in names if n.lower().endswith(".zip")]
        print(f"{archive.name}: {len(names)} members, {len(inner)} sequence archives")
        if inner:
            for member in inner:
                name = Path(member).stem
                if wanted and name not in wanted:
                    continue
                out = base / name
                if (out / "prepared.txt").is_file() and not force:
                    print(f"{dataset} {name}: already prepared ({out})")
                    continue
                if out.exists():
                    shutil.rmtree(out)
                out.mkdir(parents=True)
                tmp = base / f".{name}.zip"
                with outer.open(member) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
                with zipfile.ZipFile(tmp) as z:
                    z.extractall(out)
                tmp.unlink()
                (out / "prepared.txt").write_text(f"source: {archive}:{member}\n")
                print(f"{dataset} {name}: unpacked to {out}")
        else:
            # the mav0 trees are in the archive itself: <...>/<name>/mav0/...
            roots = sorted({n.split("/mav0/")[0] for n in names if "/mav0/" in n})
            for prefix in roots:
                name = Path(prefix).name
                if wanted and name not in wanted:
                    continue
                out = base / name
                if (out / "prepared.txt").is_file() and not force:
                    print(f"{dataset} {name}: already prepared ({out})")
                    continue
                if out.exists():
                    shutil.rmtree(out)
                for n in names:
                    if n.startswith(prefix + "/mav0/") and not n.endswith("/"):
                        target = out / n[len(prefix) + 1:]
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with outer.open(n) as src, open(target, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                (out / "prepared.txt").write_text(f"source: {archive}:{prefix}\n")
                print(f"{dataset} {name}: unpacked to {out}")
    found = datasets.sequences(dataset) if dataset == "euroc_calib" else [
        s for s in datasets.EUROC_SEQUENCES if (base / s).is_dir()]
    print(f"{dataset}: sequences with cameras and IMU: {found}")


# ------------------------------------------------------------------- Ego4D ---


def prepare_ego4d(video: Path, imu: Path, name: str, max_seconds: float, scale: float, force: bool) -> None:
    import csv

    import cv2

    out = datasets.prepared("ego4d", name)
    if (out / "prepared.txt").is_file() and not force:
        print(f"ego4d {name}: already prepared ({out})")
        return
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
        cv2.imwrite(str(out / "cam0" / "data" / f"{t:015d}.png"), gray)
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
    (out / "prepared.txt").write_text(
        f"source: {video}, {imu}\nframes: {len(stamps)} ({fps:.2f} fps, scale {scale})\n"
        f"imu samples: {len(rows)} ({rate:.1f} Hz), median |accel| {accel:.2f}\n")
    print(f"ego4d {name}: " + (out / "prepared.txt").read_text().replace("\n", "; "))
    if rows and not 8.0 < accel < 12.0:
        print(f"WARNING: the median accelerometer norm is {accel:.2f}; OpenVIO expects m/s^2 (about 9.8 at rest). "
              "Check the units of this IMU file.")
    if not keep.is_file():
        print(f"next: write {keep} from {datasets.KOSHA / 'configs' / 'ego4d_template.yaml'} "
              "(camera intrinsics for this image size, rig.imu_from_camera)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", choices=["tumvi", "euroc", "euroc_calib", "ego4d", "all"])
    p.add_argument("sequences", nargs="*", help="sequence names (default: all of the dataset)")
    p.add_argument("--force", action="store_true", help="convert again what is already there")
    p.add_argument("--video", type=Path, help="ego4d: the video file")
    p.add_argument("--imu", type=Path, help="ego4d: the IMU csv of the video")
    p.add_argument("--name", help="ego4d: name of the clip (default: the video file name)")
    p.add_argument("--max-seconds", type=float, default=0.0, help="ego4d: use the first seconds only (0: all)")
    p.add_argument("--scale", type=float, default=1.0, help="ego4d: resize factor of the frames")
    args = p.parse_args()

    failed = []
    todo = ["tumvi", "euroc", "euroc_calib"] if args.dataset == "all" else [args.dataset]
    for dataset in todo:
        try:
            if dataset == "tumvi":
                for seq in args.sequences or datasets.TUMVI_SEQUENCES:
                    try:
                        prepare_tumvi(seq, args.force)
                    except Exception as exc:  # one broken bag must not stop the others
                        print(f"tumvi {seq}: FAILED: {exc}", file=sys.stderr)
                        failed.append(f"tumvi/{seq}")
            elif dataset == "euroc":
                _unpack_euroc(datasets.root("EUROC_ZIPS") / "machine_hall.zip", "euroc",
                              set(args.sequences or datasets.EUROC_SEQUENCES), args.force)
            elif dataset == "euroc_calib":
                _unpack_euroc(datasets.root("EUROC_ZIPS") / "calibration_datasets.zip", "euroc_calib",
                              set(args.sequences), args.force)
            else:
                if not args.video or not args.imu:
                    p.error("ego4d needs --video and --imu")
                prepare_ego4d(args.video, args.imu, args.name or args.video.stem,
                              args.max_seconds, args.scale, args.force)
        except Exception as exc:
            print(f"{dataset}: FAILED: {exc}", file=sys.stderr)
            failed.append(dataset)
    if failed:
        raise SystemExit("FAILED: " + " ".join(failed))


if __name__ == "__main__":
    main()
