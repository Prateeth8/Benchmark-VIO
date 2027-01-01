"""Kosha recordings (rectified stereo video + IMU) as sequences for run_openvins.py.

A session folder $KOSHA_ROOT/<session>/ holds

    video/left.mp4, right.mp4   rectified stereo pair, 1920 x 1200, 30 fps (frame i is shown at i / fps)
    video/frame_ts.json         frame index -> timestamp [ns] of the left / right frame (device clock)
    video/imu.json.gz           samples: timestamp_ns, angular_velocity_deg_s, linear_acceleration_m_s2
    video/calib.json            rectified cameras (left/right K, R, P), cam0-IMU transform, IMU noise
    video/imu_sync.json         time offset between the IMU and the frame timestamps
    spans/covered.json          the spans of the recording the existing VIO covered (its segments)
    vio/0000.mcap               the trajectory of the existing VIO (/vio/pose: IMU pose per frame, per segment)

A sequence is one segment of the existing VIO, "seg0", "seg1", ...: the frames from KOSHA_LEAD_S seconds before
the segment starts (the filter needs some frames to initialize) to its end. `ensure` writes it once to
$DATA_CACHE/kosha/<session>/<segment>_w<width>_v2/ in the layout run_openvins.py reads for LaMAria:

    cam0/, cam1/     grayscale PNG images scaled to KOSHA_WIDTH (default 720 x 450), data.csv
    imu0/data.csv    timestamp [ns], gyroscope [rad/s], accelerometer [m/s^2]
    calibration.json pinhole cameras at that size, T_imu_cam, IMU noise (the layout of a Basalt calibration)
    gt/pose_gt.txt   the poses of the existing VIO in that segment: the REFERENCE of the comparison. It is an
                     estimate (OpenVINS with its KLT tracker), not a ground truth.

Environment: KOSHA_ROOT (default /workspace/prateeth/kosha-v1-data), KOSHA_SESSION (default: the first session
folder there), KOSHA_WIDTH (720), KOSHA_LEAD_S (5), DATA_CACHE (/root/openvins/data).
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

MARKER = "prepared.txt"
FULL_WIDTH = 1920


def root() -> Path:
    return Path(os.environ.get("KOSHA_ROOT", "/workspace/prateeth/kosha-v1-data"))


def session_dir() -> Path:
    name = os.environ.get("KOSHA_SESSION")
    if name:
        path = root() / name
        if not (path / "video" / "left.mp4").is_file():
            raise FileNotFoundError(f"{path}/video/left.mp4 does not exist")
        return path
    found = sorted(p for p in root().glob("*") if (p / "video" / "left.mp4").is_file())
    if not found:
        raise FileNotFoundError(f"no session (<session>/video/left.mp4) in {root()}")
    return found[0]


def width() -> int:
    return int(os.environ.get("KOSHA_WIDTH", "720"))


def _segments(session: Path) -> list:
    """[(vio segment id, start_ns, end_ns)] of the spans the existing VIO covered, in time order.

    vio/0000_coverage.json is the VIO's own record: its segment_id is the segment_id of the poses in
    vio/0000.mcap. (spans/covered.json has the same spans, but its vio_segment_index is not unique.)"""
    out = {}
    coverage = session / "vio" / "0000_coverage.json"
    covered = session / "spans" / "covered.json"
    if coverage.is_file():
        for s in json.loads(coverage.read_text())["segments"]:
            span = (int(s["first_timestamp_ns"]), int(s["last_timestamp_ns"]))
            if span[1] > span[0]:
                out.setdefault(int(s["segment_id"]), span)  # the first attempt that is listed for a segment
    elif covered.is_file():
        for s in json.loads(covered.read_text())["segments"]:
            out[int(s["index"])] = (int(s["start_ns"]), int(s["end_ns"]))
    return sorted((i, a, b) for i, (a, b) in out.items())


def default_tags() -> list:
    return ["seg0"]


def available() -> list:
    try:
        return [f"seg{i}" for i, _, _ in _segments(session_dir())]
    except FileNotFoundError:
        return []


def _frame_times(session: Path):
    data = json.loads((session / "video" / "frame_ts.json").read_text())
    ts = data["frame_ts"]
    n = len(ts)
    t = np.asarray([int(ts[str(i)]) for i in range(n)], dtype=np.int64)  # KeyError: a frame without a timestamp
    return t, float(data.get("fps") or 30.0)


def _imu(session: Path, cache: Path):
    """(t_ns (N,), gyro [rad/s] (N,3), accel [m/s^2] (N,3)) of the whole recording; parsed once per session."""
    file = cache / "imu.npz"
    if file.is_file():
        d = np.load(file)
        return d["t"], d["gyro"], d["accel"]
    print("kosha: reading video/imu.json.gz (once per session, about a minute) ...", flush=True)
    with gzip.open(session / "video" / "imu.json.gz", "rt") as f:
        samples = json.load(f)["samples"]
    n = len(samples)
    t = np.zeros(n, dtype=np.int64)
    gyro = np.zeros((n, 3))
    accel = np.zeros((n, 3))
    for i, s in enumerate(samples):
        t[i] = int(s["timestamp_ns"])
        w, a = s["angular_velocity_deg_s"], s["linear_acceleration_m_s2"]
        gyro[i] = (w["x"], w["y"], w["z"])
        accel[i] = (a["x"], a["y"], a["z"])
    del samples
    gyro = np.radians(gyro)
    order = np.argsort(t, kind="stable")
    t, gyro, accel = t[order], gyro[order], accel[order]
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(file, t=t, gyro=gyro, accel=accel)
    return t, gyro, accel


def _calibration(session: Path, scale: float, out_w: int, out_h: int) -> dict:
    """The rectified pair at the output size, in the layout calibration.load_rig reads (Basalt)."""
    from scipy.spatial.transform import Rotation

    calib = json.loads((session / "video" / "calib.json").read_text())
    K = np.asarray(calib["left"]["K"], dtype=np.float64).reshape(3, 3)
    P1 = np.asarray(calib["right"]["P"], dtype=np.float64).reshape(3, 4)
    # a pixel centre (u + 0.5) scales with the image
    fx, fy = K[0, 0] * scale, K[1, 1] * scale
    cx, cy = (K[0, 2] + 0.5) * scale - 0.5, (K[1, 2] + 0.5) * scale - 0.5
    baseline = -P1[0, 3] / P1[0, 0]  # P_right[0,3] = -fx * baseline
    if not 0.0 < baseline < 1.0:
        raise ValueError(f"calib.json: implausible baseline {baseline} m")

    # T_cam0_imu (Kalibr: a point in the IMU frame -> the unrectified cam0). The rectified left camera is the
    # unrectified one turned by left.R (x_rect = R x_raw), the rectified right one is `baseline` along +x.
    source = calib.get("rectify_source") or {}
    if source.get("T_cam0_imu"):
        T_raw_imu, where = source["T_cam0_imu"], "rectify_source.T_cam0_imu"
    else:
        T_raw_imu, where = calib["calibration_blob_cam_imu"]["T_cam0_imu"], "calibration_blob_cam_imu.T_cam0_imu"
    T_raw_imu = np.asarray(T_raw_imu, dtype=np.float64).reshape(4, 4)
    R_rect = np.eye(4)
    R_rect[:3, :3] = np.asarray(calib["left"]["R"], dtype=np.float64).reshape(3, 3)
    T_imu_cam0 = np.linalg.inv(R_rect @ T_raw_imu)
    T_c0_c1 = np.eye(4)
    T_c0_c1[0, 3] = baseline  # p_cam0 = p_cam1 + (baseline, 0, 0)
    T_imu_cam1 = T_imu_cam0 @ T_c0_c1

    def pose(T):
        U, _, Vt = np.linalg.svd(T[:3, :3])  # nearest rotation (the file has rounded numbers)
        q = Rotation.from_matrix(U @ Vt).as_quat()  # x y z w
        return {"px": float(T[0, 3]), "py": float(T[1, 3]), "pz": float(T[2, 3]),
                "qx": float(q[0]), "qy": float(q[1]), "qz": float(q[2]), "qw": float(q[3])}

    intr = {"camera_type": "pinhole", "intrinsics": {"fx": fx, "fy": fy, "cx": cx, "cy": cy}}
    noise = (calib.get("rig") or {}).get("imu_noise") or {}
    timeshift = None
    sync = session / "video" / "imu_sync.json"
    if sync.is_file():
        value = json.loads(sync.read_text()).get("imu_time_offset_ms")
        timeshift = None if value is None else float(value) / 1000.0  # t_imu = t_cam + offset
    if timeshift is None:
        timeshift = float((calib.get("calibration_blob_cam_imu") or {}).get("timeshift_cam_imu_s") or 0.0)
    return {
        "value0": {
            "T_imu_cam": [pose(T_imu_cam0), pose(T_imu_cam1)],
            "intrinsics": [intr, intr],
            "resolution": [[out_w, out_h], [out_w, out_h]],
            "gyro_noise_std": [float(noise.get("gyroscope_noise_density", 1.6968e-04))] * 3,
            "gyro_bias_std": [float(noise.get("gyroscope_random_walk", 1.9393e-05))] * 3,
            "accel_noise_std": [float(noise.get("accelerometer_noise_density", 2.0e-03))] * 3,
            "accel_bias_std": [float(noise.get("accelerometer_random_walk", 3.0e-03))] * 3,
        },
        "kosha": {"timeshift_cam_imu_s": timeshift, "baseline_m": float(baseline), "cam_imu_from": where,
                  "recording": calib.get("recording"), "scale": scale},
    }


def _reference(session: Path, segment: int, path: Path) -> int:
    """/vio/pose of one segment of vio/0000.mcap -> timestamp [ns] x y z qx qy qz qw. Returns the number of poses."""
    mcap = session / "vio" / "0000.mcap"
    if not mcap.is_file():
        return 0
    try:
        from mcap.reader import make_reader
    except ImportError:
        print("kosha: the package `mcap` is not installed (pip install mcap): no reference trajectory")
        return 0
    rows = []
    with open(mcap, "rb") as f:
        for _, _, message in make_reader(f).iter_messages(topics=["/vio/pose"]):
            m = json.loads(message.data)
            if int(m.get("segment_id", -1)) != segment:
                continue
            p, q = m["position"], m["orientation"]
            rows.append((int(m["timestamp_ns"]), p["x"], p["y"], p["z"], q["x"], q["y"], q["z"], q["w"]))
    rows.sort()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("# poses of the existing VIO (vio/0000.mcap /vio/pose, IMU frame): an estimate, not a ground truth\n")
        f.write("# timestamp [ns] x y z qx qy qz qw\n")
        for r in rows:
            f.write(f"{r[0]} " + " ".join(repr(float(v)) for v in r[1:]) + "\n")
    return len(rows)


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
    """The folder of a sequence ("seg<N>"), written from the session when it is not in the cache."""
    if not (tag.startswith("seg") and tag[3:].isdigit()):
        raise ValueError(f"kosha sequence {tag!r}: expected seg0, seg1, ... ({' '.join(available())})")
    segment = int(tag[3:])
    session = session_dir()
    out_w = width()
    scale = out_w / FULL_WIDTH
    cache = Path(os.environ.get("DATA_CACHE", "/root/openvins/data")) / "kosha" / session.name
    out = cache / f"{tag}_w{out_w}_v2"  # v2: the span of a segment from vio/0000_coverage.json
    if _is_enough(out, max_frames):
        return out
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is not installed: apt-get install -y ffmpeg")

    spans = {i: (a, b) for i, a, b in _segments(session)}
    if segment not in spans:
        raise ValueError(f"{session.name} has no VIO segment {segment} (there are: {sorted(spans)})")
    start_ns, end_ns = spans[segment]
    lead_ns = int(float(os.environ.get("KOSHA_LEAD_S", "5")) * 1e9)
    frame_t, fps = _frame_times(session)
    first = int(np.searchsorted(frame_t, start_ns - lead_ns, side="left"))
    last = int(np.searchsorted(frame_t, end_ns, side="right")) - 1
    count = last - first + 1
    if max_frames > 0:
        count = min(count, max_frames)
    if count < 2:
        raise ValueError(f"{tag}: no frames in the span {start_ns} ... {end_ns} ns")

    calib = json.loads((session / "video" / "calib.json").read_text())
    out_h = int(round(int(calib["left"]["height"]) * scale))
    print(f"kosha: session {session.name}, {tag}: existing VIO {start_ns / 1e9:.1f} ... {end_ns / 1e9:.1f} s, "
          f"frames {first} ... {first + count - 1} ({count / fps:.1f} s), "
          f"images {out_w} x {out_h} -> {out}", flush=True)
    if out.exists():
        shutil.rmtree(out)
    started = time.perf_counter()

    # --- images: both videos decoded at once; frame i of a video is at i / fps -------------------------------
    procs = []
    for cam, side in enumerate(("left", "right")):
        folder = out / f"cam{cam}" / "data"
        folder.mkdir(parents=True)
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{max(first - 0.5, 0.0) / fps:.6f}",
               "-i", str(session / "video" / f"{side}.mp4"), "-frames:v", str(count), "-vsync", "0",
               "-vf", f"scale={out_w}:{out_h}:flags=area,format=gray", "-start_number", "0",
               "-compression_level", "1", str(folder / "%06d.png")]
        procs.append((side, folder, subprocess.Popen(cmd)))
    for side, folder, proc in procs:
        while proc.poll() is None:
            time.sleep(10)
            done = sum(1 for _ in folder.iterdir())
            print(f"kosha: {side}.mp4: {done} / {count} images", flush=True)
        have = sum(1 for _ in folder.iterdir())
        if proc.returncode != 0 or have != count:
            raise RuntimeError(f"ffmpeg on {side}.mp4: exit code {proc.returncode}, {have} of {count} images")
    times = frame_t[first:first + count]
    for cam in (0, 1):
        with open(out / f"cam{cam}" / "data.csv", "w") as f:
            f.write("#timestamp [ns],filename\n")
            for k, t in enumerate(times):
                f.write(f"{int(t)},{k:06d}.png\n")  # the left timestamp for the pair (the right one is ~30 us later)

    # --- IMU --------------------------------------------------------------------------------------------------
    t, gyro, accel = _imu(session, cache)
    lo, hi = np.searchsorted(t, [int(times[0]) - 1_000_000_000, int(times[-1]) + 2_000_000_000])
    (out / "imu0").mkdir()
    with open(out / "imu0" / "data.csv", "w") as f:
        f.write("#timestamp [ns],w_x,w_y,w_z [rad/s],a_x,a_y,a_z [m/s^2]\n")
        for i in range(lo, hi):
            f.write(f"{int(t[i])}," + ",".join(repr(float(v)) for v in (*gyro[i], *accel[i])) + "\n")

    # --- calibration and the reference trajectory -------------------------------------------------------------
    calibration = _calibration(session, scale, out_w, out_h)
    calibration["kosha"].update({"session": session.name, "segment": segment, "first_frame": first,
                                 "frames": count, "fps": fps})
    (out / "calibration.json").write_text(json.dumps(calibration, indent=2))
    poses = _reference(session, segment, out / "gt" / "pose_gt.txt")

    (out / MARKER).write_text(f"session: {session}\nsegment: {segment}\nfirst_frame: {first}\nframes: {count}\n"
                              f"frames_limit: {max_frames if max_frames > 0 else 0}\nreference_poses: {poses}\n")
    print(f"kosha: {count} stereo pairs, {hi - lo} IMU samples, {poses} reference poses of the existing VIO "
          f"in {time.perf_counter() - started:.0f}s", flush=True)
    sys.stdout.flush()
    return out
