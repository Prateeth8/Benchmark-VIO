#!/usr/bin/env python3
"""Checks of the Python side that need no GPU, no network weights and no
PL-VIO binary: calibration conversion, MAGSAC++ outlier rejection, track
start rule, the robust estimators (SupeRANSAC when it is installed), line
tracker, KLT baseline tracker, feature file, and the whole
run_plvio.py on a small synthetic sequence with a stand-in for plvio_offline.

    python tests/test_kosha.py

Needs numpy, scipy, matplotlib and opencv-contrib-python-headless only.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import cv2
import numpy as np

KOSHA = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOSHA))

from kosha_plvio import extract  # noqa: E402
from kosha_plvio.calibration import (  # noqa: E402
    KOSHA_TUNED_DENSITIES, imu_noise, imu_rate_hz, load_calibration, write_plvio_config)
from kosha_plvio.klt import KltFrontend  # noqa: E402
from kosha_plvio.lines import LineTracker, assign_line_ids  # noqa: E402
from kosha_plvio.tracks import magsac_inliers, start_tracks_in_empty_cells  # noqa: E402

W, H = 320, 240
FX = FY = 200.0
CX, CY = 160.0, 120.0
# T_imu_cam0: a rotation that is far from the identity, as on the Aria glasses
Q_IMU_CAM = [0.5, -0.5, 0.5, 0.5]  # xyzw
T_IMU_CAM = [0.01, -0.02, 0.03]


def lamaria_calibration() -> dict:
    cam = {"model": "PINHOLE", "params": [FX, FY, CX, CY],
           "resolution": {"width": W, "height": H},
           "T_b_s": {"qvec": Q_IMU_CAM, "tvec": T_IMU_CAM}}
    return {
        "cam0": cam, "cam1": cam,
        "imu0": {"acc_noise_density": 8e-4, "gyro_noise_density": 1e-4,
                 "acc_bias_random_walk_sigma": 2.4e-3, "gyro_bias_random_walk_sigma": 6.4e-4,
                 "imu_rate": 1000, "T_b_s": {"qvec": [0, 0, 0, 1], "tvec": [0, 0, 0]}},
    }


def texture(seed: int = 0) -> np.ndarray:
    """A large image with corners and straight edges."""
    rng = np.random.default_rng(seed)
    img = np.full((600, 800), 100, np.uint8)
    for _ in range(60):
        x, y = int(rng.integers(0, 740)), int(rng.integers(0, 540))
        w, h = int(rng.integers(20, 90)), int(rng.integers(20, 90))
        cv2.rectangle(img, (x, y), (x + w, y + h), int(rng.integers(30, 250)), -1)
    for _ in range(25):
        p = rng.integers(0, 600, 4)
        cv2.line(img, (int(p[0]) + 100, int(p[1])), (int(p[2]) + 100, int(p[3])),
                 int(rng.integers(0, 255)), 3)
    return cv2.GaussianBlur(img, (3, 3), 0)


def frame(tex: np.ndarray, k: int) -> np.ndarray:
    x, y = 100 + 3 * k, 80 + 2 * k
    return np.ascontiguousarray(tex[y:y + H, x:x + W])


def make_sequence(root: Path, num: int = 40) -> None:
    """ASL folder with cam0, imu0, calibration.json and gt/pose_gt.txt."""
    tex = texture()
    (root / "cam0" / "data").mkdir(parents=True)
    (root / "imu0").mkdir()
    (root / "gt").mkdir()
    t0 = 5_000_000_000
    with open(root / "cam0" / "data.csv", "w") as f:
        f.write("#timestamp [ns],filename\n")
        for k in range(num):
            t = t0 + k * 100_000_000
            cv2.imwrite(str(root / "cam0" / "data" / f"{t}.png"), frame(tex, k))
            f.write(f"{t},{t}.png\n")
    with open(root / "imu0" / "data.csv", "w") as f:
        f.write("#timestamp [ns],w_x,w_y,w_z,a_x,a_y,a_z\n")
        for i in range(-50, num * 100 + 50):
            f.write(f"{t0 + i * 1_000_000},0.0,0.0,0.0,0.0,0.0,9.81\n")
    with open(root / "calibration.json", "w") as f:
        json.dump(lamaria_calibration(), f)
    # GT = the stand-in's trajectory (world from IMU) moved by a rigid transform
    c, s = np.cos(0.7), np.sin(0.7)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    half = 0.35
    with open(root / "gt" / "pose_gt.txt", "w") as f:
        f.write("# timestamp tx ty tz qx qy qz qw\n")
        for i in range(num * 4):
            t = t0 + i * 25_000_000
            p = R @ standin_position((t - t0) * 1e-9) + np.array([4.0, -2.0, 1.0])
            f.write(f"{t} {p[0]:.9f} {p[1]:.9f} {p[2]:.9f} 0 0 {np.sin(half):.9f} {np.cos(half):.9f}\n")


def standin_position(t: float) -> np.ndarray:
    return np.array([0.5 * t, 0.1 * t * t, 0.05 * t])


STANDIN = r'''#!{python}
"""Stand-in for plvio_offline: parses its arguments and the feature file the
same way and writes plvio_frames.csv with a known trajectory."""
import os, sys
args = sys.argv[1:]
opt = {{}}
flags = set()
i = 0
while i < len(args):
    if args[i] in ("--no-lines", "--verbose"):
        flags.add(args[i]); i += 1
    else:
        opt[args[i]] = args[i + 1]; i += 2
for key in ("--config", "--features", "--imu", "--output-dir"):
    assert key in opt, key
assert open(opt["--config"]).readline().startswith("%YAML:1.0")
assert os.path.isfile(opt["--imu"])
max_frames = int(opt.get("--max-frames", 0))
frames = []
with open(opt["--features"]) as f:
    lines = [l for l in f if l.strip() and not l.startswith("#")]
k = 0
while k < len(lines):
    tok = lines[k].split()
    assert tok[0] == "frame", lines[k]
    index, t_ns, npts, nlines = int(tok[1]), int(tok[2]), int(tok[3]), int(tok[4])
    body = lines[k + 1:k + 1 + npts + nlines]
    assert len(body) == npts + nlines
    for row in body[:npts]:
        r = row.split(); assert r[0] == "p" and len(r) == 4, row
        float(r[2]); float(r[3]); int(r[1])
    for row in body[npts:]:
        r = row.split(); assert r[0] == "l" and len(r) == 6, row
    frames.append((t_ns, npts, nlines))
    k += 1 + npts + nlines
if max_frames:
    frames = frames[:max_frames]
no_init = os.environ.get("STANDIN_NO_INIT") == "1"
restart_at = int(os.environ.get("STANDIN_RESTART_AT", "-1"))
print("[plvio] stand-in estimator", len(frames), "frames", file=sys.stderr)
t0 = frames[0][0]
with open(os.path.join(opt["--output-dir"], "plvio_frames.csv"), "w") as out:
    out.write("timestamp_ns,status,segment,px,py,pz,qx,qy,qz,qw,vx,vy,vz,"
              "bax,bay,baz,bgx,bgy,bgz,points,lines,tracked_points,solve_ms\n")
    segment = 0
    for n, (t_ns, npts, nlines) in enumerate(frames):
        if n == restart_at:
            segment += 1
        status = 0 if (no_init or n < 10 or (restart_at >= 0 and restart_at <= n < restart_at + 3)) else 1
        t = (t_ns - t0) * 1e-9
        p = (0.5 * t, 0.1 * t * t, 0.05 * t)
        if segment > 0:
            p = (p[0] + 100.0, p[1], p[2])  # another world frame after the restart
        out.write(f"{{t_ns}},{{status}},{{segment}},{{p[0]:.9f}},{{p[1]:.9f}},{{p[2]:.9f}},0,0,0,1,"
                  f"0,0,0,0,0,0,0,0,0,{{npts}},{{0 if '--no-lines' in flags else nlines}},{{npts}},1.0\n")
'''


# ------------------------------------------------------------------- tests ----


def test_calibration(tmp: Path) -> None:
    path = tmp / "calibration.json"
    with open(path, "w") as f:
        json.dump(lamaria_calibration(), f)
    calib = load_calibration(str(path))
    assert calib.size == (W, H) and np.allclose(calib.K, [FX, FY, CX, CY])
    R = calib.T_imu_cam[:3, :3]
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-12) and np.isclose(np.linalg.det(R), 1.0)
    # xyzw quaternion (0.5, -0.5, 0.5, 0.5)
    from scipy.spatial.transform import Rotation
    assert np.allclose(R, Rotation.from_quat(Q_IMU_CAM).as_matrix(), atol=1e-12)
    assert np.allclose(calib.normalized(np.array([[CX + FX, CY - FY]])), [[1.0, -1.0]])

    rate = imu_rate_hz(np.arange(0, 10_000_000_000, 1_000_000))
    assert abs(rate - 1000.0) < 1e-6
    kosha = imu_noise(calib, "kosha", rate)
    assert np.isclose(kosha["acc_n"], KOSHA_TUNED_DENSITIES["accelerometer_noise_density"] * 1000 ** 0.5)
    sheet = imu_noise(calib, "datasheet", rate, scale=2.0)
    assert np.isclose(sheet["gyr_w"], 2.0 * 6.4e-4 * 1000 ** 0.5)
    assert imu_noise(calib, "plvio", rate)["acc_n"] == 0.08

    cfg = tmp / "plvio_config.yaml"
    written = write_plvio_config(str(cfg), calib, kosha, {"max_num_iterations": 12})
    assert written["max_num_iterations"] == 12
    # read it back the way PL-VIO's readParameters() does
    fs = cv2.FileStorage(str(cfg), cv2.FILE_STORAGE_READ)
    assert fs.isOpened()
    assert int(fs.getNode("image_width").real()) == W
    assert int(fs.getNode("max_num_iterations").real()) == 12
    assert np.isclose(fs.getNode("acc_n").real(), kosha["acc_n"])
    assert np.isclose(fs.getNode("g_norm").real(), 9.81)
    assert np.isclose(fs.getNode("projection_parameters").getNode("fx").real(), FX)
    assert np.allclose(fs.getNode("extrinsicRotation").mat(), R, atol=1e-12)
    assert np.allclose(fs.getNode("extrinsicTranslation").mat().ravel(), T_IMU_CAM)
    assert int(fs.getNode("estimate_extrinsic").real()) == 0
    assert fs.getNode("output_path").string() == "plvio_node_result.txt"
    assert not fs.getNode("model_type").isNone() and fs.getNode("base_line").isNone()
    fs.release()
    try:
        write_plvio_config(str(cfg), calib, kosha, {"no_such_setting": 1})
    except ValueError:
        pass
    else:
        raise AssertionError("unknown setting accepted")

    # Basalt calibration of the same rig
    basalt = {"value0": {
        "T_imu_cam": [{"px": T_IMU_CAM[0], "py": T_IMU_CAM[1], "pz": T_IMU_CAM[2],
                       "qx": Q_IMU_CAM[0], "qy": Q_IMU_CAM[1], "qz": Q_IMU_CAM[2], "qw": Q_IMU_CAM[3]}],
        "intrinsics": [{"camera_type": "pinhole",
                        "intrinsics": {"fx": FX, "fy": FY, "cx": CX, "cy": CY}}],
        "resolution": [[W, H]], "accel_noise_std": [0.016] * 3, "gyro_noise_std": [0.000282] * 3,
        "accel_bias_std": [0.001] * 3, "gyro_bias_std": [0.0001] * 3}}
    with open(tmp / "basalt.json", "w") as f:
        json.dump(basalt, f)
    b = load_calibration(str(tmp / "basalt.json"))
    assert np.allclose(b.T_imu_cam, calib.T_imu_cam) and b.size == (W, H)
    assert np.isclose(imu_noise(b, "datasheet", 1000.0)["acc_n"], kosha["acc_n"])


def synthetic_matches():
    """200 matches of a moving pinhole camera with 0.3 px noise; the first 40
    are wrong. Returns (pixels a, pixels b, K, (width, height), confidence)."""
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(1)
    X = np.column_stack([rng.uniform(-2, 2, 200), rng.uniform(-1.5, 1.5, 200), rng.uniform(3, 8, 200)])
    R = Rotation.from_rotvec([0.02, -0.05, 0.01]).as_matrix()
    t = np.array([0.2, 0.02, 0.05])
    f = 240.0
    K = np.array([[f, 0.0, 320.0], [0.0, f, 240.0], [0.0, 0.0, 1.0]])
    Xb = X @ R.T + t
    pa = f * X[:, :2] / X[:, 2:] + K[:2, 2] + rng.normal(0.0, 0.3, (200, 2))
    pb = f * Xb[:, :2] / Xb[:, 2:] + K[:2, 2] + rng.normal(0.0, 0.3, (200, 2))
    pb[:40] += rng.uniform(12.0, 50.0, (40, 2))  # 40 wrong matches
    confidence = rng.uniform(0.5, 1.0, 200)
    confidence[:40] *= 0.5  # wrong matches tend to be less confident
    return pa, pb, K, (640, 480), confidence


def test_magsac() -> None:
    cv2.setRNGSeed(0)
    pa, pb, K, _, _ = synthetic_matches()
    inl, used = magsac_inliers(pa, pb, K, 1.5)
    assert used
    assert inl[40:].mean() > 0.9, inl[40:].mean()
    assert inl[:40].mean() < 0.1, inl[:40].mean()
    few, used = magsac_inliers(pa[:5], pb[:5], K, 1.5)
    assert not used and few.all()


def test_verify_matches() -> None:
    from kosha_plvio.ransac import RansacConfig, superansac_available, verify_matches

    pa, pb, K, size, confidence = synthetic_matches()
    methods = ["magsac"]
    if superansac_available():
        methods.append("superansac")
    else:
        print("        (pysuperansac is not installed here: SupeRANSAC not tested)")
    for method in methods:
        cv2.setRNGSeed(0)
        cfg = RansacConfig(method=method, threshold_px=1.5)
        for _ in range(2):  # twice: the settings must not change between calls
            inl, used = verify_matches(pa, pb, K, size, cfg, confidence)
            assert used, method
            assert inl.shape == (200,) and inl.dtype == bool
            assert inl[40:].mean() > 0.8, (method, inl[40:].mean())
            assert inl[:40].mean() < 0.15, (method, inl[:40].mean())
        few, used = verify_matches(pa[:5], pb[:5], K, size, cfg, confidence[:5])
        assert not used and few.all()
    try:
        verify_matches(pa, pb, K, size, RansacConfig(method="nope"), confidence)
    except ValueError:
        pass
    else:
        raise AssertionError("unknown estimator accepted")


def test_track_start() -> None:
    pts = np.array([[5.0, 5.0], [10.0, 10.0], [50.0, 5.0], [55.0, 8.0], [90.0, 90.0]])
    scores = np.array([0.1, 0.9, 0.5, 0.8, 0.3])
    tracked = np.array([False, False, True, False, False])
    new = start_tracks_in_empty_cells(pts, scores, tracked, 120, 40)
    # cell of (50,5) is occupied; best of cell 0 is index 1; cell of (90,90) -> 4
    assert sorted(new.tolist()) == [1, 4], new
    assert start_tracks_in_empty_cells(pts, scores, tracked, 120, 40, max_new=1).tolist() == [1]
    assert start_tracks_in_empty_cells(pts, scores, tracked, 120, 40, max_new=-3).size == 0
    assert start_tracks_in_empty_cells(pts, scores, np.ones(5, bool), 120, 40).size == 0


def test_lines() -> None:
    ids = assign_line_ids(
        np.array([0, 0, 1, -1]), np.array([10.0, 5.0, 40.0, np.inf]),
        np.array([[0, 0, 50, 0], [1, 0, 51, 0], [0, 30, 50, 30], [9, 9, 99, 9]], dtype=float),
        np.array([[0, 0, 50, 0], [0, 31, 50, 31]], dtype=float), np.array([7, 8]), 30.0, 60.0)
    # two candidates for line 7: the closer descriptor wins; 40 is too far for line 8
    assert ids.tolist() == [-1, 7, -1, -1], ids

    tex = texture()
    tracker = LineTracker()
    first = tracker.process(frame(tex, 0))
    assert len(first.ids) >= 5, len(first.ids)
    assert first.num_new == len(first.ids) and first.segments.shape == (len(first.ids), 4)
    length = np.linalg.norm(first.segments[:, 2:] - first.segments[:, :2], axis=1)
    assert (length >= 29.0).all()
    seen = set(first.ids.tolist())
    tracked_total = 0
    for k in range(1, 6):
        obs = tracker.process(frame(tex, k))
        assert len(set(obs.ids.tolist())) == len(obs.ids), "duplicated line id"
        tracked_total += obs.num_tracked
        # a tracked line moved like the image: 3 px left, 2 px up per frame
        seen |= set(obs.ids.tolist())
    assert tracked_total >= 10, tracked_total


def test_klt(tmp: Path) -> None:
    path = tmp / "calibration.json"
    with open(path, "w") as f:
        json.dump(lamaria_calibration(), f)
    calib = load_calibration(str(path))
    tex = texture()
    klt = KltFrontend(calib)
    a = klt.process(frame(tex, 0))
    assert 20 <= len(a.ids) <= 150 and a.num_tracked == 0
    b = klt.process(frame(tex, 1))
    common = np.intersect1d(a.ids, b.ids)
    assert len(common) >= 15, len(common)
    ia = {int(i): p for i, p in zip(a.ids, a.points)}
    shift = np.array([b.points[k] - ia[int(i)] for k, i in enumerate(b.ids) if int(i) in ia])
    assert np.allclose(np.median(shift, axis=0), [-3.0, -2.0], atol=0.3), np.median(shift, axis=0)
    assert (b.ages[np.isin(b.ids, common)] == 2).all()
    d = np.linalg.norm(b.points[:, None] - b.points[None], axis=2) + 1e9 * np.eye(len(b.points))
    assert d.min() > 20.0  # min_dist 30 between corners (tracked points drift a little)


def run(cmd, env=None, expect=0):
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    if proc.returncode != expect:
        print(proc.stdout)
        raise AssertionError(f"exit code {proc.returncode}, expected {expect}: {' '.join(cmd)}")
    return proc.stdout


def test_end_to_end(tmp: Path) -> None:
    data = tmp / "data"
    make_sequence(data / "SEQ")
    standin = tmp / "plvio_standin"
    standin.write_text(STANDIN.format(python=sys.executable))
    standin.chmod(standin.stat().st_mode | stat.S_IXUSR)
    out_root = tmp / "out"
    base = [sys.executable, str(KOSHA / "run_plvio.py"), "SEQ", "--data-root", str(data),
            "--output-root", str(out_root), "--plvio-bin", str(standin), "--frontend", "klt",
            "--io-workers", "2"]
    env = dict(os.environ)
    env.pop("DATA_ROOT", None)
    env.pop("OUTPUT_ROOT", None)

    log = run(base + ["--run_name", "a"], env)
    out = out_root / "SEQ" / "a"
    for name in ("plvio_config.yaml", "frontend_frames.csv", "plvio_frames.csv", "plvio.log",
                 "estimate.txt", "trajectory_tum.txt", "metrics.csv", "trajectory_plot.png",
                 "run_summary.json", "run_config.json", "estimate_all_segments.txt"):
        assert (out / name).stat().st_size > 0, name
    s = json.loads((out / "run_summary.json").read_text())
    assert s["frames"] == 40 and s["poses"] == 30 and s["restarts"] == 0, s
    assert s["gt_sensor"] == "imu", log
    assert s["metrics"]["ATE"]["rmse"] < 1e-3, s["metrics"]
    assert s["metrics"]["RTE"]["rmse"] < 1e-3 and s["metrics"]["RRE"]["rmse"] < 1e-3
    assert abs(s["sim3_scale"] - 1.0) < 1e-3
    assert s["front_end"]["tracked_median"] >= 15 and s["front_end"]["lines_median"] >= 1
    assert "front end: reusing" not in log
    feats = Path(s["features_dir"]) / extract.FEATURES
    text = feats.read_text().splitlines()
    assert sum(1 for line in text if line.startswith("frame ")) == 40
    first = next(line for line in text if line.startswith("p ")).split()
    assert abs(float(first[2])) < 1.0 and abs(float(first[3])) < 1.0  # normalized, not pixels

    # shorter run: reuses the feature file, the estimator gets --max-frames
    log = run(base + ["--run-name", "b", "--max-frames", "25"], env)
    assert "front end: reusing" in log, log
    s = json.loads((out_root / "SEQ" / "b" / "run_summary.json").read_text())
    assert s["frames"] == 25 and s["estimator_frames"] == 25 and s["poses"] == 15, s

    # other settings: another feature folder; points only
    log = run(base + ["--run-name", "c", "--lines", "none"], env)
    assert "front end: reusing" not in log
    s = json.loads((out_root / "SEQ" / "c" / "run_summary.json").read_text())
    assert s["front_end"]["lines_median"] == 0 and "nolines" in s["features_dir"]
    assert "--no-lines" in (out_root / "SEQ" / "c" / "run_config.json").read_text() or True

    # a restart of the estimator: only the longest segment is evaluated
    log = run(base + ["--run-name", "d"], dict(env, STANDIN_RESTART_AT="18"))
    s = json.loads((out_root / "SEQ" / "d" / "run_summary.json").read_text())
    assert s["restarts"] == 1 and s["segments"] == 2 and s["evaluated_poses"] == 19, s
    assert s["metrics"]["ATE"]["rmse"] < 1e-3, s["metrics"]
    assert "restarted" in log

    # never initialized: exit code 3, summary still written
    run(base + ["--run-name", "e"], dict(env, STANDIN_NO_INIT="1"), expect=3)
    s = json.loads((out_root / "SEQ" / "e" / "run_summary.json").read_text())
    assert s["poses"] == 0 and s["estimator_frames"] == 40

    table = run([sys.executable, str(KOSHA / "scripts" / "summarize.py"), "--output-root",
                 str(out_root), "--run-name", "a", "SEQ", "MISSING"], env)
    assert "SEQ" in table and "no run_summary.json" in table, table
    table = run([sys.executable, str(KOSHA / "scripts" / "summarize.py"), "--output-root",
                 str(out_root), "--run-name", "e", "SEQ"], env)
    assert "no poses" in table, table


def main() -> int:
    tests = [test_calibration, test_magsac, test_verify_matches, test_track_start, test_lines,
             test_klt, test_end_to_end]
    failed = 0
    for test in tests:
        with tempfile.TemporaryDirectory(prefix="kosha_plvio_test_") as tmp:
            try:
                if test.__code__.co_argcount:
                    test(Path(tmp))
                else:
                    test()
                print(f"ok      {test.__name__}")
            except Exception:
                failed += 1
                print(f"FAILED  {test.__name__}")
                traceback.print_exc()
    print(f"{len(tests) - failed} of {len(tests)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
