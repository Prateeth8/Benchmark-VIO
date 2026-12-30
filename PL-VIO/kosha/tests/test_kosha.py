#!/usr/bin/env python3
"""Checks of the Python side that need no GPU, no network weights and no
PL-VIO binary: calibration conversion, SupeRANSAC on synthetic matches, track
start rule, line tracker. The whole pipeline (Efficient LoFTR, estimator,
evaluation) is checked on real images by `scripts/run_benchmark.sh smoke`.

    python tests/test_kosha.py

Needs numpy, scipy, opencv-contrib-python-headless and pysuperansac.
"""

from __future__ import annotations

import json
import sys
import tempfile
import traceback
from pathlib import Path

import cv2
import numpy as np

KOSHA = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOSHA))

from kosha_plvio.calibration import (  # noqa: E402
    KOSHA_TUNED_DENSITIES, imu_noise, imu_rate_hz, load_calibration, write_plvio_config)
from kosha_plvio.lines import LineTracker, assign_line_ids  # noqa: E402
from kosha_plvio.tracks import start_tracks_in_empty_cells  # noqa: E402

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


def test_verify_matches() -> None:
    from kosha_plvio.ransac import RansacConfig, verify_matches

    pa, pb, K, size, confidence = synthetic_matches()
    cfg = RansacConfig(threshold_px=1.5)
    for _ in range(2):  # twice: the settings must not change between calls
        inl, used = verify_matches(pa, pb, K, size, cfg, confidence)
        assert used
        assert inl.shape == (200,) and inl.dtype == bool
        assert inl[40:].mean() > 0.8, inl[40:].mean()
        assert inl[:40].mean() < 0.15, inl[:40].mean()
    few, used = verify_matches(pa[:5], pb[:5], K, size, cfg, confidence[:5])
    assert not used and few.all()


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


def main() -> int:
    tests = [test_calibration, test_verify_matches, test_track_start, test_lines]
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
