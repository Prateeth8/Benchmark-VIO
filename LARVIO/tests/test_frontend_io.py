#!/usr/bin/env python3
"""Tests of the parts around the front end that need neither data nor a GPU:
the track file, the LARVIO configuration written from a LaMAria calibration,
and the trajectory evaluation.

    python tests/test_frontend_io.py        prints "front-end files: all checks passed"

Needs numpy and scipy; uses OpenCV (reads the configuration back the way
LARVIO does) and build/test_track_feed (reads the track file with the C++
reader) when they are there.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from learned_frontend.evaluation import Trajectory, evaluate, load_trajectory  # noqa: E402
from learned_frontend.lamaria import load_calibration, write_larvio_config  # noqa: E402
from learned_frontend.tracks_io import TrackWriter, read_header, read_tracks  # noqa: E402

# cam0 of EuRoC (mav0/cam0/sensor.yaml): T_BS, camera frame -> IMU frame
EUROC_T_BS = np.array([
    [0.0148655429818, -0.999880929698, 0.00414029679422, -0.0216401454975],
    [0.999557249008, 0.0149672133247, 0.025715529948, -0.064676986768],
    [-0.0257744366974, 0.00375618835797, 0.999660727178, 0.00981073058949],
    [0.0, 0.0, 0.0, 1.0],
])


def matrix_to_quat_xyzw(R: np.ndarray):
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(R).as_quat().tolist()


def write_calibration(path: Path, T_imu_cam: np.ndarray) -> None:
    calib = {
        "cam0": {
            "model": "PINHOLE",
            "params": [241.6048925567284, 241.6048925567284, 382.4294238671119, 286.5297672809754],
            "resolution": {"width": 758, "height": 572},
            "T_b_s": {"qvec": matrix_to_quat_xyzw(T_imu_cam[:3, :3]),
                      "tvec": T_imu_cam[:3, 3].tolist()},
        },
        "imu0": {
            "acc_noise_density": 7.8448e-4, "gyro_noise_density": 1.7453e-4,
            "acc_bias_random_walk_sigma": 6.4483e-3, "gyro_bias_random_walk_sigma": 2.4437e-4,
            "imu_rate": 1000,
            "T_b_s": {"qvec": [0, 0, 0, 1], "tvec": [0, 0, 0]},
        },
    }
    path.write_text(json.dumps(calib))


def euroc_yaml_T_cam_imu() -> np.ndarray:
    """The matrix LARVIO ships for EuRoC (config/euroc.yaml)."""
    text = (ROOT / "config" / "euroc.yaml").read_text()
    data = re.search(r"T_cam_imu:.*?data:\s*\[(.*?)\]", text, re.S).group(1)
    return np.array([float(v) for v in data.replace("\n", " ").split(",")]).reshape(4, 4)


def test_tracks(tmp: Path) -> None:
    path = tmp / "tracks.bin"
    rng = np.random.default_rng(0)
    frames = []
    with TrackWriter(path, 758, 572) as writer:
        for i in range(5):
            n = [3, 0, 7, 2, 4][i]
            ids = rng.choice(1000, size=n, replace=False)
            pts = rng.uniform([0, 0], [757, 571], size=(n, 2))
            writer.add(1389350666375 + 50_000_000 * i, ids, pts)
            frames.append((1389350666375 + 50_000_000 * i, ids, pts))
    assert read_header(path) == (758, 572, 5)
    back = list(read_tracks(path))
    assert len(back) == 5
    for (t, ids, pts), (t2, rec) in zip(frames, back):
        assert t == t2 and np.array_equal(rec["id"], ids)
        assert np.allclose(rec["x"], pts[:, 0], atol=1e-4) and np.allclose(rec["y"], pts[:, 1], atol=1e-4)

    # the C++ reader of the estimator must see the same content
    reader = Path(os.environ.get("TRACK_FEED_TEST", ROOT / "build" / "test_track_feed"))
    if reader.is_file():
        out = subprocess.run([str(reader), "--read", str(path)], capture_output=True, text=True)
        assert out.returncode == 0, out.stdout + out.stderr
        got = dict(item.split("=") for item in out.stdout.split())
        assert int(got["frames"]) == 5 and int(got["records"]) == 16
        assert int(got["width"]) == 758 and int(got["height"]) == 572
        assert int(got["last_t_ns"]) == frames[-1][0]
        assert int(got["id_sum"]) == int(sum(int(f[1].sum()) for f in frames))
        x_sum = sum(float(np.float32(f[2][:, 0]).astype(np.float64).sum()) for f in frames)
        assert abs(float(got["x_sum"]) - x_sum) < 1e-3, (got["x_sum"], x_sum)
        print("  track file: Python writer and C++ reader agree")
    else:
        print("  track file: build/test_track_feed not built, C++ reader not checked")

    # a file whose writer was interrupted is not valid
    writer = TrackWriter(tmp / "partial.bin", 758, 572)
    writer.add(1, [1], [[2.0, 3.0]])
    writer._file.flush()
    assert read_header(tmp / "partial.bin")[2] > 10**9
    writer._file.close()

    for bad in (lambda w: w.add(5, [1, 1], [[0, 0], [1, 1]]),      # repeated id
                lambda w: w.add(5, [-1], [[0, 0]]),                # negative id
                lambda w: w.add(5, [1], [[float("nan"), 0]]),      # non-finite position
                lambda w: (w.add(5, [1], [[0, 0]]), w.add(5, [1], [[0, 0]]))):  # time
        w = TrackWriter(tmp / "bad.bin", 10, 10)
        try:
            bad(w)
        except ValueError:
            pass
        else:
            raise AssertionError("an invalid frame was accepted")
        finally:
            w._file.close()


def test_config(tmp: Path) -> None:
    calib_path = tmp / "calibration.json"
    write_calibration(calib_path, EUROC_T_BS)
    calib = load_calibration(str(calib_path))
    assert (calib.width, calib.height) == (758, 572) and calib.imu_rate == 1000.0
    # the direction of the extrinsics: for EuRoC's T_BS the result must be the
    # matrix of LARVIO's own EuRoC configuration
    assert np.abs(calib.T_cam_imu - euroc_yaml_T_cam_imu()).max() < 1e-6
    assert np.abs(calib.T_cam_imu @ calib.T_imu_cam - np.eye(4)).max() < 1e-12

    out_yaml = tmp / "run" / "larvio_config.yaml"
    changes = write_larvio_config(
        str(ROOT / "config" / "lamaria_base.yaml"), calib, str(out_yaml), str(tmp / "run"),
        img_rate=20.0, imu_noise="datasheet", overrides=["pub_frequency=20", "noise_feature=0.012"],
    )
    assert len(changes) == 6
    text = out_yaml.read_text()
    assert text.startswith("%YAML:1.0\n") and text.count("%YAML") == 1
    assert f'output_dir: "{tmp / "run"}/"' in text
    for key in ("sw_size", "noise_gyro", "zupt_max_feature_dis", "aug_grid_rows", "feature_idp_dim",
                "static_duration", "max_track_len", "td", "imu_rate", "pub_frequency"):
        assert len(re.findall(rf"^{key}:", text, re.M)) == 1, key

    try:
        import cv2
    except ImportError:
        print("  configuration: OpenCV not installed, file not read back")
    else:
        fs = cv2.FileStorage(str(out_yaml), cv2.FILE_STORAGE_READ)
        assert fs.isOpened()
        assert fs.getNode("pub_frequency").real() == 20.0
        assert abs(fs.getNode("noise_feature").real() - 0.012) < 1e-15
        assert abs(fs.getNode("noise_acc").real() - 7.8448e-4) < 1e-15
        assert abs(fs.getNode("noise_gyro_bias").real() - 2.4437e-4) < 1e-15
        assert fs.getNode("imu_rate").real() == 1000.0 and fs.getNode("sw_size").real() == 20.0
        assert int(fs.getNode("if_ZUPT_valid").real()) == 1
        assert abs(fs.getNode("zupt_max_feature_dis").real() - 2e-3) < 1e-15
        assert fs.getNode("distortion_model").string() == "radtan"
        assert fs.getNode("output_dir").string().endswith("/")
        assert abs(fs.getNode("intrinsics").getNode("fx").real() - calib.fx) < 1e-12
        assert abs(fs.getNode("intrinsics").getNode("cy").real() - calib.cy) < 1e-12
        assert fs.getNode("distortion_coeffs").getNode("k1").real() == 0.0
        assert int(fs.getNode("resolution_width").real()) == 758
        T = fs.getNode("T_cam_imu").mat()
        assert T.shape == (4, 4) and np.abs(T - calib.T_cam_imu).max() < 1e-12
        fs.release()
        print("  configuration: read back with OpenCV's FileStorage")

    # LARVIO's own noise model is kept unless asked otherwise
    write_larvio_config(str(ROOT / "config" / "lamaria_base.yaml"), calib, str(out_yaml),
                        str(tmp / "run"), img_rate=20.0)
    assert re.search(r"^noise_gyro: 0.004$", out_yaml.read_text(), re.M)
    try:
        write_larvio_config(str(ROOT / "config" / "lamaria_base.yaml"), calib, str(out_yaml),
                            str(tmp / "run"), img_rate=20.0, overrides=["no_such_key=1"])
    except SystemExit:
        pass
    else:
        raise AssertionError("an unknown parameter was accepted")


def test_evaluation(tmp: Path) -> None:
    from scipy.spatial.transform import Rotation

    def motion(s):
        pos = np.stack([3.0 * np.cos(s), 3.0 * np.sin(s), 0.2 * np.sin(3.0 * s)], axis=1)
        rot = Rotation.from_euler(
            "zyx", np.stack([s + np.pi / 2, 0.1 * np.sin(s), 0.05 * s], axis=1))
        return pos, rot

    # ground truth: a walk with turns, 10 Hz, timestamps in ns
    n = 400
    t_ns = 1_000_000_000 + np.arange(n) * 100_000_000
    s = np.linspace(0.0, 6.0, n)
    pos, rot = motion(s)
    gt_path = tmp / "pose_gt.txt"
    with open(gt_path, "w") as f:
        f.write("# timestamp tx ty tz qx qy qz qw\n")
        for t, p, q in zip(t_ns, pos, rot.as_quat()):
            f.write(f"{t} {p[0]} {p[1]} {p[2]} {q[0]} {q[1]} {q[2]} {q[3]}\n")
    gt = load_trajectory(str(gt_path), "auto")
    assert len(gt) == n

    # estimate: the same motion in another world frame, sampled at other times
    R0 = Rotation.from_euler("zyx", [0.7, -0.2, 0.4])
    p0 = np.array([5.0, -2.0, 1.0])
    te = t_ns[:-1] + 37_000_000
    pe, re_ = motion(s[:-1] + 0.37 * (s[1] - s[0]))
    est = Trajectory(te, pe @ R0.as_matrix().T + p0, (R0 * re_).as_quat())
    result = evaluate(est, gt, align="se3")
    assert result.num_matched > n - 5
    # only the linear interpolation of a curved path is left
    assert result.metrics["ATE"]["rmse"] < 2e-3, result.metrics["ATE"]
    assert result.metrics["RTE"]["rmse"] < 2e-3

    # an estimate that is 10 % too large: found by the alignment with scale
    est_scaled = Trajectory(te, 1.1 * est.pos, est.quat)
    rigid = evaluate(est_scaled, gt, align="se3")
    sim = evaluate(est_scaled, gt, align="sim3")
    assert rigid.metrics["ATE"]["rmse"] > 0.1
    assert sim.metrics["ATE"]["rmse"] < 2e-3 and abs(sim.scale - 1.0 / 1.1) < 1e-3

    # poses of another sensor of the same rigid body
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("x", 1.2).as_matrix()
    T[:3, 3] = [0.02, -0.1, 0.07]
    Tinv = np.linalg.inv(T)
    R_e = Rotation.from_quat(est.quat).as_matrix()
    est_other = Trajectory(te, est.pos + R_e @ Tinv[:3, 3],
                           Rotation.from_matrix(R_e @ Tinv[:3, :3]).as_quat())
    wrong = evaluate(est_other, gt, align="se3")
    right = evaluate(est_other, gt, T_body_sensor=T, align="se3")
    assert right.metrics["APE_rotation"]["median"] < 0.5 < wrong.metrics["APE_rotation"]["median"]
    assert right.metrics["ATE"]["rmse"] < 2e-3


def main() -> int:
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_tracks(tmp)
        test_config(tmp)
        test_evaluation(tmp)
    print("front-end files: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
