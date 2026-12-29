#!/usr/bin/env python3
"""Checks of the parts that need neither the GPU nor Kimera (a few seconds):
the virtual rectified pair, the track file format, the Kimera parameter and
dataset files, and the trajectory evaluation.

    python scripts/self_test.py                       # synthetic Aria-like rig
    python scripts/self_test.py --calib <calibration.json>
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

KOSHA = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOSHA))

from kosha_kimera.calibration import Rig, load_rig  # noqa: E402
from kosha_kimera.evaluation import Trajectory, evaluate  # noqa: E402
from kosha_kimera.kimera_files import (  # noqa: E402
    kimera_command, read_trajectory, set_param, write_dataset, write_params)
from kosha_kimera.tracks_io import RECORD, pack_tracks, read_tracks  # noqa: E402
from kosha_kimera.virtual_rig import build_virtual_rig, describe, stereo_measurements  # noqa: E402


def aria_like_rig() -> Rig:
    """Extrinsics and intrinsics of a LaMAria calibration (R_01_easy)."""
    def pose(q, t):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(q).as_matrix()
        T[:3, 3] = t
        return T
    return Rig(
        K=[np.array([241.605, 241.605, 382.429, 286.530]),
           np.array([241.327, 241.327, 380.415, 284.052])],
        size=[(758, 572), (757, 569)],
        T_imu_cam=[pose([0.787197, 0.084078, -0.053619, 0.608586], [0.016783, -0.108929, 0.076056]),
                   pose([0.996992, 0.012669, -0.076416, 0.002640], [-0.002114, -0.000181, -0.006355])],
    )


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))
    return bool(ok)


def test_virtual_rig(rig: Rig) -> bool:
    ok = True
    rng = np.random.default_rng(0)
    for mode in ("stereo", "mono"):
        vr = build_virtual_rig(rig, mode, 62.0 if mode == "stereo" else 70.0)
        print("  " + describe(rig, vr))
        R = vr.T_imu_left[:3, :3]
        ok &= check(f"{mode}: rotation is orthonormal",
                    np.allclose(R.T @ R, np.eye(3), atol=1e-9) and np.linalg.det(R) > 0.999)
        b = R.T @ (vr.T_imu_right[:3, 3] - vr.T_imu_left[:3, 3])
        ok &= check(f"{mode}: right camera on the +x axis of the left one",
                    np.allclose(b, [vr.baseline, 0, 0], atol=1e-9), f"offset {np.round(b, 6)}")
        ok &= check(f"{mode}: principal point in the image centre",
                    np.allclose(vr.center, [(vr.size[0] - 1) / 2, (vr.size[1] - 1) / 2]))
        # every usable cam0 pixel lands inside the virtual image
        w, h = rig.size[0]
        u, v = np.meshgrid(np.linspace(0, w - 1, 60), np.linspace(0, h - 1, 60))
        px = np.stack([u.ravel(), v.ravel()], axis=1)
        out, good = vr.to_virtual(0, px)
        inside = ((out[good] >= 0) & (out[good] <= np.array(vr.size) - 1)).all()
        ok &= check(f"{mode}: usable cam0 pixels are inside the virtual image", inside,
                    f"{100 * good.mean():.0f} % of cam0 usable")
        if mode == "mono":
            shift = out[good] - px[good]
            ok &= check("mono: virtual pixel = cam0 pixel + constant",
                        np.allclose(shift, shift[0], atol=1e-6))
            continue

        # 3D points seen by both cameras: same row, disparity = f * b / z
        T_i_l = vr.T_imu_left
        pts_l = np.stack([rng.uniform(-3, 3, 20000), rng.uniform(-3, 3, 20000),
                          rng.uniform(0.4, 9.0, 20000)], axis=1)
        pts_i = pts_l @ T_i_l[:3, :3].T + T_i_l[:3, 3]
        seen, pix = [], []
        for cam in (0, 1):
            T = np.linalg.inv(rig.T_imu_cam[cam])
            pc = pts_i @ T[:3, :3].T + T[:3, 3]
            p, valid = rig.project(cam, pc)
            wc, hc = rig.size[cam]
            seen.append(valid & (p[:, 0] >= 0) & (p[:, 0] <= wc - 1) & (p[:, 1] >= 0) & (p[:, 1] <= hc - 1))
            pix.append(p)
        both = seen[0] & seen[1]
        ok &= check("stereo: the cameras share a part of the view", both.sum() > 50,
                    f"{both.sum()} of {len(both)} test points")
        if both.sum() == 0:
            continue
        p0, p1, z = pix[0][both], pix[1][both], pts_l[both, 2]
        left, ok0 = vr.to_virtual(0, p0)
        right, ok1 = vr.to_virtual(1, p1)
        m = ok0 & ok1
        rows = np.abs(left[m, 1] - right[m, 1]).max()
        disp = left[m, 0] - right[m, 0]
        ok &= check("stereo: matches lie on the same row", rows < 1e-6, f"max {rows:.2e} px")
        ok &= check("stereo: disparity = focal * baseline / depth",
                    np.allclose(disp, vr.focal * vr.baseline / z[m], rtol=1e-9, atol=1e-7))
        expect = left[m] - np.stack([pts_l[both][m, 0], pts_l[both][m, 1]], axis=1) / z[m, None] * vr.focal
        ok &= check("stereo: left pixel = focal * (x/z, y/z) + centre",
                    np.allclose(expect, np.array(vr.center), atol=1e-6))
        _, good, depth = stereo_measurements(vr, p0, p1, 1.5, 0.3, 10.0)
        want = m & (z >= 0.3) & (z <= 10.0)
        ok &= check("stereo: stereo_measurements keeps exactly the valid matches",
                    np.array_equal(good, want) and np.allclose(depth[good], z[good], rtol=1e-6))
        # epipolar test of the front end: b0^T E b1 = 0 with E = [t]x R of T_cam0_cam1
        T01 = rig.T_cam0_cam1
        t = T01[:3, 3] / np.linalg.norm(T01[:3, 3])
        E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ T01[:3, :3]
        b0 = rig.unproject(0, p0)[0]
        b1 = rig.unproject(1, p1)[0]
        b0 /= np.linalg.norm(b0, axis=1, keepdims=True)
        b1 /= np.linalg.norm(b1, axis=1, keepdims=True)
        err = np.abs(np.einsum("ni,ij,nj->n", b0, E, b1)).max()
        ok &= check("stereo: epipolar residual of true matches is zero", err < 1e-9, f"{err:.1e}")
        # a wrong match (other row) is rejected
        wrong = p1 + np.array([0.0, 25.0])
        _, good_wrong, _ = stereo_measurements(vr, p0, wrong, 1.5, 0.3, 10.0)
        ok &= check("stereo: shifted matches are rejected", good_wrong.mean() < 0.05,
                    f"{100 * good_wrong.mean():.1f} % kept")
    return ok


def test_tracks() -> bool:
    ids = np.array([5, 9, 12])
    left = np.array([[10.5, 20.25], [300.0, 40.0], [7.0, 8.0]])
    data = np.concatenate([pack_tracks(ids, left, cam=0), pack_tracks(ids[:2], left[:2] - [3, 0], cam=1)])
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "1.bin"
        path.write_bytes(data.astype(RECORD).tobytes())
        back = read_tracks(path)
    ok = check("track file: 16 bytes per record", RECORD.itemsize == 16)
    ok &= check("track file: round trip", len(back) == 5 and list(back["cam"]) == [0, 0, 0, 1, 1]
                and np.allclose(back["x"][:3], left[:, 0]) and list(back["id"][3:]) == [5, 9])
    return ok


def test_kimera_files(rig: Rig) -> bool:
    ok = True
    template = KOSHA.parent / "params" / "Euroc"
    vr = build_virtual_rig(rig, "stereo", 62.0)
    noise = {"update_rate": 1000.0, "gyroscope_noise_density": 2.82e-4, "gyroscope_random_walk": 1e-4,
             "accelerometer_noise_density": 1.6e-2, "accelerometer_random_walk": 1e-3}
    text = set_param("a: 1 # note\nbb: [1, 2]\n", "a", 2.5)
    ok &= check("set_param keeps comments", text == "a: 2.5 # note\nbb: [1, 2]\n", repr(text))
    with tempfile.TemporaryDirectory() as d:
        changed = write_params(str(Path(d) / "params"), str(template), vr, noise, 10.0,
                               frontend_set={"maxFeatureAge": "30"})
        names = sorted(p.name for p in (Path(d) / "params").iterdir())
        ok &= check("parameter folder is complete", names == sorted(
            ["BackendParams.yaml", "DisplayParams.yaml", "FrontendParams.yaml", "ImuParams.yaml",
             "LcdParams.yaml", "LeftCameraParams.yaml", "PipelineParams.yaml",
             "RightCameraParams.yaml"]), str(names))
        left = (Path(d) / "params" / "LeftCameraParams.yaml").read_text()
        ok &= check("camera file starts with the OpenCV YAML header", left.startswith("%YAML:1.0\n"))
        front = (Path(d) / "params" / "FrontendParams.yaml").read_text()
        ok &= check("front-end overrides are written", "maxFeatureAge: 30" in front
                    and "minPointDist: 0.3" in front and changed["BackendParams.yaml"]["autoInitialize"] == 1)
        try:
            import cv2
            fs = cv2.FileStorage(str(Path(d) / "params" / "LeftCameraParams.yaml"), cv2.FILE_STORAGE_READ)
            T = np.array([fs.getNode("T_BS").getNode("data").at(i).real() for i in range(16)]).reshape(4, 4)
            res = [int(fs.getNode("resolution").at(i).real()) for i in range(2)]
            ok &= check("OpenCV reads the camera file", np.allclose(T, vr.T_imu_left, atol=1e-12)
                        and tuple(res) == tuple(vr.size) and fs.getNode("camera_model").string() == "pinhole")
            for name in ("FrontendParams.yaml", "BackendParams.yaml", "ImuParams.yaml", "PipelineParams.yaml"):
                fs = cv2.FileStorage(str(Path(d) / "params" / name), cv2.FILE_STORAGE_READ)
                ok &= check(f"OpenCV reads {name}", fs.isOpened())
        except ImportError:
            print("  (cv2 not installed: YAML parsing by OpenCV not checked)")

        # dataset folder: links, IMU and ground-truth files
        images = Path(d) / "images"
        images.mkdir()
        stamps = np.array([1_000_000_000, 1_100_000_000, 1_200_000_000], dtype=np.int64)
        paths = []
        for t in stamps:
            pair = (images / f"a{t}.png", images / f"b{t}.png")
            for p in pair:
                p.write_bytes(b"x")
            paths.append(pair)
        imu_t = np.arange(0, 3_000_000_000, 1_000_000, dtype=np.int64)
        gyro = np.full((len(imu_t), 3), 0.01)
        accel = np.tile([0.0, 0.0, 9.81], (len(imu_t), 1))
        root = Path(write_dataset(str(Path(d) / "ds"), stamps, paths, imu_t, gyro, accel)) / "mav0"
        link = root / "cam1" / "data" / "1100000000.png"
        ok &= check("dataset: image links", link.is_symlink() and link.read_bytes() == b"x")
        rows = (root / "cam0" / "data.csv").read_text().splitlines()
        ok &= check("dataset: image list", rows[0].startswith("#") and rows[1] == "1000000000,1000000000.png"
                    and len(rows) == 4)
        imu_rows = (root / "imu0" / "data.csv").read_text().splitlines()
        first = imu_rows[1].split(",")
        ok &= check("dataset: IMU rows are timestamp, gyro, accel",
                    len(first) == 7 and first[0] == "0" and float(first[1]) == 0.01 and float(first[6]) == 9.81,
                    imu_rows[1])
        gt_rows = (root / "state_groundtruth_estimate0" / "data.csv").read_text().splitlines()
        ok &= check("dataset: ground-truth rows have 17 columns",
                    len(gt_rows) == 3 and all(len(r.split(",")) == 17 for r in gt_rows[1:]))

        # trajectory log of Kimera
        logs = Path(d) / "logs"
        logs.mkdir()
        (logs / "traj_vio.csv").write_text(
            "#timestamp,x,y,z,qw,qx,qy,qz,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz\n"
            "100,1,2,3,0.5,0.5,0.5,0.5,0,0,0,0,0,0,0,0,0\n"
            "200,2,2,3,1,0,0,0,0.1,0,0,0,0,0,0,0,0\n")
        t, p, q, v = read_trajectory(str(logs))
        ok &= check("Kimera trajectory log is read (quaternion wxyz -> xyzw)",
                    list(t) == [100, 200] and np.allclose(p[1], [2, 2, 3])
                    and np.allclose(q[1], [0, 0, 0, 1]) and v.shape == (2, 16))
    cmd = kimera_command("bin", "ds", "params", "tracks", "logs", 100, str(template / "flags"))
    ok &= check("Kimera command line", "--external_tracks_dir=tracks" in cmd and "--final_k=100" in cmd
                and "--mono_ransac_magsac=true" in cmd
                and (template / "flags" / "VioBackend.flags").is_file())
    return ok


def test_evaluation() -> bool:
    rng = np.random.default_rng(1)
    n = 400
    t = (np.arange(n) * 50_000_000).astype(np.int64)
    s = np.linspace(0, 6, n)
    pos = np.stack([np.cos(s) * 3, np.sin(s) * 3, 0.2 * s], axis=1)
    rot = Rotation.from_euler("zyx", np.stack([s, 0.1 * np.sin(s), 0.05 * s], axis=1))
    gt = Trajectory(t, pos, rot.as_quat())
    # the estimate: the same motion in another world frame, at every 4th time
    Rw = Rotation.from_euler("zyx", [0.7, 0.0, 0.0])
    tw = np.array([4.0, -2.0, 1.0])
    k = np.arange(0, n, 4)
    est = Trajectory(t[k], Rw.apply(pos[k]) + tw + rng.normal(0, 1e-4, (len(k), 3)), (Rw * rot[k]).as_quat())
    r = evaluate(est, gt, align="se3", max_gap_ns=1_000_000_000, delta_s=1.0)
    ate, rot_err = r.metrics["ATE"]["rmse"], r.metrics["APE_rotation"]["rmse"]
    return check("evaluation: a rigidly moved copy of the ground truth has (almost) no error",
                 ate < 0.01 and rot_err < 1.0, f"ATE {ate:.4f} m, rotation {rot_err:.3f} deg")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calib", default=None, help="LaMAria or Basalt calibration JSON")
    args = p.parse_args()
    rig = load_rig(args.calib) if args.calib else aria_like_rig()
    print("rig: " + (args.calib or "values of a LaMAria calibration"))
    results = []
    for title, fn in (("virtual stereo pair", lambda: test_virtual_rig(rig)),
                      ("track files", test_tracks),
                      ("Kimera files", lambda: test_kimera_files(rig)),
                      ("evaluation", test_evaluation)):
        print(title)
        results.append(fn())
    if not all(results):
        raise SystemExit("SELF TEST FAILED")
    print("SELF TEST PASSED")


if __name__ == "__main__":
    main()
