#!/usr/bin/env python3
"""Test of the GTSAM back end on a simulated sequence (CPU, no dataset, no GPU,
no DSO): a rig with the LaMAria extrinsics moves on a loop through a room.

    python tests/test_backend_synthetic.py

It checks the conventions that are easy to get wrong and impossible to see in
the code: the sign of gravity, the IMU preintegration, the camera poses in the
body, the triangulation from the stereo head, the conversion of DSO's
scale-free relative poses, and the pose graph with a loop closure.

Simulated, exactly as the pipeline delivers them:
  * IMU at 1000 Hz with constant biases and noise;
  * per frame (20 Hz) the pixels of the visible landmarks in cam0, and in cam1
    for those that both cameras see, with 0.5 px noise;
  * relative poses of keyframe pairs in an unknown unit (as DSO gives them);
  * one loop closure between the start and the end of the loop.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kosha_dso.backend import BackendConfig, GtsamBackend  # noqa: E402
from kosha_dso.calibration import CameraRig, ImuNoise  # noqa: E402
from kosha_dso.evaluation import umeyama  # noqa: E402

GRAVITY = np.array([0.0, 0.0, -9.81])
DSO_UNIT = 3.7  # DSO units per metre (unknown to the back end)


def lamaria_rig() -> CameraRig:
    """Extrinsics and intrinsics of a LaMAria training sequence."""
    def pose(q, t):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(q).as_matrix()
        T[:3, 3] = t
        return T

    T0 = pose([0.7871966367, 0.0840778181, -0.0536192739, 0.6085863530],
              [0.0167829693, -0.1089292184, 0.0760558399])
    T1 = pose([0.9969920182, 0.0126690533, -0.0764162236, 0.0026403700],
              [-0.0021144840, -0.0001812898, -0.0063552452])
    return CameraRig(
        [T0, T1],
        [np.array([241.6049, 241.6049, 382.4294, 286.5298]),
         np.array([241.3273, 241.3273, 380.4149, 284.0520])],
        [(758, 572), (757, 569)])


def trajectory(t: np.ndarray):
    """Position (N,3) and rotation R_w_b (N,3,3) of the body: a loop of 3 m
    radius walked in about 15.7 s, with the head turning and nodding."""
    w = 0.4
    p = np.stack([3.0 * np.cos(w * t), 3.0 * np.sin(w * t),
                  1.6 + 0.15 * np.sin(2.0 * w * t)], axis=1)
    yaw = w * t + np.pi / 2 + 0.3 * np.sin(0.9 * t)
    pitch = 0.15 * np.sin(0.7 * t)
    roll = 0.10 * np.sin(1.1 * t + 0.5)
    # the IMU of the glasses is not aligned with the direction of travel
    R0 = Rotation.from_euler("xyz", [0.4, -0.3, 1.1]).as_matrix()
    R = Rotation.from_euler("ZYX", np.stack([yaw, pitch, roll], axis=1)).as_matrix() @ R0
    return p, R


def simulate_imu(duration: float, rate: float, rng, bias_a, bias_g, noise: ImuNoise):
    dt = 1.0 / rate
    t = np.arange(0.0, duration, dt)
    tm = t + 0.5 * dt  # a sample holds for one period: take its middle
    h = 1e-4
    p0, R0 = trajectory(tm - h)
    p1, R1 = trajectory(tm)
    p2, R2 = trajectory(tm + h)
    acc_w = (p0 - 2.0 * p1 + p2) / (h * h)
    # body rate from R1^T (R2 - R0) / 2h
    dR = np.einsum("nji,njk->nik", R1, (R2 - R0)) / (2.0 * h)
    gyro = np.stack([dR[:, 2, 1], dR[:, 0, 2], dR[:, 1, 0]], axis=1)
    accel = np.einsum("nji,nj->ni", R1, acc_w - GRAVITY)
    accel += bias_a + rng.normal(0.0, noise.accel_noise_density * np.sqrt(rate), accel.shape)
    gyro += bias_g + rng.normal(0.0, noise.gyro_noise_density * np.sqrt(rate), gyro.shape)
    return np.round(t * 1e9).astype(np.int64), accel, gyro


def room_points(n: int, rng) -> np.ndarray:
    """Points on the walls, floor and ceiling of a 14 x 14 x 5 m room."""
    pts = rng.uniform([-7, -7, -0.5], [7, 7, 4.5], (n, 3))
    face = rng.integers(0, 6, n)
    for axis, (lo, hi) in enumerate(((-7, 7), (-7, 7), (-0.5, 4.5))):
        pts[face == 2 * axis, axis] = lo
        pts[face == 2 * axis + 1, axis] = hi
    return pts


def observe(rig: CameraRig, T_w_b, points, rng, px_noise: float):
    """Per camera: ids and pixels of the visible points."""
    out_ids, out_px = [], []
    for c in range(2):
        T_c_w = np.linalg.inv(T_w_b @ rig.T_i_c(c))
        p_c = points @ T_c_w[:3, :3].T + T_c_w[:3, 3]
        px, valid = rig.project(c, p_c)
        w, h = rig.resolution(c)
        vis = (valid & (p_c[:, 2] > 0.3) & (px[:, 0] > 5) & (px[:, 0] < w - 5)
               & (px[:, 1] > 5) & (px[:, 1] < h - 5))
        ids = np.nonzero(vis)[0]
        out_ids.append(ids)
        out_px.append(px[ids] + rng.normal(0.0, px_noise, (len(ids), 2)))
    # cam1 holds the stereo matches of cam0 tracks only
    both = np.isin(out_ids[1], out_ids[0])
    out_ids[1], out_px[1] = out_ids[1][both], out_px[1][both]
    return out_ids, out_px


def ate(est_T: np.ndarray, gt_p: np.ndarray):
    scale, R, t = umeyama(est_T[:, :3, 3], gt_p, with_scale=False)
    err = np.linalg.norm(est_T[:, :3, 3] @ R.T + t - gt_p, axis=1)
    return float(np.sqrt(np.mean(err ** 2))), float(err.max())


def run(use_dso: bool, use_loop: bool, seed: int = 0, verbose: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    rig = lamaria_rig()
    noise = ImuNoise(1.6e-2, 2.82e-4, 1.0e-3, 1.0e-4, 1000.0)
    bias_a = np.array([0.08, -0.05, 0.03])
    bias_g = np.array([0.004, -0.003, 0.002])
    duration = 18.0
    imu_t, accel, gyro = simulate_imu(duration, 1000.0, rng, bias_a, bias_g, noise)
    points = room_points(1500, rng)

    backend = GtsamBackend(rig, noise, BackendConfig(use_dso=use_dso))
    backend.set_imu(imu_t, accel, gyro)

    frame_t = np.arange(0.2, duration - 0.2, 0.05)
    gt_p, gt_R = trajectory(frame_t)
    kf_frames = []
    T_c_b = np.linalg.inv(rig.T_i_c(0))

    def gt_pose(i):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = gt_R[i], gt_p[i]
        return T

    for i, t in enumerate(frame_t):
        ids, px = observe(rig, gt_pose(i), points, rng, 0.5)
        is_kf = i % 4 == 0
        backend.add_frame(int(round(t * 1e9)), i, ids, px, is_kf)
        if is_kf:
            kf_frames.append(i)
            # DSO hands over the relative pose of a keyframe pair once the older
            # one leaves its window, here six keyframes later
            if use_dso and len(kf_frames) >= 7:
                a, b = kf_frames[-7], kf_frames[-6]
                T = T_c_b @ np.linalg.inv(gt_pose(a)) @ gt_pose(b) @ rig.T_i_c(0)
                T[:3, 3] *= DSO_UNIT
                T[:3, 3] += rng.normal(0.0, 0.002 * DSO_UNIT, 3)
                backend.add_dso_edge(a, b, T, epoch=0)

    if use_loop:
        # the loop is closed after one round (2 pi / 0.4 = 15.7 s)
        a = 4  # keyframe at frame 4, t = 0.4 s
        t_b = frame_t[a] + 2.0 * np.pi / 0.4
        b = int(np.argmin(np.abs(frame_t - t_b)) // 4 * 4)
        T = np.linalg.inv(gt_pose(a)) @ gt_pose(b)
        backend.add_loop(backend.kf_index_of_frame(a), backend.kf_index_of_frame(b), T, 50)
    backend.finish()

    _, onl_T = backend.online_trajectory()
    _, fin_T = backend.final_trajectory()
    last = backend.keyframes[-1]
    res = {
        "online_rmse": ate(onl_T, gt_p)[0], "online_max": ate(onl_T, gt_p)[1],
        "final_rmse": ate(fin_T, gt_p)[0], "final_max": ate(fin_T, gt_p)[1],
        "bias_a_err": float(np.linalg.norm(np.asarray(last.bias.accelerometer()) - bias_a)),
        "bias_g_err": float(np.linalg.norm(np.asarray(last.bias.gyroscope()) - bias_g)),
        "dso_scale": backend.dso_scale, "stats": dict(backend.stats),
    }
    # gravity: the estimated world must have z up, like the simulated one
    R_est = np.stack([f[:3, :3] for f in fin_T])
    up_err = np.degrees(np.arccos(np.clip(
        np.einsum("nij,nij->n", R_est[:, 2:3, :], gt_R[:, 2:3, :]), -1.0, 1.0)))
    res["tilt_deg"] = float(np.median(up_err))
    if verbose:
        s = res["stats"]
        print(f"  ATE online {res['online_rmse']:.3f} m (max {res['online_max']:.3f}), "
              f"final {res['final_rmse']:.3f} m (max {res['final_max']:.3f}), "
              f"tilt {res['tilt_deg']:.2f} deg")
        print(f"  bias error: accelerometer {res['bias_a_err']:.3f} m/s^2, "
              f"gyroscope {res['bias_g_err']:.4f} rad/s")
        print(f"  keyframes {s['keyframes']}, landmarks stereo {s['landmarks_stereo']} / "
              f"over time {s['landmarks_mono']}, failed optimizations "
              f"{s['optimizations_failed']}, discarded {s['results_discarded']}")
        if use_dso:
            print(f"  DSO edges {s['dso_edges']} (dropped {s['dso_edges_dropped']}), "
                  f"metres per DSO unit {res['dso_scale']:.4f} (true {1.0 / DSO_UNIT:.4f})")
    return res


def main() -> int:
    ok = True

    def check(cond: bool, text: str) -> None:
        nonlocal ok
        print(("  ok    " if cond else "  FAIL  ") + text)
        ok = ok and cond

    print("1. IMU + landmarks (stereo head and over time)")
    r = run(use_dso=False, use_loop=False)
    check(r["stats"]["optimizations_failed"] == 0, "no optimization failed")
    check(r["stats"]["landmarks_stereo"] > 100, "landmarks were triangulated from the stereo head")
    check(r["online_rmse"] < 0.10, "online trajectory within 10 cm (rmse)")
    check(r["tilt_deg"] < 1.0, "gravity direction within 1 degree")
    check(r["bias_g_err"] < 0.002, "gyroscope bias found")

    print("2. + relative poses in DSO's unit")
    r = run(use_dso=True, use_loop=False)
    check(r["stats"]["dso_edges"] - r["stats"]["dso_edges_dropped"] > 20, "DSO edges were used")
    check(abs(r["dso_scale"] * DSO_UNIT - 1.0) < 0.05, "DSO's unit found within 5 %")
    check(r["online_rmse"] < 0.10, "online trajectory within 10 cm (rmse)")

    print("3. + a loop closure in the pose graph")
    r = run(use_dso=True, use_loop=True)
    check(r["stats"]["loops"] == 1, "the loop closure was taken")
    check(r["final_rmse"] < 0.10, "final trajectory within 10 cm (rmse)")

    print("\nSYNTHETIC BACK-END TEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
