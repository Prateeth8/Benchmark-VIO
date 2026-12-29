"""CPU-only check of the GTSAM back end on synthetic data (no images, no GPU):

    python -m pytest tests -q          or          python tests/test_backend_synthetic.py
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kosha_ldso.backend import BackendConfig, VioBackend  # noqa: E402
from kosha_ldso.evaluation import umeyama  # noqa: E402
from kosha_ldso.imu import attitude_from_accel  # noqa: E402
from sim import Simulation  # noqa: E402


def run_backend(sim, kf_step=2, cfg=None, verbose=False):
    backend = VioBackend(sim.rig, cfg or BackendConfig())
    t_ns = sim.frame_t_ns
    acc, _ = sim.imu.mean_accel(int(t_ns[0]))
    state = backend.initialize(int(t_ns[0]), attitude_from_accel(acc), sim.observe(0))
    pim = backend.make_pim(state)
    kf_frames, infos = [0], []
    last = int(t_ns[0])
    for i in range(1, len(t_ns)):
        obs = sim.observe(i)
        sim.imu.integrate_into(pim, last, int(t_ns[i]))
        last = int(t_ns[i])
        if i % kf_step:
            continue
        state, info = backend.add_keyframe(int(t_ns[i]), pim, obs)
        pim = backend.make_pim(state)
        kf_frames.append(i)
        infos.append(info)
        if verbose and len(kf_frames) % 50 == 0:
            err = np.linalg.norm(state.T_w_b[:3, 3] - sim.gt_pos[i] + sim.gt_pos[0])
            print(f"kf {len(kf_frames):4d} lm {info.active_landmarks:4d} new {info.new_landmarks:3d} "
                  f"obs {info.observations:4d} gated {info.gated:2d} out {info.outliers:2d} "
                  f"{info.ms:6.1f} ms  drift {err:.3f} m")
    est = np.array([backend.states[k].T_w_b[:3, 3] for k in range(len(kf_frames))])
    return backend, np.array(kf_frames), est, infos


def ate(est, gt):
    s, R, t = umeyama(est, gt, with_scale=False)
    return float(np.sqrt(np.mean(np.sum((est @ R.T + t - gt) ** 2, axis=1))))


def test_backend_tracks_synthetic_walk():
    sim = Simulation(duration_s=30.0)
    backend, kf, est, infos = run_backend(sim)
    err = ate(est, sim.gt_pos[kf])
    length = np.linalg.norm(np.diff(sim.gt_pos[kf], axis=0), axis=1).sum()
    assert backend.num_resets == 0
    assert backend.total_stereo_landmarks > 100
    assert err < 0.01 * length + 0.05, f"ATE {err:.3f} m over {length:.1f} m"
    k = len(kf) - 1
    assert np.abs(backend.states[k].bias_gyro - sim.bias_gyro).max() < 2e-3
    assert np.abs(backend.states[k].bias_acc - sim.bias_acc).max() < 0.05


def test_backend_survives_a_failed_update():
    """A failed optimization (e.g. an indeterminate system) must not end the
    run: the window restarts from the last good state and tracking goes on."""
    sim = Simulation(duration_s=16.0)
    backend = VioBackend(sim.rig, BackendConfig())
    t_ns = sim.frame_t_ns
    acc, _ = sim.imu.mean_accel(int(t_ns[0]))
    state = backend.initialize(int(t_ns[0]), attitude_from_accel(acc), sim.observe(0))
    pim = backend.make_pim(state)
    kf_frames, last = [0], int(t_ns[0])

    class Broken:
        def update(self, *args):
            raise RuntimeError("Indeterminant linear system detected")

    for i in range(1, len(t_ns)):
        obs = sim.observe(i)
        sim.imu.integrate_into(pim, last, int(t_ns[i]))
        last = int(t_ns[i])
        if i % 2:
            continue
        if len(kf_frames) == 60:
            backend.smoother = Broken()
        state, info = backend.add_keyframe(int(t_ns[i]), pim, obs)
        assert info.reset == (len(kf_frames) == 60)
        pim = backend.make_pim(state)
        kf_frames.append(i)
    assert backend.num_resets == 1
    assert len(backend.landmarks) > 30  # landmarks were triangulated again
    est = np.array([backend.states[k].T_w_b[:3, 3] for k in range(len(kf_frames))])
    assert ate(est, sim.gt_pos[kf_frames]) < 0.05


if __name__ == "__main__":
    sim = Simulation(duration_s=float(sys.argv[1]) if len(sys.argv) > 1 else 40.0)
    t0 = time.perf_counter()
    backend, kf, est, infos = run_backend(sim, verbose=True)
    dt = time.perf_counter() - t0
    length = np.linalg.norm(np.diff(sim.gt_pos[kf], axis=0), axis=1).sum()
    print(f"{len(kf)} keyframes in {dt:.1f} s ({1000 * dt / len(kf):.1f} ms each), "
          f"path {length:.1f} m, ATE {ate(est, sim.gt_pos[kf]):.4f} m, resets {backend.num_resets}, "
          f"landmarks {backend.total_landmarks} ({backend.total_stereo_landmarks} stereo)")
    k = len(kf) - 1
    print("gyro bias", np.round(backend.states[k].bias_gyro, 4), "true", sim.bias_gyro)
    print("acc bias ", np.round(backend.states[k].bias_acc, 4), "true", sim.bias_acc)
