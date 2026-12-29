"""CPU-only checks of the estimator (keyframes, smoother, loop closure, pose
graph) on synthetic tracks:

    python -m pytest tests -q
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kosha_ldso.estimator import Estimator  # noqa: E402
from kosha_ldso.evaluation import Trajectory, evaluate  # noqa: E402
from kosha_ldso.loop_closure import LoopConfig  # noqa: E402
from kosha_ldso.pose_graph import Loop, PoseGraph  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from sim import Simulation  # noqa: E402


def run(sim, loops=True, **kwargs):
    est = Estimator(sim.rig, sim.imu, match_fn=sim.match if loops else None, **kwargs)
    for i, t in enumerate(sim.frame_t_ns):
        est.add_frame(int(t), sim.observe(i), sim.features)
    est.finish()
    return est


def ground_truth(sim):
    return Trajectory(sim.frame_t_ns, sim.gt_pos, Rotation.from_matrix(sim.gt_rot).as_quat())


def test_every_frame_gets_a_pose_and_matches_ground_truth():
    sim = Simulation(duration_s=20.0)
    est = run(sim, loops=False)
    t, p, q = est.trajectory()
    assert len(t) == len(sim.frame_t_ns)
    assert 0.2 * len(t) < len(est.kf_frames) <= 0.5 * len(t) + 1
    result = evaluate(Trajectory(t, p, q), ground_truth(sim))
    assert result.metrics["ATE"]["rmse"] < 0.05
    assert result.metrics["APE_rotation"]["rmse"] < 1.0
    assert result.metrics["RTE"]["rmse"] < 0.03


def test_loops_are_found_on_the_second_lap():
    sim = Simulation(duration_s=50.0, laps=2.0)
    est = run(sim, loop_cfg=LoopConfig(min_time_gap_s=8.0))
    loops = est.graph.loops
    assert len(loops) >= 3
    # the measured relative poses agree with the ground truth
    for loop in loops:
        fj, fi = est.kf_frames[loop.old], est.kf_frames[loop.new]
        truth = np.linalg.inv(sim.pose(fj)) @ sim.pose(fi)
        delta = np.linalg.inv(truth) @ loop.T_old_new
        assert np.linalg.norm(delta[:3, 3]) < 0.10
        assert np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude()) < 1.5
    gt = ground_truth(sim)
    closed = evaluate(Trajectory(*est.trajectory(True)), gt).metrics["ATE"]["rmse"]
    open_ = evaluate(Trajectory(*est.trajectory(False)), gt).metrics["ATE"]["rmse"]
    assert closed < open_ + 0.02


def test_pose_graph_removes_drift():
    """Odometry with heading and scale drift, five exact loops and a wrong
    one: the pose graph must drop the wrong loop and pull the trajectory back
    without touching roll and pitch."""
    sim = Simulation(duration_s=40.0, laps=2.0)
    frames = np.arange(0, len(sim.frame_t_ns), 4)
    truth = [sim.pose(i) for i in frames]
    graph = PoseGraph()
    drifted = [truth[0]]
    for k in range(1, len(truth)):
        # heading drifts by 0.002 rad per keyframe (about the vertical, so
        # gravity is kept) and every step is 2 % too long
        Rz = Rotation.from_rotvec([0.0, 0.0, 0.002 * k]).as_matrix()
        T = np.eye(4)
        T[:3, :3] = Rz @ truth[k][:3, :3]
        T[:3, 3] = drifted[-1][:3, 3] + 1.02 * Rz @ (truth[k][:3, 3] - truth[k - 1][:3, 3])
        drifted.append(T)
    for k, T in enumerate(drifted):
        graph.set_vio_pose(k, T)
    n = len(truth)
    before = np.linalg.norm(graph.positions() - np.array([T[:3, 3] for T in truth]), axis=1).max()
    pairs = ((5, n // 2 + 5), (n // 2 - 10, n - 10), (20, n - 1), (40, n // 2 + 40),
             (60, n // 2 + 62))
    for old, new in pairs:
        graph.loops.append(Loop(old, new, np.linalg.inv(truth[old]) @ truth[new]))
    wrong = np.linalg.inv(truth[30]) @ truth[150]
    wrong[:3, 3] += [1.5, -1.0, 0.2]
    graph.loops.append(Loop(30, 150, wrong))
    graph.optimize()
    after = np.linalg.norm(graph.positions() - np.array([T[:3, 3] for T in truth]), axis=1).max()
    assert [loop.rejected for loop in graph.loops] == [False] * len(pairs) + [True]
    assert before > 0.5 and after < 0.35 * before
    tilt = max(np.degrees(np.arccos(np.clip(graph.pose(k)[2, :3] @ truth[k][2, :3], -1, 1)))
               for k in range(n))
    assert tilt < 0.5


if __name__ == "__main__":
    import time

    sim = Simulation(duration_s=50.0, laps=2.0)
    t0 = time.perf_counter()
    est = run(sim, loop_cfg=LoopConfig(min_time_gap_s=8.0))
    print(f"{len(est.frame_t)} frames, {len(est.kf_frames)} keyframes in {time.perf_counter() - t0:.1f} s")
    gt = ground_truth(sim)
    for name, corrected in (("smoother", False), ("loop-closed", True)):
        r = evaluate(Trajectory(*est.trajectory(corrected)), gt)
        print(name, {k: round(v["rmse"], 4) for k, v in r.metrics.items()})
    print("attempts", len(est.closer.attempts), "loops", len(est.graph.loops),
          "optimizations", est.graph.num_optimizations)
    for a in est.closer.attempts[:8]:
        print(vars(a))
