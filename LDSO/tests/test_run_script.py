"""CPU-only check of run_ldso.py from the data folder to metrics.csv. The
networks are replaced by the synthetic tracks of sim.py; everything else
(calibration and data readers, estimator, evaluation, output files) is the
real code."""

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sim import Simulation  # noqa: E402


def write_sequence(sim, folder: Path) -> None:
    """The simulation as a LaMAria ASL folder (blank images)."""
    rig = sim.rig
    calib = {}
    for c in range(2):
        q = Rotation.from_matrix(rig.T_b_c[c][:3, :3]).as_quat()
        calib[f"cam{c}"] = {
            "model": "PINHOLE", "params": list(rig.K[c]),
            "resolution": {"width": rig.size[c][0], "height": rig.size[c][1]},
            "T_b_s": {"qvec": q.tolist(), "tvec": rig.T_b_c[c][:3, 3].tolist()}}
    calib["imu0"] = {"acc_noise_density": 8e-4, "gyro_noise_density": 1.7e-4,
                     "acc_bias_random_walk_sigma": 6e-3, "gyro_bias_random_walk_sigma": 2e-4,
                     "imu_rate": 1000, "T_b_s": {"qvec": [0, 0, 0, 1], "tvec": [0, 0, 0]}}
    (folder / "calibration.json").write_text(json.dumps(calib))
    for c in range(2):
        data = folder / f"cam{c}" / "data"
        data.mkdir(parents=True)
        blank = np.zeros((rig.size[c][1], rig.size[c][0]), dtype=np.uint8)
        with open(folder / f"cam{c}" / "data.csv", "w") as f:
            f.write("#timestamp [ns],filename\n")
            for t in sim.frame_t_ns:
                f.write(f"{t},{t}.png\n")
                cv2.imwrite(str(data / f"{t}.png"), blank)
    (folder / "imu0").mkdir()
    with open(folder / "imu0" / "data.csv", "w") as f:
        f.write("#timestamp [ns],w_x,w_y,w_z,a_x,a_y,a_z\n")
        for t, g, a in zip(sim.imu.t_ns, sim.imu.gyro, sim.imu.accel):
            f.write(f"{t}," + ",".join(f"{v:.9f}" for v in (*g, *a)) + "\n")
    (folder / "gt").mkdir()
    # ground truth in another world frame, poses of the IMU
    R0 = Rotation.from_euler("z", 0.7).as_matrix()
    with open(folder / "gt" / "pose_gt.txt", "w") as f:
        f.write("# timestamp tx ty tz qx qy qz qw\n")
        for t, p, R in zip(sim.frame_t_ns, sim.gt_pos, sim.gt_rot):
            q = Rotation.from_matrix(R0 @ R).as_quat()
            f.write(f"{t} " + " ".join(f"{v:.9f}" for v in (*(R0 @ p + [5, 2, 1]), *q)) + "\n")


def fake_pipeline_module(sim):
    from kosha_ldso.estimator import Estimator

    class VioPipeline:
        def __init__(self, rig, imu, device=None, frontend_cfg=None, backend_cfg=None,
                     keyframe_cfg=None, loop_cfg=None, graph_cfg=None):
            self.rig, self.device = rig, "none (synthetic tracks)"
            self.estimator = Estimator(rig, imu, backend_cfg, keyframe_cfg, loop_cfg, graph_cfg,
                                       match_fn=sim.match)
            self.frontend = SimpleNamespace(timings={"detect": 0.0}, magsac_frames=0,
                                            magsac_skipped=0)
            self.frontend_s = self.backend_s = 0.0
            self.num_sudden = self._i = 0

        def add_frame(self, t_ns, images):
            assert len(images) == 2 and images[0].shape[:2] == self.rig.size[0][::-1]
            ids0, pts0, ids1, pts1 = sim.observe(self._i)
            self._i += 1
            obs = SimpleNamespace(num_detected=len(ids0), num_matched=len(ids0),
                                  num_tracked=len(ids0), num_klt=0, num_new=0,
                                  num_stereo_matched=len(ids1), num_stereo=len(ids1), track_age=5.0)
            return self.estimator.add_frame(t_ns, (ids0, pts0, ids1, pts1), sim.features), obs

        def finish(self):
            self.estimator.finish()

    module = types.ModuleType("kosha_ldso.pipeline")
    module.VioPipeline = VioPipeline
    return module


def test_run_script_writes_all_outputs(tmp_path, monkeypatch):
    sim = Simulation(duration_s=16.0, laps=1.5)
    seq = tmp_path / "data" / "S_01"
    seq.mkdir(parents=True)
    write_sequence(sim, seq)

    monkeypatch.setitem(sys.modules, "kosha_ldso.pipeline", fake_pipeline_module(sim))
    try:
        import torch  # noqa: F401
    except ImportError:  # the run script only seeds it and sets the thread count
        stub = types.ModuleType("torch")
        stub.manual_seed = stub.set_num_threads = lambda *a, **k: None
        monkeypatch.setitem(sys.modules, "torch", stub)
    try:
        import kornia  # noqa: F401
    except ImportError:  # only the options of the front end are needed
        stub = types.ModuleType("kosha_ldso.frontend")
        stub.FrontendConfig = lambda **options: SimpleNamespace(**options)
        monkeypatch.setitem(sys.modules, "kosha_ldso.frontend", stub)
    import run_ldso

    monkeypatch.setattr(sys, "argv", ["run_ldso.py"])
    args = run_ldso.parse_args(["S_01", "--data-root", str(tmp_path / "data"), "--output-root",
                               str(tmp_path / "out"), "--run-name", "test", "--max-frames", "300",
                               "--loop-min-time-gap-s", "5", "--io-workers", "2"])
    summary = run_ldso.run_sequence(run_ldso.resolve_paths(args, "S_01"))

    out = tmp_path / "out" / "S_01" / "test"
    for name in ("estimate.txt", "estimate_vio.txt", "trajectory_tum.txt", "states.csv",
                 "loops.csv", "frame_stats.csv", "metrics.csv", "metrics_vio.csv",
                 "trajectory_plot.png", "reconstruction.ply", "run_config.json", "summary.json"):
        assert (out / name).stat().st_size > 0, name
    assert summary["frames"] == 300
    assert summary["gt_sensor"] == "imu"
    assert summary["ATE"] < 0.05 and summary["ATE_vio"] < 0.05
    assert summary["APE_rotation"] < 1.0
    rows = (out / "estimate.txt").read_text().splitlines()
    assert len(rows) == 300 and len(rows[0].split()) == 8
