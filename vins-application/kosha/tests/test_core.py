"""Tests of the shared parts that need neither a GPU nor a native binary."""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from kosha_frontend import tracks_io  # noqa: E402
from kosha_frontend.calibration import (  # noqa: E402
    Calibration, TUNED_IMU_NOISE, load_lamaria_calibration, matrix_to_quat, quat_to_matrix)
from kosha_frontend.evaluation import Trajectory, evaluate, load_trajectory  # noqa: E402
from tests import synthetic  # noqa: E402

import check_tracks  # noqa: E402
import evaluate_gt  # noqa: E402
import prepare_sequence  # noqa: E402


def quiet(main, argv):
    """Run a script's main() without its progress output."""
    with contextlib.redirect_stdout(io.StringIO()):
        return main(argv)


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.truth = synthetic.write_sequence(self.tmp / "seq", n=3)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_quaternion_round_trip(self):
        rng = np.random.default_rng(1)
        for _ in range(50):
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            if q[3] < 0:
                q = -q
            np.testing.assert_allclose(matrix_to_quat(quat_to_matrix(q)), q, atol=1e-12)
        np.testing.assert_allclose(quat_to_matrix([0, 0, 0, 1]), np.eye(3))

    def test_load_lamaria(self):
        calib = load_lamaria_calibration(str(self.tmp / "seq" / "calibration.json"))
        self.assertEqual(calib.num_cams, 2)
        np.testing.assert_allclose(calib.T_i_c(0), self.truth["rig"][0], atol=1e-9)
        np.testing.assert_allclose(calib.T_i_c(1), self.truth["rig"][1], atol=1e-9)
        # the default is the tuned noise model of Basalt-VIO-Kosha
        self.assertEqual(calib.acc_noise, TUNED_IMU_NOISE["accelerometer_noise_density"])
        self.assertEqual(calib.gyr_walk, TUNED_IMU_NOISE["gyroscope_random_walk"])
        sheet = load_lamaria_calibration(str(self.tmp / "seq" / "calibration.json"), "datasheet", 2.0)
        self.assertAlmostEqual(sheet.acc_noise, 2 * 8e-4)
        self.assertAlmostEqual(sheet.gyr_walk, 2 * 6.4e-4)
        # camera 1 is turned 75 degrees against camera 0
        R = calib.T_c0_c1()[:3, :3]
        self.assertAlmostEqual(np.degrees(np.arccos((np.trace(R) - 1) / 2)), 75.0, places=6)

    def test_unproject_matches_projection(self):
        calib = load_lamaria_calibration(str(self.tmp / "seq" / "calibration.json"))
        px = np.array([[10.0, 20.0], [300.5, 100.25]])
        b, ok = calib.unproject(0, px)
        self.assertTrue(ok.all())
        back = (calib.cameras[0].K @ b.T).T
        np.testing.assert_allclose(back[:, :2] / back[:, 2:], px, atol=1e-9)

    def test_json_and_text_round_trip(self):
        calib = load_lamaria_calibration(str(self.tmp / "seq" / "calibration.json"))
        calib.image_rate = 10.0
        calib.save(self.tmp / "c.json")
        again = Calibration.load(self.tmp / "c.json")
        self.assertEqual(again.to_json(), calib.to_json())
        calib.save_text(self.tmp / "calib.txt")
        kv = {}
        for line in (self.tmp / "calib.txt").read_text().splitlines():
            key, *values = line.split()
            kv[key] = [float(v) for v in values]
        self.assertEqual(kv["num_cams"], [2.0])
        np.testing.assert_array_equal(np.array(kv["cam1_T_imu_cam"]).reshape(4, 4), calib.T_i_c(1))
        self.assertEqual(kv["cam0_intrinsics"], [synthetic.F, synthetic.F, (synthetic.W - 1) / 2, (synthetic.H - 1) / 2])
        self.assertEqual(kv["imu_noise"], [calib.acc_noise, calib.gyr_noise, calib.acc_walk, calib.gyr_walk])

    def test_rejects_distorted_model(self):
        path = self.tmp / "seq" / "calibration.json"
        data = json.loads(path.read_text())
        data["cam0"]["model"] = "OPENCV_FISHEYE"
        path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            load_lamaria_calibration(str(path))


class TracksIoTest(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            ids = [np.array([5, 7, 9]), np.array([7])]
            pts = [np.array([[1.5, 2.5], [3, 4], [5, 6]]), np.array([[30.25, 4.0]])]
            self.assertEqual(tracks_io.write_tracks(d, 123, ids, pts), 4)
            rec = tracks_io.read_tracks(tracks_io.track_path(d, 123))
            self.assertEqual(rec.dtype.itemsize, 16)
            self.assertEqual(rec["id"].tolist(), [5, 7, 9, 7])
            self.assertEqual(rec["cam"].tolist(), [0, 0, 0, 1])
            self.assertEqual(rec["x"].tolist(), [1.5, 3.0, 5.0, 30.25])
            self.assertEqual(os.path.getsize(tracks_io.track_path(d, 123)), 64)

    def test_rejects_bad_records(self):
        with self.assertRaises(ValueError):  # id twice
            tracks_io.pack_tracks([np.array([1, 1])], [np.zeros((2, 2))])
        with self.assertRaises(ValueError):  # stereo record without camera-0 record
            tracks_io.pack_tracks([np.array([1]), np.array([2])], [np.zeros((1, 2)), np.zeros((1, 2))])
        with self.assertRaises(ValueError):
            tracks_io.pack_tracks([np.array([1])], [np.array([[np.nan, 0.0]])])

    def test_frames_csv(self):
        with tempfile.TemporaryDirectory() as d:
            row = {c: 0 for c in tracks_io.FRAME_COLUMNS}
            row.update(timestamp_ns=1234567890123456789, tracked=17, rel_valid=1, rel_qw=1.0, rel_tz=-1.0)
            tracks_io.write_frames_csv(Path(d) / "frames.csv", [row])
            back = tracks_io.read_frames_csv(Path(d) / "frames.csv")
            self.assertEqual(back[0]["timestamp_ns"], 1234567890123456789)
            self.assertEqual(back[0]["tracked"], 17)
            self.assertEqual(back[0]["rel_tz"], -1.0)


def write_estimate(path, stamps, poses):
    with open(path, "w") as f:
        for t, T in zip(stamps, poses):
            q = matrix_to_quat(T[:3, :3])
            f.write(f"{t} {T[0, 3]:.9f} {T[1, 3]:.9f} {T[2, 3]:.9f} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")


class PrepareAndEvaluateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def prepare(self, n=40, max_frames=0, gt_sensor="imu"):
        truth = synthetic.write_sequence(self.tmp / "R_test", n=n, gt_sensor=gt_sensor)
        code = quiet(prepare_sequence.main, [str(self.tmp / "R_test"), str(self.tmp / "input"),
                                      "--max-frames", str(max_frames)])
        self.assertEqual(code, 0)
        return truth

    def test_prepare(self):
        truth = self.prepare(n=8, max_frames=5)
        inp = self.tmp / "input"
        rows = [l.strip().split(",") for l in (inp / "images.csv").read_text().splitlines() if l[:1].isdigit()]
        self.assertEqual([int(r[0]) for r in rows], truth["stamps"][:5])
        for r in rows:
            self.assertEqual(len(r), 3)
            self.assertTrue(Path(r[1]).is_absolute() and Path(r[1]).is_file() and Path(r[2]).is_file())
            self.assertIn("cam0", r[1])
            self.assertIn("cam1", r[2])
        imu = np.loadtxt(inp / "imu.csv", delimiter=",", comments="#")
        self.assertEqual(imu.shape[1], 7)
        self.assertLessEqual(imu[0, 0], truth["stamps"][0])
        self.assertGreaterEqual(imu[-1, 0], truth["stamps"][4])
        self.assertTrue((np.diff(imu[:, 0]) > 0).all())
        np.testing.assert_allclose(imu[0, 1:], [0.0, 0.15, 0.0, 0.0, -9.81, 0.0])
        meta = json.loads((inp / "meta.json").read_text())
        self.assertEqual(meta["frames"], 5)
        self.assertEqual(meta["tag"], "R_test")
        self.assertTrue(meta["ground_truth"].endswith("gt/pose_gt.txt"))
        calib = Calibration.load(inp / "calibration.json")
        self.assertAlmostEqual(calib.image_rate, 10.0, places=3)
        self.assertAlmostEqual(calib.imu_rate, 200.0, places=3)  # measured, the file says 200 too
        self.assertTrue((inp / "calib.txt").is_file())

    def test_prepare_rejects_wrong_resolution(self):
        synthetic.write_sequence(self.tmp / "R_test", n=3)
        path = self.tmp / "R_test" / "calibration.json"
        data = json.loads(path.read_text())
        data["cam0"]["resolution"]["width"] = 640
        path.write_text(json.dumps(data))
        with self.assertRaises(SystemExit):
            quiet(prepare_sequence.main, [str(self.tmp / "R_test"), str(self.tmp / "input")])

    def test_imu_intrinsics_are_applied(self):
        synthetic.write_sequence(self.tmp / "R_test", n=3)
        (self.tmp / "intr.json").write_text(json.dumps(
            {"gyro_matrix": np.eye(3).tolist(), "gyro_bias": [0.0, 0.05, 0.0], "accel_bias": [0.0, 0.19, 0.0]}))
        quiet(prepare_sequence.main, [str(self.tmp / "R_test"), str(self.tmp / "input"),
                               "--imu-intrinsics", str(self.tmp / "intr.json"), "--imu-time-shift-ns", "1000"])
        imu = np.loadtxt(self.tmp / "input" / "imu.csv", delimiter=",", comments="#")
        np.testing.assert_allclose(imu[0, 1:], [0.0, 0.10, 0.0, 0.0, -10.0, 0.0], atol=1e-12)
        raw = np.loadtxt(self.tmp / "R_test" / "imu0" / "data.csv", delimiter=",", comments="#")
        self.assertEqual(int(imu[0, 0]) - 1000, int(raw[0, 0]))

    def _evaluate(self, system_frame, align, gt_sensor, transform):
        """Evaluate a transformed copy of the true trajectory through the script."""
        truth = self.prepare(gt_sensor=gt_sensor)
        T_i_c0 = truth["rig"][0]
        est = [transform(T @ T_i_c0 if system_frame == "cam0" else T) for T in truth["poses"]]
        run = self.tmp / "run"
        run.mkdir()
        write_estimate(run / "estimate.txt", truth["stamps"], est)

        class Fake:
            NAME, TITLE, CAMERAS, USES_IMU = "openvins", "Fake", 1, True
            ESTIMATE_FRAME, ALIGN = system_frame, align

        original = evaluate_gt.systems.load
        evaluate_gt.systems.load = lambda name: Fake
        try:
            code = quiet(evaluate_gt.main, ["openvins", "--input", str(self.tmp / "input"), "--run-dir", str(run),
                                     "--out-dir", str(self.tmp / "eval"), "--no-plot"])
        finally:
            evaluate_gt.systems.load = original
        self.assertEqual(code, 0)
        return json.loads((self.tmp / "eval" / "eval.json").read_text())

    def test_rigidly_moved_estimate_has_no_error(self):
        A = np.eye(4)
        A[:3, :3] = synthetic.rot_y(0.7) @ synthetic.rot_x(-0.3)
        A[:3, 3] = [3.0, -2.0, 1.0]
        ev = self._evaluate("imu", "se3", "imu", lambda T: A @ T)
        self.assertEqual(ev["gt_sensor"], "imu")
        self.assertLess(ev["metrics"]["ATE"]["rmse"], 1e-6)
        self.assertLess(ev["metrics"]["APE_rotation"]["rmse"], 1e-4)
        self.assertLess(ev["metrics"]["RTE"]["rmse"], 1e-6)
        self.assertAlmostEqual(ev["sim3_scale"], 1.0, places=6)
        self.assertEqual(ev["evaluated_gt_poses"], 40)
        self.assertAlmostEqual(ev["gt_coverage"], 1.0)

    def test_gt_in_camera_frame_is_detected(self):
        ev = self._evaluate("imu", "se3", "cam0", lambda T: T)
        self.assertEqual(ev["gt_sensor"], "cam0")
        self.assertLess(ev["metrics"]["ATE"]["rmse"], 1e-6)
        self.assertLess(ev["metrics"]["APE_rotation"]["rmse"], 1e-4)

    def test_camera_frame_estimate_against_imu_gt(self):
        ev = self._evaluate("cam0", "se3", "imu", lambda T: T)
        self.assertEqual(ev["gt_sensor"], "imu")
        self.assertLess(ev["metrics"]["ATE"]["rmse"], 1e-6)

    def test_scaled_estimate_needs_sim3(self):
        def half(T):
            S = T.copy()
            S[:3, 3] *= 0.5
            return S
        ev = self._evaluate("cam0", "sim3", "cam0", half)
        self.assertEqual(ev["alignment"], "sim3")
        self.assertAlmostEqual(ev["alignment_scale"], 2.0, places=5)
        self.assertLess(ev["metrics"]["ATE"]["rmse"], 1e-5)
        shutil.rmtree(self.tmp / "run")
        shutil.rmtree(self.tmp / "R_test")
        ev = self._evaluate("cam0", "se3", "cam0", half)
        self.assertGreater(ev["metrics"]["ATE"]["rmse"], 0.2)   # the scale error shows
        self.assertAlmostEqual(ev["sim3_scale"], 2.0, places=5)

    def test_evaluation_interpolates(self):
        truth = synthetic.poses(60)
        stamps = np.array([int(k * 1e8) for k in range(60)], dtype=np.int64)
        def traj(idx):
            return Trajectory(stamps[idx], np.array([truth[i][:3, 3] for i in idx]),
                              np.array([matrix_to_quat(truth[i][:3, :3]) for i in idx]))
        every = np.arange(60)
        res = evaluate(traj(every[::2]), traj(every))   # estimate at every second GT stamp
        self.assertEqual(res.num_matched, 59)
        self.assertLess(res.metrics["ATE"]["rmse"], 0.01)

    def test_load_trajectory_ns(self):
        (self.tmp / "t.txt").write_text("# comment\n1700000000123456789 1 2 3 0 0 0 1\n")
        t = load_trajectory(str(self.tmp / "t.txt"))
        self.assertEqual(int(t.t_ns[0]), 1700000000123456789)


class CheckTracksTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.truth = synthetic.write_sequence(self.tmp / "R_test", n=4)
        quiet(prepare_sequence.main, [str(self.tmp / "R_test"), str(self.tmp / "input")])
        self.tracks = self.tmp / "tracks"
        self.tracks.mkdir()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, drop_last=False, outside=False):
        rows = []
        for k, t in enumerate(self.truth["stamps"]):
            ids = np.arange(k, k + 60)
            pts = np.column_stack([10.0 + 4 * (ids % 70), 20.0 + (ids % 7)])
            if outside and k == 2:
                pts[0, 0] = synthetic.W + 5
            if not (drop_last and k == 3):
                tracks_io.write_tracks(self.tracks, t, [ids, ids[:5]], [pts, pts[:5]])
            row = {c: 0 for c in tracks_io.FRAME_COLUMNS}
            row.update(timestamp_ns=t, rel_valid=int(k > 0), rel_qw=1.0)
            rows.append(row)
        tracks_io.write_frames_csv(self.tracks / "frames.csv", rows)

    def test_good(self):
        self.write()
        errors, stats = check_tracks.check(self.tmp / "input", self.tracks)
        self.assertEqual(errors, [])
        self.assertEqual(stats["tracks_median"], 60)
        self.assertEqual(stats["stereo_median"], 5)
        self.assertAlmostEqual(stats["continued_median"], 59 / 60)
        self.assertEqual(stats["relative_pose_valid"], 3)

    def test_missing_file_and_outside(self):
        self.write(drop_last=True)
        self.assertTrue(any("no track file" in e for e in check_tracks.check(self.tmp / "input", self.tracks)[0]))
        self.write(outside=True)
        self.assertTrue(any("outside the image" in e for e in check_tracks.check(self.tmp / "input", self.tracks)[0]))


def _compiler():
    if os.environ.get("KOSHA_TEST_CXX"):
        return os.environ["KOSHA_TEST_CXX"].split()
    for name in ("c++", "g++", "clang++"):
        if shutil.which(name):
            return [name]
    return None


CXX_PROBE = r'''
#include "kosha_io.hpp"
int main(int argc, char **argv) {
  kosha::Args a = kosha::parse_args(argc, argv);
  auto images = kosha::read_images(a.input);
  auto imu = kosha::read_imu(a.input);
  kosha::Calib c = kosha::read_calib(a.input);
  auto frames = kosha::read_frames(a.tracks);
  std::printf("images %zu %lld %zu\n", images.size(), (long long)images.back().t_ns, images[0].paths.size());
  std::printf("imu %zu %lld %.17g %.17g\n", imu.size(), (long long)imu[0].t_ns, imu[0].gyro[1], imu[0].accel[1]);
  std::printf("calib %zu %.17g %d %.17g %.17g %.17g %.17g\n", c.cams.size(), c.cams[0].fx, c.cams[1].width,
              c.cams[1].T_imu_cam[3], c.acc_noise, c.imu_rate, c.image_rate);
  long records = 0, stereo = 0; double sx = 0;
  std::vector<kosha::TrackRecord> rec;
  for (const auto &im : images) {
    if (!kosha::read_tracks(a.tracks, im.t_ns, rec)) { std::printf("missing\n"); return 1; }
    for (const auto &r : rec) { ++records; stereo += r.cam == 1; sx += r.x; }
  }
  std::printf("tracks %ld %ld %.17g\n", records, stereo, sx);
  const kosha::FrameInfo &f = frames.at(images[1].t_ns);
  std::printf("frame %d %d %.17g %.17g\n", (int)f.rel_valid, f.rel_inliers, f.rel_q[3], f.rel_t[2]);
  std::printf("extra %s %ld %d\n", a.get("config").c_str(), a.get_int("n", 0), (int)a.has("flag"));
  kosha::TrajectoryWriter w(kosha::join_path(a.output, "estimate.txt"));
  double p[3] = {1, 2, 3}, q[4] = {0, 0, 0, 2}, bad[3] = {NAN, 0, 0};
  w.write(images[0].t_ns, p, q); w.write(images[0].t_ns, p, q); w.write(images[1].t_ns, bad, q);
  w.write(images[1].t_ns, p, q); w.flush();
  kosha::Stats s; s.set("frontend", "disk_lightglue"); s.set("poses", w.count()); s.set("poses", w.count());
  s.write(kosha::join_path(a.output, "stats.txt"));
  return 0;
}
'''


class NativeIoTest(unittest.TestCase):
    """kosha_io.hpp reads what the Python side writes."""

    @unittest.skipUnless(_compiler(), "no C++ compiler (set KOSHA_TEST_CXX)")
    def test_cpp_reads_python_files(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            truth = synthetic.write_sequence(tmp / "R_test", n=4)
            quiet(prepare_sequence.main, [str(tmp / "R_test"), str(tmp / "input")])
            tracks = tmp / "tracks"
            tracks.mkdir()
            rows, total = [], 0.0
            for k, t in enumerate(truth["stamps"]):
                ids = np.arange(k, k + 6)
                pts = np.column_stack([10.5 + ids, 20.25 + ids])
                tracks_io.write_tracks(tracks, t, [ids, ids[:2]], [pts, pts[:2]])
                total += pts[:, 0].sum() + pts[:2, 0].sum()
                row = {c: 0 for c in tracks_io.FRAME_COLUMNS}
                row.update(timestamp_ns=t, rel_valid=int(k > 0), rel_inliers=42, rel_qw=repr(0.5), rel_tz=repr(-0.25))
                rows.append(row)
            tracks_io.write_frames_csv(tracks / "frames.csv", rows)

            (tmp / "probe.cpp").write_text(CXX_PROBE)
            (tmp / "out").mkdir()
            exe = tmp / "probe"
            subprocess.run(_compiler() + ["-std=c++14", "-Wall", "-Wextra", "-Werror", "-I",
                                          str(ROOT / "native" / "common"), str(tmp / "probe.cpp"), "-o", str(exe)],
                           check=True, cwd=tmp)
            out = subprocess.run([str(exe), "--input", str(tmp / "input"), "--tracks", str(tracks),
                                  "--output", str(tmp / "out"), "--config", "a.yaml", "--flag", "--n", "7"],
                                 check=True, capture_output=True, text=True).stdout.splitlines()
            calib = Calibration.load(tmp / "input" / "calibration.json")
            self.assertEqual(out[0], f"images 4 {truth['stamps'][-1]} 2")
            imu = out[1].split()
            self.assertEqual(imu[2], str(truth["stamps"][0] - 500_000_000))
            self.assertEqual([float(v) for v in imu[3:]], [0.15, -9.81])
            c = out[2].split()
            self.assertEqual(int(c[1]), 2)
            self.assertEqual([float(v) for v in c[2:]],
                             [synthetic.F, synthetic.W, calib.T_i_c(1)[0, 3], calib.acc_noise, 200.0, calib.image_rate])
            self.assertEqual(out[3].split()[:3], ["tracks", "32", "8"])
            self.assertAlmostEqual(float(out[3].split()[3]), total, places=6)
            self.assertEqual(out[4], "frame 1 42 0.5 -0.25")
            self.assertEqual(out[5], "extra a.yaml 7 1")
            est = (tmp / "out" / "estimate.txt").read_text().splitlines()
            self.assertEqual(len(est), 2)   # repeated stamp and the NaN pose are dropped
            self.assertEqual(est[0], f"{truth['stamps'][0]} 1.000000000 2.000000000 3.000000000 "
                                     "0.000000000 0.000000000 0.000000000 1.000000000")
            self.assertEqual((tmp / "out" / "stats.txt").read_text(), "frontend disk_lightglue\nposes 2\n")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
