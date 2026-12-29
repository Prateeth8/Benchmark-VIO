"""Configuration writer of VINS-Fusion (kosha_frontend/systems/vins_fusion.py).

Runs without the binary: the files are parsed back and compared with the
calibration, and the list of entries is compared with the ones that
readParameters() of the estimator reads (taken from its source, which is part
of this repository).
"""

from __future__ import annotations

import math
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from kosha_frontend import systems
from kosha_frontend.calibration import Calibration, Camera
from kosha_frontend.systems import vins_fusion

KOSHA = Path(__file__).resolve().parents[1]
PARAMETERS_CPP = KOSHA.parent / "vins_estimator" / "src" / "estimator" / "parameters.cpp"
PATCH = KOSHA / "native" / "vins_fusion" / "patches" / "0001-external-tracks-ceres-manifold.patch"

# Entries readParameters() reads with imu: 1, num_of_cam: 2 (mask_img_name is
# read only with masking: 1).
REQUIRED = [
    "image0_topic", "image1_topic", "max_cnt", "min_dist", "F_threshold", "show_track", "flow_back",
    "multiple_thread", "imu", "imu_topic", "acc_n", "acc_w", "gyr_n", "gyr_w", "g_norm",
    "max_solver_time", "max_num_iterations", "keyframe_parallax", "output_path", "estimate_extrinsic",
    "body_T_cam0", "num_of_cam", "cam0_calib", "cam1_calib", "body_T_cam1", "masking", "td",
    "estimate_td", "image_height", "image_width",
]


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def make_calib(offset=0.0):
    T0 = np.eye(4)
    T0[:3, :3] = rot_y(0.2)
    T0[:3, 3] = [0.01, 0.02, -0.03]
    T1 = np.eye(4)
    T1[:3, :3] = rot_y(0.2 + math.radians(75.0))
    T1[:3, 3] = [0.12, 0.02, 0.01]
    cams = [Camera(241.5, 242.25, 319.5, 239.5, 640, 480, T0),
            Camera(240.0, 240.75, 318.0, 241.0, 640, 480, T1)]
    return Calibration(cameras=cams, acc_noise=1.6e-2, gyr_noise=2.82e-4, acc_walk=1.0e-3,
                       gyr_walk=1.0e-4, imu_rate=1000.0, gravity=9.81, cam_time_offset_s=offset,
                       image_rate=10.0)


def parse_yaml(text):
    """The subset of OpenCV's YAML that the writer produces: scalars, one
    level of nesting and !!opencv-matrix blocks. Returns raw strings and
    numpy matrices."""
    out, lines, i = {}, text.splitlines(), 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line.strip() or line.lstrip().startswith("#") or line.startswith("%") or line.strip() == "---":
            continue
        if line.startswith(" "):
            raise AssertionError(f"unexpected indentation: {line!r}")
        key, _, value = line.partition(":")
        value = value.strip()
        if value == "!!opencv-matrix":
            block = []
            while i < len(lines) and lines[i].startswith(" "):
                block.append(lines[i].strip())
                i += 1
            joined = " ".join(block)
            rows = int(re.search(r"rows: (\d+)", joined).group(1))
            cols = int(re.search(r"cols: (\d+)", joined).group(1))
            assert "dt: d" in joined
            data = re.search(r"data: \[(.*)\]", joined).group(1)
            out[key] = np.array([float(v) for v in data.split(",")]).reshape(rows, cols)
        elif value == "":
            sub = {}
            while i < len(lines) and lines[i].startswith(" "):
                k, _, v = lines[i].strip().partition(":")
                sub[k] = v.strip()
                i += 1
            out[key] = sub
        else:
            out[key] = value.strip('"')
    return out


def write(calib, options=None):
    """Returns (parsed config, extra arguments, run folder contents)."""
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "run"
        args = vins_fusion.write_config(calib, Path(tmp) / "input", run, dict(options or {}))
        files = {p.name: p.read_text() for p in run.iterdir()}
        return parse_yaml(files[vins_fusion.CONFIG_NAME]), args, files, run


class ModuleTest(unittest.TestCase):
    def test_contract_attributes(self):
        module = systems.load("vins_fusion")
        self.assertEqual(module.NAME, "vins_fusion")
        self.assertEqual(module.CAMERAS, 2)
        self.assertTrue(module.USES_IMU)
        self.assertEqual(module.ESTIMATE_FRAME, "imu")
        self.assertEqual(module.ALIGN, "se3")
        self.assertIn("VINS-Fusion", module.UPSTREAM)


class ConfigTest(unittest.TestCase):
    def test_every_entry_of_read_parameters_is_written(self):
        cfg, _, files, _ = write(make_calib())
        for key in REQUIRED:
            self.assertIn(key, cfg, key)
        self.assertTrue(files[vins_fusion.CONFIG_NAME].startswith("%YAML:1.0\n"))

    @unittest.skipUnless(PARAMETERS_CPP.is_file(), "estimator sources not present")
    def test_entries_match_the_estimator_source(self):
        source = PARAMETERS_CPP.read_text()
        read = set(re.findall(r'fsSettings\["(\w+)"\]', source))
        self.assertTrue({"body_T_cam0", "td", "acc_n"} <= read)
        cfg, _, _, _ = write(make_calib())
        missing = sorted(read - set(cfg) - {"mask_img_name"})
        self.assertEqual(missing, [])
        self.assertEqual(sorted(read - {"mask_img_name"}), sorted(REQUIRED))

    @unittest.skipUnless(PATCH.is_file(), "patch not present")
    def test_patch_reads_the_focal_length_entry(self):
        added = [line[1:] for line in PATCH.read_text().splitlines() if line.startswith("+")]
        self.assertTrue(any('fsSettings["focal_length"]' in line for line in added))
        cfg, _, _, _ = write(make_calib())
        self.assertIn("focal_length", cfg)

    def test_sensor_setup(self):
        cfg, _, _, run = write(make_calib())
        self.assertEqual(cfg["imu"], "1")
        self.assertEqual(cfg["num_of_cam"], "2")
        self.assertEqual(cfg["multiple_thread"], "0")
        self.assertEqual(cfg["show_track"], "0")
        self.assertEqual(cfg["masking"], "0")
        self.assertEqual(cfg["estimate_extrinsic"], "0")
        self.assertEqual(cfg["estimate_td"], "0")
        self.assertEqual(cfg["image_width"], "640")
        self.assertEqual(cfg["image_height"], "480")
        self.assertEqual(cfg["output_path"], run.as_posix())

    def test_extrinsics_are_t_imu_cam(self):
        calib = make_calib()
        cfg, _, _, _ = write(calib)
        for i in range(2):
            T = cfg[f"body_T_cam{i}"]
            np.testing.assert_allclose(T, calib.cameras[i].T_imu_cam, rtol=0, atol=1e-15)
            np.testing.assert_allclose(T[3], [0, 0, 0, 1])
            # the estimator computes p_imu = RIC p_cam + TIC
            p_cam = np.array([0.3, -0.2, 2.0])
            np.testing.assert_allclose(T[:3, :3] @ p_cam + T[:3, 3],
                                       (calib.T_i_c(i) @ np.append(p_cam, 1.0))[:3], atol=1e-12)
        # the cameras diverge by 75 degrees and the writer keeps that
        R01 = cfg["body_T_cam0"][:3, :3].T @ cfg["body_T_cam1"][:3, :3]
        angle = math.degrees(math.acos((np.trace(R01) - 1.0) / 2.0))
        self.assertAlmostEqual(angle, 75.0, places=6)

    def test_matrix_values_are_reals_for_opencv(self):
        _, _, files, _ = write(make_calib())
        text = files[vins_fusion.CONFIG_NAME]
        data = re.findall(r"data: \[(.*?)\]", text, flags=re.S)
        self.assertEqual(len(data), 2)
        for block in data:
            tokens = [t.strip() for t in block.split(",")]
            self.assertEqual(len(tokens), 16)
            for tok in tokens:
                self.assertTrue("." in tok or "e" in tok, tok)
                float(tok)

    def test_imu_noise_is_per_sample(self):
        calib = make_calib()
        cfg, _, _, _ = write(calib)
        s = math.sqrt(1000.0)
        self.assertAlmostEqual(float(cfg["acc_n"]), 1.6e-2 * s, places=12)
        self.assertAlmostEqual(float(cfg["gyr_n"]), 2.82e-4 * s, places=12)
        self.assertAlmostEqual(float(cfg["acc_w"]), 1.0e-3 * s, places=12)
        self.assertAlmostEqual(float(cfg["gyr_w"]), 1.0e-4 * s, places=12)
        self.assertAlmostEqual(float(cfg["g_norm"]), 9.81)

    def test_imu_noise_options(self):
        calib = make_calib()
        cfg, _, _, _ = write(calib, {"imu_noise_convert": "0"})
        self.assertAlmostEqual(float(cfg["acc_n"]), 1.6e-2, places=15)
        self.assertAlmostEqual(float(cfg["gyr_w"]), 1.0e-4, places=15)
        cfg, _, _, _ = write(calib, {"imu_noise_scale": "2", "gyr_n_scale": "3", "acc_w": "0.123"})
        s = math.sqrt(1000.0)
        self.assertAlmostEqual(float(cfg["acc_n"]), 2 * 1.6e-2 * s, places=12)
        self.assertAlmostEqual(float(cfg["gyr_n"]), 6 * 2.82e-4 * s, places=12)
        self.assertAlmostEqual(float(cfg["acc_w"]), 0.123, places=15)
        cfg, _, _, _ = write(calib, {"g_norm": "9.79"})
        self.assertAlmostEqual(float(cfg["g_norm"]), 9.79)
        with self.assertRaises(ValueError):
            write(calib, {"acc_n": "0"})

    def test_time_offset_keeps_its_sign(self):
        cfg, _, _, _ = write(make_calib(offset=-0.0123))
        self.assertAlmostEqual(float(cfg["td"]), -0.0123, places=15)
        cfg, _, _, _ = write(make_calib(offset=-0.0123), {"td": "0.004", "estimate_td": "1"})
        self.assertAlmostEqual(float(cfg["td"]), 0.004, places=15)
        self.assertEqual(cfg["estimate_td"], "1")

    def test_focal_length(self):
        cfg, _, _, _ = write(make_calib())
        self.assertAlmostEqual(float(cfg["focal_length"]), 460.0)
        cfg, _, _, _ = write(make_calib(), {"focal_length": "camera"})
        self.assertAlmostEqual(float(cfg["focal_length"]), 241.5)
        with self.assertRaises(ValueError):
            write(make_calib(), {"focal_length": "-1"})

    def test_solver_and_tracker_options(self):
        cfg, _, _, _ = write(make_calib(), {"max_solver_time": "0.04", "max_num_iterations": "8",
                                           "keyframe_parallax": "15", "max_cnt": "200", "min_dist": "25",
                                           "flow_back": "0"})
        self.assertAlmostEqual(float(cfg["max_solver_time"]), 0.04)
        self.assertEqual(cfg["max_num_iterations"], "8")
        self.assertAlmostEqual(float(cfg["keyframe_parallax"]), 15.0)
        self.assertEqual(cfg["max_cnt"], "200")
        self.assertEqual(cfg["min_dist"], "25")
        self.assertEqual(cfg["flow_back"], "0")
        with self.assertRaises(ValueError):
            write(make_calib(), {"max_num_iterations": "2.5"})

    def test_camera_files(self):
        calib = make_calib()
        cfg, _, files, _ = write(calib)
        for i, key in enumerate(("cam0_calib", "cam1_calib")):
            self.assertIn(cfg[key], files)
            cam = parse_yaml(files[cfg[key]])
            self.assertEqual(cam["model_type"], "PINHOLE")
            self.assertEqual(cam["image_width"], "640")
            self.assertEqual(cam["image_height"], "480")
            self.assertEqual({k: float(v) for k, v in cam["distortion_parameters"].items()},
                             {"k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0})
            p = {k: float(v) for k, v in cam["projection_parameters"].items()}
            c = calib.cameras[i]
            self.assertEqual(p, {"fx": c.fx, "fy": c.fy, "cx": c.cx, "cy": c.cy})

    def test_one_camera(self):
        cfg, _, files, _ = write(make_calib(), {"cameras": "1"})
        self.assertEqual(cfg["num_of_cam"], "1")
        self.assertNotIn("body_T_cam1", cfg)
        self.assertNotIn(vins_fusion.CAMERA_NAMES[1], files)
        with self.assertRaises(ValueError):
            write(make_calib(), {"cameras": "3"})

    def test_arguments_for_the_runner(self):
        _, args, _, run = write(make_calib())
        self.assertEqual(args, ["--config", str(run / vins_fusion.CONFIG_NAME)])
        _, args, _, _ = write(make_calib(), {"max_tracks": "200", "reject_feedback": "0",
                                            "imu_lead_s": "0.25", "max_frames": "1000"})
        self.assertEqual(args[2:], ["--max-tracks", "200", "--reject-feedback", "0",
                                    "--imu-lead-s", "0.25", "--max-frames", "1000"])
        for a in args:
            self.assertIsInstance(a, str)

    def test_unknown_option_is_an_error(self):
        with self.assertRaises(ValueError):
            write(make_calib(), {"max_track": "200"})
        with self.assertRaises(ValueError):
            write(make_calib(), {"td": "soon"})

    def test_does_not_change_its_arguments(self):
        calib, options = make_calib(), {"max_tracks": "100"}
        before = [c.T_imu_cam.copy() for c in calib.cameras]
        write(calib, options)
        self.assertEqual(options, {"max_tracks": "100"})
        for b, c in zip(before, calib.cameras):
            np.testing.assert_array_equal(b, c.T_imu_cam)


# ---------------------------------------------------------------------------
# The pose manifold written for Ceres >= 2.1 (pose_local_parameterization.cpp
# in the patch), mirrored in numpy: Minus() must invert the Plus() of VINS and
# MinusJacobian() must be its derivative.

def q_mul(a, b):  # quaternions as [x, y, z, w]
    av, aw, bv, bw = a[:3], a[3], b[:3], b[3]
    return np.append(aw * bv + bw * av + np.cross(av, bv), aw * bw - av @ bv)


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def plus(x, delta):
    dq = np.append(delta[3:] / 2.0, 1.0)  # Utility::deltaQ
    q = q_mul(x[3:], dq)
    return np.concatenate([x[:3] + delta[:3], q / np.linalg.norm(q)])


def minus(y, x):
    conj = np.append(-x[3:6], x[6])
    dq = q_mul(conj, y[3:])
    if dq[3] < 0:
        dq = -dq
    return np.concatenate([y[:3] - x[:3], 2.0 * dq[:3] / dq[3]])


def minus_jacobian(x):
    v, w = x[3:6], x[6]
    J = np.zeros((6, 7))
    J[:3, :3] = np.eye(3)
    J[3:, 3:6] = 2.0 * (w * np.eye(3) - skew(v))
    J[3:, 6] = -2.0 * v
    return J


class PoseManifoldTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        q = rng.normal(size=4)
        self.x = np.concatenate([rng.normal(size=3), q / np.linalg.norm(q)])
        self.rng = rng

    def test_minus_inverts_plus(self):
        for scale in (1e-3, 0.3, 1.5):
            delta = scale * self.rng.normal(size=6)
            np.testing.assert_allclose(minus(plus(self.x, delta), self.x), delta, atol=1e-12)
        np.testing.assert_allclose(minus(self.x, self.x), np.zeros(6), atol=1e-15)

    def test_minus_jacobian_is_the_derivative(self):
        J = minus_jacobian(self.x)
        h = 1e-6
        numeric = np.zeros((6, 7))
        for k in range(7):
            e = np.zeros(7)
            e[k] = h
            numeric[:, k] = (minus(self.x + e, self.x) - minus(self.x - e, self.x)) / (2 * h)
        np.testing.assert_allclose(J, numeric, atol=1e-8)

    def test_minus_jacobian_times_plus_derivative_is_identity(self):
        h = 1e-6
        dplus = np.zeros((7, 6))
        for k in range(6):
            e = np.zeros(6)
            e[k] = h
            dplus[:, k] = (plus(self.x, e) - plus(self.x, -e)) / (2 * h)
        np.testing.assert_allclose(minus_jacobian(self.x) @ dplus, np.eye(6), atol=1e-8)

    @unittest.skipUnless(PATCH.is_file(), "patch not present")
    def test_patch_holds_these_formulas(self):
        text = PATCH.read_text()
        self.assertIn("dtheta = 2.0 * dq.vec() / dq.w();", text)
        self.assertIn("2.0 * (q_x.w() * Eigen::Matrix3d::Identity() - Utility::skewSymmetric(v));", text)
        self.assertIn("j.block<3, 1>(3, 6) = -2.0 * v;", text)


if __name__ == "__main__":
    unittest.main()
