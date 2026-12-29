"""Configuration writer of the EnVIO adapter (no binary, no GPU)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from kosha_frontend import systems
from kosha_frontend.calibration import Calibration, Camera, quat_to_matrix
from kosha_frontend.systems import envio

KOSHA = Path(__file__).resolve().parents[1]
NATIVE = KOSHA / "native" / "envio"
P = envio.PREFIX


def pose(q_xyzw, t):
    T = np.eye(4)
    T[:3, :3] = quat_to_matrix(q_xyzw)
    T[:3, 3] = t
    return T


def make_calibration():
    """A rig like Project Aria's: cameras about 75 degrees apart, different
    image sizes, 1000 Hz IMU."""
    T0 = pose([0.7871966, 0.0840778, -0.0536193, 0.6085864], [0.0167830, -0.1089292, 0.0760558])
    T1 = pose([0.9969920, 0.0126691, -0.0764162, 0.0026404], [-0.0021145, -0.0001813, -0.0063552])
    cams = [
        Camera(241.60, 241.70, 382.43, 286.53, 758, 572, T0),
        Camera(241.33, 241.43, 380.41, 284.05, 757, 569, T1),
    ]
    return Calibration(cameras=cams, acc_noise=1.6e-2, gyr_noise=2.82e-4, acc_walk=1e-3,
                       gyr_walk=1e-4, imu_rate=1000.0, cam_time_offset_s=0.002, image_rate=20.0)


def read_config(path):
    """The file as kosha_envio reads it: (parameters, native-only parameters)."""
    table, native = {}, {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, _, value = line.partition(" ")
        if key.startswith("native:"):
            native[key[len("native:"):]] = value.strip()
        else:
            table[key] = value.strip()
    return table, native


def numbers(text):
    return np.array([float(v) for v in text.split()])


class EnvioConfigTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run_dir = Path(self.tmp.name) / "run"
        self.calib = make_calibration()

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, options=None):
        args = envio.write_config(self.calib, Path(self.tmp.name), self.run_dir, options or {})
        self.assertEqual(args[0], "--config")
        self.assertTrue(Path(args[1]).is_file())
        return read_config(args[1])

    def test_module_interface(self):
        module = systems.load("envio")
        self.assertEqual(module.NAME, "envio")
        self.assertEqual((module.CAMERAS, module.USES_IMU), (2, True))
        self.assertEqual((module.ESTIMATE_FRAME, module.ALIGN), ("imu", "se3"))

    def test_extrinsics_directions(self):
        table, _ = self.write()
        T_cam_imu = numbers(table[P + "cam0/T_cam_imu"]).reshape(4, 4)
        T_c1_c0 = numbers(table[P + "cam1/T_cn_cnm1"]).reshape(4, 4)
        T_i_c0, T_i_c1 = self.calib.T_i_c(0), self.calib.T_i_c(1)
        # T_cam_imu takes an IMU-frame point into camera 0
        np.testing.assert_allclose(T_cam_imu @ T_i_c0, np.eye(4), atol=1e-12)
        # a point given in camera 0, moved to the IMU frame and into camera 1
        p_c0 = np.array([0.3, -0.2, 2.0, 1.0])
        p_c1 = np.linalg.inv(T_i_c1) @ T_i_c0 @ p_c0
        np.testing.assert_allclose(T_c1_c0 @ p_c0, p_c1, atol=1e-12)
        np.testing.assert_allclose(T_c1_c0[3], [0, 0, 0, 1], atol=0)
        # the rig of the test: far from parallel
        self.assertGreater(envio.stereo_rotation_deg(self.calib), 60.0)

    def test_cameras_and_time(self):
        table, _ = self.write()
        np.testing.assert_allclose(numbers(table[P + "cam0/intrinsics"]), [241.60, 241.70, 382.43, 286.53])
        np.testing.assert_allclose(numbers(table[P + "cam1/intrinsics"]), [241.33, 241.43, 380.41, 284.05])
        self.assertEqual(table[P + "cam0/resolution"], "758 572")
        self.assertEqual(table[P + "cam0/distortion_model"], "radtan")
        np.testing.assert_array_equal(numbers(table[P + "cam0/distortion_coeffs"]), np.zeros(4))
        np.testing.assert_array_equal(numbers(table[P + "cam1/distortion_coeffs"]), np.zeros(4))
        self.assertAlmostEqual(float(table[P + "cam0/timeshift_cam_imu"]), 0.002)

    def test_imu_noise_is_continuous_density(self):
        table, _ = self.write()
        self.assertAlmostEqual(float(table[P + "Q/velocity"]), 1.6e-2)
        self.assertAlmostEqual(float(table[P + "Q/attitude"]), 2.82e-4)
        self.assertAlmostEqual(float(table[P + "Q/ba"]), 1e-3)
        self.assertAlmostEqual(float(table[P + "Q/bg"]), 1e-4)
        self.assertEqual(table[P + "num_init_samples"], "1000")
        table, _ = self.write({"imu_noise_scale": "2", "Q/bg": "5e-5", "init_seconds": "0.5"})
        self.assertAlmostEqual(float(table[P + "Q/velocity"]), 3.2e-2)
        self.assertAlmostEqual(float(table[P + "Q/bg"]), 5e-5)
        self.assertEqual(table[P + "num_init_samples"], "500")
        table, _ = self.write({"num_init_samples": "250"})
        self.assertEqual(table[P + "num_init_samples"], "250")

    def test_defaults_of_the_two_front_ends(self):
        table, native = self.write()
        self.assertEqual(table[P + "kosha/update"], "reprojection")
        self.assertEqual(table[P + "kosha/features"], "all")
        self.assertEqual(table[P + "kosha/patch_check"], "false")
        self.assertEqual(table[P + "inverse_depth"], "true")
        self.assertEqual(table[P + "thr_num"], "200")
        # the native front end keeps the values of EnVIO's launch file
        self.assertEqual(native[P + "inverse_depth"], "false")
        self.assertEqual(native[P + "thr_num"], "150")
        # diverging cameras: the native stereo matcher needs the rotation compensation
        self.assertEqual(table[P + "kosha/stereo_warp"], "1")
        for key in ("roll_imu_vehicle", "pitch_imu_vehicle", "yaw_imu_vehicle"):
            self.assertEqual(float(table[P + key]), 0.0)

    def test_photometric_mode(self):
        table, _ = self.write({"update": "photometric"})
        self.assertEqual(table[P + "kosha/features"], "stereo")
        self.assertEqual(table[P + "kosha/patch_check"], "true")
        table, _ = self.write({"update": "photometric", "features": "all", "patch_check": "0"})
        self.assertEqual(table[P + "kosha/features"], "all")
        self.assertEqual(table[P + "kosha/patch_check"], "false")

    def test_set_applies_to_both_front_ends(self):
        table, native = self.write({"thr_num": "120", "inverse_depth": "false", "features": "stereo",
                                    "px_std": "2.5", "stereo_warp": "0"})
        self.assertEqual(table[P + "thr_num"], "120")
        self.assertNotIn(P + "thr_num", native)
        self.assertNotIn(P + "inverse_depth", native)
        self.assertEqual(float(table[P + "kosha/px_std"]), 2.5)
        self.assertEqual(table[P + "kosha/stereo_warp"], "0")

    def test_parallel_rig_needs_no_warp(self):
        calib = make_calibration()
        T1 = calib.cameras[0].T_imu_cam.copy()
        T1[:3, 3] += T1[:3, :3] @ np.array([0.11, 0.0, 0.0])
        calib.cameras[1] = Camera(241.60, 241.70, 382.43, 286.53, 758, 572, T1)
        params = envio.build_parameters(calib, {})
        self.assertEqual(params[P + "kosha/stereo_warp"], 0)
        T_c1_c0 = np.asarray(params[P + "cam1/T_cn_cnm1"]).reshape(4, 4)
        np.testing.assert_allclose(T_c1_c0[:3, 3], [-0.11, 0.0, 0.0], atol=1e-12)

    def test_bad_options(self):
        for options in ({"no_such_option": "1"}, {"update": "direct"}, {"features": "mono"},
                        {"px_std": "0"}, {"thr_num": "many"}, {"inverse_depth": "false"},
                        {"imu_noise_scale": "-1"}, {"num_init_samples": "0"}, {"stereo_warp": "2"}):
            with self.assertRaises(ValueError, msg=str(options)):
                envio.write_config(self.calib, Path(self.tmp.name), self.run_dir, options)

    def test_every_value_is_one_line_of_plain_tokens(self):
        table, native = self.write()
        for key, value in list(table.items()) + list(native.items()):
            self.assertTrue(key.startswith(P), key)
            self.assertTrue(value, key)
            self.assertNotIn("[", value)
            self.assertNotIn(",", value)

    def test_runner_and_writer_agree_on_names(self):
        """Every parameter the C++ side asks for is written, apart from those
        only EnVIO's defaults cover."""
        table, _ = self.write()
        sources = [NATIVE / "src" / "kosha_envio.cpp", NATIVE / "src" / "track_backend.cpp"]
        import re
        asked = set()
        for src in sources:
            asked |= set(re.findall(r'"(/envio_node/[A-Za-z0-9_/]+)"', src.read_text()))
        self.assertTrue(asked)
        self.assertEqual(sorted(k for k in asked if k not in table), [])

    def test_build_files(self):
        build = (NATIVE / "build.sh").read_text()
        self.assertRegex(build, r'ENVIO_COMMIT="[0-9a-f]{40}"')
        self.assertIn("kosha_envio", build)
        self.assertTrue((NATIVE / "apt.txt").read_text().split())
        patches = sorted((NATIVE / "patches").glob("*.patch"))
        self.assertTrue(patches)
        self.assertTrue((NATIVE / "README.md").is_file())


if __name__ == "__main__":
    unittest.main()
