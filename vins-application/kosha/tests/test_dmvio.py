"""Configuration writer of the DM-VIO adapter (no binary, no GPU)."""

import contextlib
import io
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from kosha_frontend import systems
from kosha_frontend.calibration import Calibration, Camera
from kosha_frontend.systems import dmvio

KOSHA = Path(__file__).resolve().parents[1]
NATIVE = KOSHA / "native" / "dmvio"


def rotation(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def make_calibration(width=640, height=480):
    T0 = np.eye(4)
    T0[:3, :3] = rotation([0.3, -1.0, 0.2], 0.9)
    T0[:3, 3] = [0.05, -0.02, 0.01]
    T1 = np.eye(4)
    T1[:3, 3] = [0.0, -0.11, 0.0]
    cams = [
        Camera(241.5, 242.25, 318.5, 239.75, width, height, T0),
        Camera(999.0, 998.0, 997.0, 996.0, width, height, T1),
    ]
    return Calibration(cameras=cams, acc_noise=1.6e-2, gyr_noise=2.82e-4, acc_walk=1e-3,
                       gyr_walk=1e-4, imu_rate=1000.0, image_rate=20.0)


def read_yaml_scalars(path):
    entries = {}
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            key, value = line.split(":", 1)
            entries[key.strip()] = value.strip()
    return entries


def read_camchain(path):
    lines = Path(path).read_text().splitlines()
    assert lines[0] == "cam0:" and lines[1] == "  T_cam_imu:", lines[:2]
    rows = [[float(v) for v in re.match(r"  - \[(.*)\]$", line).group(1).split(",")] for line in lines[2:6]]
    return np.array(rows)


def option(args, key):
    return args[args.index(key) + 1]


class DmvioConfigTest(unittest.TestCase):
    def test_module_contract(self):
        module = systems.load("dmvio")
        self.assertIs(module, dmvio)
        self.assertEqual(module.NAME, "dmvio")
        self.assertEqual(module.CAMERAS, 1)
        self.assertTrue(module.USES_IMU)
        self.assertEqual(module.ESTIMATE_FRAME, "imu")
        self.assertEqual(module.ALIGN, "se3")
        self.assertTrue(module.UPSTREAM.startswith("https://"))

    def test_pyramid(self):
        # dso::setGlobalCalib: 640x480 -> 320x240 -> 160x120 -> 80x60 (4800 pixels: stop)
        self.assertEqual(dmvio.pyramid_levels(640, 480), 4)
        self.assertEqual(dmvio.output_size(640, 480), (640, 480))
        # an odd size cannot be halved at all; the crop restores the levels
        self.assertEqual(dmvio.pyramid_levels(642, 487), 1)
        wo, ho = dmvio.output_size(642, 487)
        self.assertEqual((wo, ho), (640, 480))
        self.assertEqual(dmvio.pyramid_levels(wo, ho), 4)
        for w, h in [(1408, 1408), (512, 512), (752, 480), (1280, 1024), (333, 777)]:
            wo, ho = dmvio.output_size(w, h)
            self.assertLessEqual(wo, w)
            self.assertLessEqual(ho, h)
            levels = dmvio.pyramid_levels(wo, ho)
            self.assertGreaterEqual(levels, 3)
            coarsest = (wo >> (levels - 1)) * (ho >> (levels - 1))
            self.assertTrue(coarsest <= dmvio.PYRAMID_STOP_PIXELS or levels == dmvio.MAX_PYRAMID_LEVELS)

    def test_files_without_crop(self):
        calib = make_calibration()
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            args = dmvio.write_config(calib, Path(tmp) / "input", run_dir, {})
            self.assertEqual(option(args, "--crop_x"), "0")
            self.assertEqual(option(args, "--crop_y"), "0")
            for key in ("--camera", "--camchain", "--settings"):
                self.assertTrue(Path(option(args, key)).is_file())
            # no runner option unless it was set: the defaults live in the runner
            self.assertNotIn("--candidates", args)
            self.assertNotIn("--motion_prior", args)

            lines = (run_dir / dmvio.CAMERA_FILE).read_text().split("\n")
            self.assertEqual(lines[4:], [""])
            # Undistort.cpp: sscanf(l1, "Pinhole %f %f %f %f %f") must give 5 values, camera 0
            tok = lines[0].split()
            self.assertEqual(tok[0], "Pinhole")
            self.assertEqual([float(v) for v in tok[1:]], [241.5, 242.25, 318.5, 239.75, 0.0])
            self.assertEqual(lines[1], "640 480")
            self.assertEqual(lines[2], "none")  # compared with == in Undistort::readFromFile
            self.assertEqual(lines[3], "640 480")

            # T_cam_imu maps IMU-frame points into the camera frame
            T = read_camchain(run_dir / dmvio.CAMCHAIN_FILE)
            np.testing.assert_allclose(T @ calib.T_i_c(0), np.eye(4), atol=1e-12)
            np.testing.assert_allclose(T[3], [0, 0, 0, 1])
            p_cam = np.array([0.3, -0.2, 2.0, 1.0])
            np.testing.assert_allclose(T @ (calib.T_i_c(0) @ p_cam), p_cam, atol=1e-12)

            s = read_yaml_scalars(run_dir / dmvio.SETTINGS_FILE)
            self.assertEqual([float(s[k]) for k in ("accelerometer_noise_density", "gyroscope_noise_density",
                                                    "accelerometer_random_walk", "gyroscope_random_walk")],
                             list(dmvio.IMU_NOISE_SETS["tumvi"]))
            self.assertEqual(float(s["integration_sigma"]), 0.316227)

    def test_crop(self):
        calib = make_calibration(width=646, height=486)
        text, ox, oy = dmvio.camera_text(calib.cameras[0])
        lines = text.split("\n")
        self.assertEqual((ox, oy), (3, 3))
        self.assertEqual(lines[1], "646 486")
        self.assertEqual(lines[3], "640 480")
        rel = [float(v) for v in lines[2].split()]
        self.assertEqual(len(rel), 5)
        # Undistort::readFromFile: K(0,0) = rel*w, K(0,2) = rel*w - 0.5, and it warns if rel > 1
        self.assertTrue(all(0.0 < v < 1.0 for v in rel[:4]))
        fx, fy = rel[0] * 640, rel[1] * 480
        cx, cy = rel[2] * 640 - 0.5, rel[3] * 480 - 0.5
        np.testing.assert_allclose([fx, fy], [241.5, 242.25], rtol=1e-12)
        np.testing.assert_allclose([cx, cy], [318.5 - 3, 239.75 - 3], rtol=1e-12)
        # UndistortPinhole::distortCoordinates: output pixel x reads input pixel x + crop
        for x in (0.0, 100.0, 639.0):
            self.assertAlmostEqual(241.5 * (x - cx) / fx + 318.5, x + ox, places=9)
        with tempfile.TemporaryDirectory() as tmp:
            args = dmvio.write_config(calib, Path(tmp), Path(tmp) / "run", {})
            self.assertEqual(option(args, "--crop_x"), "3")
            self.assertEqual(option(args, "--crop_y"), "3")

    def test_imu_noise_options(self):
        calib = make_calibration()
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            dmvio.write_config(calib, run_dir, run_dir, {"imu_noise": "euroc"})
            s = read_yaml_scalars(run_dir / dmvio.SETTINGS_FILE)
            self.assertEqual(float(s["accelerometer_noise_density"]), 0.2)
            self.assertEqual(float(s["gyroscope_random_walk"]), 0.000019393)

            dmvio.write_config(calib, run_dir, run_dir,
                               {"imu_noise": "calib", "imu_noise_factor": "100", "imu_walk_factor": "2"})
            s = read_yaml_scalars(run_dir / dmvio.SETTINGS_FILE)
            self.assertAlmostEqual(float(s["accelerometer_noise_density"]), 1.6)
            self.assertAlmostEqual(float(s["gyroscope_noise_density"]), 2.82e-2)
            self.assertAlmostEqual(float(s["accelerometer_random_walk"]), 2e-3)
            self.assertAlmostEqual(float(s["gyroscope_random_walk"]), 2e-4)

            with self.assertRaises(ValueError):
                dmvio.write_config(calib, run_dir, run_dir, {"imu_noise": "datasheet"})
            with self.assertRaises(ValueError):
                dmvio.write_config(calib, run_dir, run_dir, {"imu_noise": "calib", "imu_noise_factor": "0"})

    def test_passthrough_and_runner_options(self):
        calib = make_calibration()
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            args = dmvio.write_config(calib, run_dir, run_dir, {
                "candidates": "tracks+gradient", "motion_prior": "0", "track_neighbors": "2",
                "max_frames": "1000", "dmvio.init_pgba_delay": "50", "dmvio.gyroscope_noise_density": "0.02",
            })
            self.assertEqual(option(args, "--candidates"), "tracks+gradient")
            self.assertEqual(option(args, "--motion_prior"), "0")
            self.assertEqual(option(args, "--track_neighbors"), "2")
            self.assertEqual(option(args, "--max_frames"), "1000")
            # kosha::parse_args takes "--key value" pairs: no value may start with "--"
            self.assertEqual(len(args) % 2, 0)
            for key, value in zip(args[0::2], args[1::2]):
                self.assertTrue(key.startswith("--"))
                self.assertFalse(value.startswith("--"))
            text = (run_dir / dmvio.SETTINGS_FILE).read_text()
            s = read_yaml_scalars(run_dir / dmvio.SETTINGS_FILE)
            self.assertEqual(s["init_pgba_delay"], "50")
            self.assertEqual(s["gyroscope_noise_density"], "0.02")
            self.assertEqual(text.count("gyroscope_noise_density:"), 1)

            for bad in ({"candidates": "orb"}, {"mode": "0"}, {"track_neighbors": "9"},
                        {"motion_prior": "yes"}, {"dmvio.x": "a: b"}):
                with self.assertRaises(ValueError):
                    dmvio.write_config(calib, run_dir, run_dir, bad)

            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                dmvio.write_config(calib, run_dir, run_dir, {"no_such_option": "1"})
            self.assertIn("no_such_option", err.getvalue())

    def test_options_match_runner_and_readme(self):
        runner = (NATIVE / "kosha_dmvio.cpp").read_text()
        readme = (NATIVE / "README.md").read_text()
        for key in dmvio._RUNNER_OPTIONS:
            self.assertIn(f'"{key}"', runner, key)
        for key in ("camera", "camchain", "settings", "crop_x", "crop_y"):
            self.assertIn(f'"{key}"', runner, key)
        for key in dmvio.OPTIONS:
            self.assertIn(key, readme, key)

    def test_build_files(self):
        build = (NATIVE / "build.sh").read_text()
        commits = re.findall(r'COMMIT="(?:\$\{[A-Z_]+:-)?([0-9a-f]{40})\}?"', build)
        self.assertEqual(len(commits), 2, "dm-vio and GTSAM are pinned by full hashes")
        self.assertIn("$BUILD_ROOT/bin", build)
        patches = sorted((NATIVE / "patches").glob("*.patch"))
        self.assertTrue(patches)
        patch = patches[0].read_text()
        for needle in ("koshaHooks", "kosha_dmvio_hooks.h", "KOSHA_NO_PANGOLIN", "markCandidates",
                       "motionHypotheses"):
            self.assertIn(needle, patch)
        hooks = (NATIVE / "kosha_dmvio_hooks.h").read_text()
        for needle in ("markCandidates", "motionHypotheses", "expectedTrackCandidates"):
            self.assertIn(needle, hooks)
        cmake = (NATIVE / "CMakeLists.txt").read_text()
        self.assertIn("KOSHA_NO_PANGOLIN", cmake)
        self.assertNotIn("Pangolin/", cmake)
        packages = (NATIVE / "apt.txt").read_text().split()
        self.assertIn("libyaml-cpp-dev", packages)
        self.assertNotIn("libpangolin-dev", packages)


if __name__ == "__main__":
    unittest.main()
