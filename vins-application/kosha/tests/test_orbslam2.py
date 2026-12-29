"""Configuration writer of the ORB-SLAM2 adapter (no binary, no GPU)."""

import contextlib
import io
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from kosha_frontend import systems
from kosha_frontend.calibration import Calibration, Camera
from kosha_frontend.systems import orbslam2

KOSHA = Path(__file__).resolve().parents[1]
NATIVE = KOSHA / "native" / "orbslam2"


def make_calibration(image_rate=20.0):
    T0 = np.eye(4)
    T1 = np.eye(4)
    T1[:3, 3] = [0.0, -0.11, 0.0]
    cams = [
        Camera(241.5, 242.25, 318.5, 239.75, 640, 480, T0),
        Camera(999.0, 998.0, 997.0, 996.0, 640, 480, T1),
    ]
    return Calibration(cameras=cams, acc_noise=1.6e-2, gyr_noise=2.82e-4, acc_walk=1e-3,
                       gyr_walk=1e-4, imu_rate=1000.0, image_rate=image_rate)


def read_settings(path):
    """Scalar entries of an OpenCV FileStorage YAML file."""
    text = Path(path).read_text()
    entries = {}
    for line in text.splitlines()[1:]:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, value = line.split(":", 1)
        entries[key.strip()] = float(value)
    return text, entries


class OrbSlam2ConfigTest(unittest.TestCase):
    def test_module_contract(self):
        module = systems.load("orbslam2")
        self.assertIs(module, orbslam2)
        self.assertEqual(module.NAME, "orbslam2")
        self.assertEqual(module.CAMERAS, 1)
        self.assertFalse(module.USES_IMU)
        self.assertEqual(module.ESTIMATE_FRAME, "cam0")
        self.assertEqual(module.ALIGN, "sim3")
        self.assertTrue(module.UPSTREAM.startswith("https://"))

    def test_settings_files(self):
        calib = make_calibration()
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            args = orbslam2.write_config(calib, Path(tmp) / "input", run_dir, {})
            tracks = run_dir / orbslam2.TRACKS_SETTINGS
            native = run_dir / orbslam2.NATIVE_SETTINGS
            self.assertEqual(args, ["--settings", str(tracks), "--settings-native", str(native)])

            for path in (tracks, native):
                text, s = read_settings(path)
                # cv::FileStorage requires this exact first line
                self.assertEqual(text.splitlines()[0], "%YAML:1.0")
                # intrinsics of camera 0, not of camera 1
                self.assertEqual(s["Camera.fx"], 241.5)
                self.assertEqual(s["Camera.fy"], 242.25)
                self.assertEqual(s["Camera.cx"], 318.5)
                self.assertEqual(s["Camera.cy"], 239.75)
                # undistorted pinhole images
                for k in ("Camera.k1", "Camera.k2", "Camera.p1", "Camera.p2"):
                    self.assertEqual(s[k], 0.0)
                self.assertNotIn("Camera.k3", s)
                self.assertEqual(s["Camera.fps"], 20.0)
                self.assertEqual(s["Camera.bf"], 0.0)
                self.assertEqual(s["Camera.width"], 640)
                self.assertEqual(s["Camera.height"], 480)
                # every entry Tracking::Tracking reads for the monocular sensor
                for k in ("Camera.RGB", "ORBextractor.nFeatures", "ORBextractor.scaleFactor",
                          "ORBextractor.nLevels", "ORBextractor.iniThFAST", "ORBextractor.minThFAST"):
                    self.assertIn(k, s)
                self.assertGreater(s["ORBextractor.scaleFactor"], 1.0)

            self.assertEqual(read_settings(native)[1]["ORBextractor.nLevels"], 8)
            self.assertEqual(read_settings(native)[1]["ORBextractor.nFeatures"], 1000)
            self.assertEqual(read_settings(tracks)[1]["ORBextractor.nLevels"], 1)

    def test_fps(self):
        self.assertEqual(orbslam2.camera_fps(make_calibration(19.98), {}), 20.0)
        self.assertEqual(orbslam2.camera_fps(make_calibration(0.0), {}), 10.0)
        self.assertEqual(orbslam2.camera_fps(make_calibration(0.3), {}), 1.0)
        self.assertEqual(orbslam2.camera_fps(make_calibration(20.0), {"fps": "15"}), 15.0)

    def test_options(self):
        calib = make_calibration()
        with tempfile.TemporaryDirectory() as tmp:
            options = {"nfeatures": "2000", "nlevels": "4", "ini_min_matches": "80",
                       "max_lost_frames": "-1", "segment": "first", "track_sigma_px": "1.5",
                       "vocabulary": "/data/ORBvoc.txt"}
            args = orbslam2.write_config(calib, tmp, tmp, options)
            self.assertEqual(args[:4:2], ["--settings", "--settings-native"])
            extra = dict(zip(args[4::2], args[5::2]))
            self.assertEqual(extra, {"--ini_min_matches": "80", "--max_lost_frames": "-1",
                                     "--segment": "first", "--track_sigma_px": "1.5",
                                     "--vocabulary": "/data/ORBvoc.txt"})
            # a value may not look like an option to kosha::parse_args
            for value in args[1::2]:
                self.assertFalse(value.startswith("--"))
            native = read_settings(Path(tmp) / orbslam2.NATIVE_SETTINGS)[1]
            self.assertEqual(native["ORBextractor.nFeatures"], 2000)
            self.assertEqual(native["ORBextractor.nLevels"], 4)
            # the extractor options belong to the native front end only
            tracks = read_settings(Path(tmp) / orbslam2.TRACKS_SETTINGS)[1]
            self.assertEqual(tracks["ORBextractor.nLevels"], 1)

    def test_bad_options(self):
        calib = make_calibration()
        with tempfile.TemporaryDirectory() as tmp:
            for bad in ({"min_inliers": "many"}, {"segment": "best"}, {"track_sigma_px": "0"},
                        {"nlevels": "0"}, {"scale_factor": "1.0"}):
                with self.assertRaises(ValueError):
                    orbslam2.write_config(calib, tmp, tmp, bad)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                args = orbslam2.write_config(calib, tmp, tmp, {"no_such_option": "1"})
            self.assertEqual(len(args), 4)
            self.assertIn("no_such_option", err.getvalue())


class OrbSlam2NativeFilesTest(unittest.TestCase):
    """Consistency of the files of native/orbslam2 with the Python module."""

    def test_runner_reads_every_forwarded_option(self):
        source = (NATIVE / "kosha_orbslam2.cc").read_text()
        read = set(re.findall(r'option(?:_int|_double)?\(args, "([a-z_]+)"', source))
        for key in orbslam2._RUNNER_OPTIONS:
            self.assertIn(key, read, f"kosha_orbslam2.cc does not read --{key}")
        self.assertIn("settings", read)
        self.assertIn("settings_native", read)

    def test_build_files(self):
        build = (NATIVE / "build.sh").read_text()
        commit = re.search(r'UPSTREAM_COMMIT="([0-9a-f]+)"', build)
        self.assertIsNotNone(commit)
        self.assertEqual(len(commit.group(1)), 40)
        self.assertIn("raulmur/ORB_SLAM2", build)
        patch = (NATIVE / "patches" / "kosha.patch").read_text()
        cmake = (NATIVE / "CMakeLists.txt").read_text()
        # the viewer is neither patched in nor built
        for name in ("Viewer.cc", "FrameDrawer.cc", "MapDrawer.cc"):
            self.assertNotIn("src/" + name, cmake)
        self.assertNotIn("Pangolin", cmake.replace("so Pangolin and OpenGL are not needed", ""))
        # the functions KoshaTracks.cc defines are declared by the patch
        tracks = (NATIVE / "KoshaTracks.cc").read_text()
        for name in ("KoshaMatchInitialization", "KoshaMatchLastFrame", "KoshaMatchReferenceKF",
                     "KoshaMatchLocalPoints", "KoshaRelocalization", "KoshaSearchForTriangulation",
                     "KoshaFuse", "GrabTracksMonocular", "TrackMonocularTracks", "TrackIndex"):
            self.assertIn(name, patch)
            self.assertIn("::" + name + "(", tracks)
        self.assertTrue((NATIVE / "apt.txt").read_text().split())


if __name__ == "__main__":
    unittest.main()
