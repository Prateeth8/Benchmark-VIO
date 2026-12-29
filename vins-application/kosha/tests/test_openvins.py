"""Configuration writer of the OpenVINS adapter (no binary, no GPU)."""

import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from kosha_frontend import systems
from kosha_frontend.calibration import Calibration, Camera
from kosha_frontend.systems import openvins

# Every entry the option structs of OpenVINS request as required from
# estimator_config.yaml (parse_config without `false` in StateOptions.h,
# InertialInitializerOptions.h, VioManagerOptions.h at the pinned commit).
# A missing one makes YamlParser::successful() false and the runner stop.
REQUIRED_CONFIG = """
verbosity use_fej integration calib_cam_extrinsics calib_cam_intrinsics calib_cam_timeoffset
calib_imu_intrinsics calib_imu_g_sensitivity max_clones max_slam max_slam_in_update
max_msckf_in_update num_aruco max_cameras feat_rep_msckf feat_rep_slam feat_rep_aruco
init_window_time init_imu_thresh init_max_disparity init_max_features init_dyn_use
init_dyn_mle_opt_calib init_dyn_mle_max_iter init_dyn_mle_max_threads init_dyn_mle_max_time
init_dyn_num_pose init_dyn_min_deg init_dyn_inflation_ori init_dyn_inflation_vel
init_dyn_inflation_bg init_dyn_inflation_ba init_dyn_min_rec_cond init_dyn_bias_g init_dyn_bias_a
up_slam_sigma_px gravity_mag use_stereo downsample_cameras dt_slam_delay try_zupt
zupt_max_velocity zupt_noise_multiplier zupt_max_disparity zupt_only_at_beginning
record_timing_information record_timing_filepath up_msckf_sigma_px up_msckf_chi2_multipler
up_slam_chi2_multipler up_aruco_sigma_px up_aruco_chi2_multipler zupt_chi2_multipler use_klt
use_aruco downsize_aruco num_opencv_threads num_pts fast_threshold grid_x grid_y min_px_dist
histogram_method knn_ratio track_frequency use_mask relative_config_imu relative_config_imucam
""".split()
REQUIRED_IMU = ("accelerometer_noise_density accelerometer_random_walk gyroscope_noise_density "
                "gyroscope_random_walk model Tw Ta R_IMUtoACC R_IMUtoGYRO Tg").split()
REQUIRED_CAM = "T_imu_cam distortion_model intrinsics distortion_coeffs resolution".split()


def rotation(axis, angle):
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def make_calibration():
    cams = []
    for i, (axis, angle, t) in enumerate([((0.2, 1.0, 0.1), 0.65, (0.01, -0.02, 0.03)),
                                          ((0.1, -1.0, 0.3), 0.70, (-0.11, 0.015, -0.02))]):
        T = np.eye(4)
        T[:3, :3] = rotation(axis, angle)
        T[:3, 3] = t
        cams.append(Camera(241.5 + i, 242.25 + i, 319.5 - i, 239.75 + i, 640, 480, T))
    return Calibration(cameras=cams, acc_noise=1.6e-2, gyr_noise=2.82e-4, acc_walk=1.0e-3,
                       gyr_walk=1.0e-4, imu_rate=1000.0, gravity=9.81,
                       cam_time_offset_s=-0.0035, image_rate=10.0)


def flat_entries(text):
    """`key: value` lines of a file without nesting (estimator_config.yaml)."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*):\s*(.*?)\s*(#.*)?$", line)
        if m:
            out[m.group(1)] = m.group(2).strip('"')
    return out


def sections(text):
    """Top-level blocks (`imu0:`, `cam0:`) -> {key: value text or matrix}."""
    out, current, key = {}, None, None
    for line in text.splitlines():
        if not line.strip() or line.startswith("%"):
            continue
        top = re.match(r"^([A-Za-z0-9_]+):\s*$", line)
        if top:
            current = out.setdefault(top.group(1), {})
            continue
        entry = re.match(r"^  ([A-Za-z0-9_]+):\s*(.*?)\s*(#.*)?$", line)
        if entry:
            key = entry.group(1)
            current[key] = entry.group(2).strip('"') if entry.group(2) else []
            continue
        row = re.match(r"^    - \[(.*)\]\s*$", line)
        if row:
            current[key].append([float(v) for v in row.group(1).split(",")])
            continue
        raise AssertionError(f"line not understood: {line!r}")
    return out


def numbers(text):
    return [float(v) for v in text.strip("[] ").split(",")]


# ov_core::quat_2_Rot (JPL) and its Hamilton counterpart; quaternion x y z w.
def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def jpl_rotation(q):
    v, w = np.asarray(q[:3]), q[3]
    return (2 * w * w - 1) * np.eye(3) - 2 * w * skew(v) + 2 * np.outer(v, v)


def hamilton_rotation(q):
    v, w = np.asarray(q[:3]), q[3]
    return (2 * w * w - 1) * np.eye(3) + 2 * w * skew(v) + 2 * np.outer(v, v)


def rot_2_quat_jpl(R):
    """JPL quaternion of a rotation matrix (the inverse of jpl_rotation),
    through the Hamilton quaternion of the transpose."""
    Rt = R.T
    w = 0.5 * np.sqrt(max(1.0 + np.trace(Rt), 0.0))
    v = np.array([Rt[2, 1] - Rt[1, 2], Rt[0, 2] - Rt[2, 0], Rt[1, 0] - Rt[0, 1]]) / (4 * w)
    return np.array([v[0], v[1], v[2], w])


class OpenVinsConfigTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run_dir = Path(self.tmp.name) / "openvins" / "run"
        self.calib = make_calibration()

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, options=None):
        args = openvins.write_config(self.calib, Path(self.tmp.name) / "input", self.run_dir, options or {})
        config = flat_entries((self.run_dir / openvins.CONFIG_NAME).read_text())
        imu = sections((self.run_dir / openvins.IMU_NAME).read_text())
        cams = sections((self.run_dir / openvins.IMUCAM_NAME).read_text())
        return args, config, imu, cams

    def test_module_contract(self):
        module = systems.load("openvins")
        self.assertIs(module, openvins)
        self.assertEqual((module.NAME, module.CAMERAS, module.USES_IMU), ("openvins", 2, True))
        self.assertEqual((module.ESTIMATE_FRAME, module.ALIGN), ("imu", "se3"))

    def test_files_and_arguments(self):
        args, config, imu, cams = self.write()
        self.assertEqual(args, ["--config", str(self.run_dir / "estimator_config.yaml")])
        for name in (openvins.CONFIG_NAME, openvins.IMU_NAME, openvins.IMUCAM_NAME):
            text = (self.run_dir / name).read_text()
            self.assertTrue(text.startswith("%YAML:1.0\n"), name)  # OpenCV FileStorage needs it
        self.assertEqual(config["relative_config_imu"], openvins.IMU_NAME)
        self.assertEqual(config["relative_config_imucam"], openvins.IMUCAM_NAME)

    def test_all_required_entries_present(self):
        _, config, imu, cams = self.write()
        self.assertEqual([k for k in REQUIRED_CONFIG if k not in config], [])
        self.assertEqual([k for k in REQUIRED_IMU if k not in imu["imu0"]], [])
        for cam in ("cam0", "cam1"):
            self.assertEqual([k for k in REQUIRED_CAM if k not in cams[cam]], [])
        self.assertEqual(sorted(cams), ["cam0", "cam1"])

    def test_no_duplicate_keys(self):
        self.write()
        keys = re.findall(r"^([A-Za-z_][A-Za-z0-9_]*):", (self.run_dir / openvins.CONFIG_NAME).read_text(), re.M)
        self.assertEqual(len(keys), len(set(keys)))
        self.assertFalse(set(openvins.FIXED) & set(openvins.DEFAULTS))

    def test_defaults(self):
        _, config, _, _ = self.write()
        self.assertEqual(config["max_cameras"], "2")
        self.assertEqual(float(config["gravity_mag"]), 9.81)
        for key in ("calib_cam_extrinsics", "calib_cam_intrinsics", "calib_cam_timeoffset",
                    "calib_imu_intrinsics", "calib_imu_g_sensitivity", "use_aruco", "use_mask",
                    "downsample_cameras"):
            self.assertEqual(config[key], "false", key)
        self.assertEqual(config["init_dyn_use"], "true")
        self.assertEqual(config["try_zupt"], "true")
        self.assertEqual(config["zupt_only_at_beginning"], "true")
        # integer entries stay integers, real entries have a decimal point or exponent
        for key, default in openvins.DEFAULTS.items():
            if isinstance(default, bool) or isinstance(default, (str, list)):
                continue
            if isinstance(default, int):
                self.assertRegex(config[key], r"^-?\d+$", key)
            else:
                self.assertRegex(config[key], r"[.e]", key)
                float(config[key])

    def test_extrinsics_are_camera_to_imu(self):
        _, _, _, cams = self.write()
        for i, cam in enumerate(self.calib.cameras):
            T = np.array(cams[f"cam{i}"]["T_imu_cam"])
            self.assertEqual(T.shape, (4, 4))
            np.testing.assert_allclose(T, cam.T_imu_cam, rtol=0, atol=1e-15)
            # What OpenVINS derives from it (VioManagerOptions::print_and_load_state):
            # q_ItoC = rot_2_quat(R^T), p_IinC = -R^T t. A point of the IMU
            # frame must land in the camera frame of the calibration.
            R_ItoC = jpl_rotation(rot_2_quat_jpl(T[:3, :3].T))
            p_IinC = -T[:3, :3].T @ T[:3, 3]
            p_imu = np.array([0.3, -0.2, 1.7])
            expected = (np.linalg.inv(cam.T_imu_cam) @ np.append(p_imu, 1.0))[:3]
            np.testing.assert_allclose(R_ItoC @ p_imu + p_IinC, expected, atol=1e-12)

    def test_intrinsics_and_zero_distortion(self):
        _, _, _, cams = self.write()
        for i, cam in enumerate(self.calib.cameras):
            entry = cams[f"cam{i}"]
            self.assertEqual(numbers(entry["intrinsics"]), [cam.fx, cam.fy, cam.cx, cam.cy])
            self.assertEqual(entry["resolution"], "[640, 480]")
            self.assertEqual(numbers(entry["distortion_coeffs"]), [0.0] * 4)
            self.assertEqual(entry["distortion_model"], "radtan")
            self.assertEqual(entry["camera_model"], "pinhole")

    def test_time_offset_sign_and_override(self):
        _, _, _, cams = self.write()
        self.assertEqual(float(cams["cam0"]["timeshift_cam_imu"]), -0.0035)  # t_imu = t_cam + offset
        _, _, _, cams = self.write({"timeshift_cam_imu": "0.012"})
        self.assertEqual(float(cams["cam0"]["timeshift_cam_imu"]), 0.012)

    def test_imu_noise_and_scale(self):
        _, _, imu, _ = self.write()
        entry = imu["imu0"]
        self.assertEqual(float(entry["accelerometer_noise_density"]), 1.6e-2)
        self.assertEqual(float(entry["gyroscope_noise_density"]), 2.82e-4)
        self.assertEqual(float(entry["accelerometer_random_walk"]), 1.0e-3)
        self.assertEqual(float(entry["gyroscope_random_walk"]), 1.0e-4)
        self.assertEqual(entry["model"], "kalibr")
        np.testing.assert_array_equal(np.array(entry["Tw"]), np.eye(3))
        np.testing.assert_array_equal(np.array(entry["Ta"]), np.eye(3))
        np.testing.assert_array_equal(np.array(entry["R_IMUtoGYRO"]), np.eye(3))
        np.testing.assert_array_equal(np.array(entry["R_IMUtoACC"]), np.eye(3))
        np.testing.assert_array_equal(np.array(entry["Tg"]), np.zeros((3, 3)))
        _, _, imu, _ = self.write({"imu_noise_scale": "3"})
        self.assertAlmostEqual(float(imu["imu0"]["gyroscope_noise_density"]), 3 * 2.82e-4, places=15)
        self.assertAlmostEqual(float(imu["imu0"]["accelerometer_random_walk"]), 3.0e-3, places=15)

    def test_options(self):
        args, config, _, _ = self.write({
            "init_dyn_use": "false", "init_imu_thresh": "0.8", "init_window_time": "1.5",
            "try_zupt": "0", "max_slam": "75", "sigma_px": "1.5", "calib_cam_timeoffset": "true",
            "verbosity": "WARNING", "init_dyn_bias_g": "0.001,-0.002,0.0", "max_frames": "1000",
            "init_max_tracks": "0",
        })
        self.assertEqual(config["init_dyn_use"], "false")
        self.assertEqual(float(config["init_imu_thresh"]), 0.8)
        self.assertEqual(float(config["init_window_time"]), 1.5)
        self.assertEqual(config["try_zupt"], "false")
        self.assertEqual(config["max_slam"], "75")
        self.assertEqual(float(config["up_msckf_sigma_px"]), 1.5)
        self.assertEqual(float(config["up_slam_sigma_px"]), 1.5)
        self.assertEqual(config["calib_cam_timeoffset"], "true")
        self.assertEqual(config["verbosity"], "WARNING")
        self.assertEqual(numbers(config["init_dyn_bias_g"]), [0.001, -0.002, 0.0])
        self.assertEqual(args[2:], ["--max-frames", "1000", "--init-max-tracks", "0"])
        self.assertNotIn("max_frames", config)

    def test_bad_options_are_errors(self):
        for options in ({"init_dyn_usee": "true"}, {"max_cameras": "1"}, {"max_slam": "many"},
                        {"try_zupt": "maybe"}, {"use_aruco": "true"}, {"use_mask": "true"},
                        {"init_max_features": "5"}, {"verbosity": "LOUD"}, {"imu_noise_scale": "0"},
                        {"init_dyn_use": "false", "init_imu_thresh": "0"}, {"max_frames": "-3"},
                        {"init_dyn_bias_a": "1,2"}, {"sigma_px": "nan"}):
            with self.assertRaises(ValueError, msg=str(options)):
                self.write(options)

    def test_single_camera_calibration(self):
        self.calib.cameras = self.calib.cameras[:1]
        _, config, _, cams = self.write()
        self.assertEqual(config["max_cameras"], "1")
        self.assertEqual(sorted(cams), ["cam0"])
        self.assertEqual(cams["cam0"]["cam_overlaps"], "[]")


class QuaternionConventionTest(unittest.TestCase):
    """Mirror of native/openvins/test_pose.cpp: the Hamilton quaternion of
    world_from_imu has the same numbers as OpenVINS's JPL quaternion q_GtoI."""

    def test_jpl_GtoI_equals_hamilton_ItoG(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            R_GtoI = jpl_rotation(q)
            np.testing.assert_allclose(R_GtoI @ R_GtoI.T, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(R_GtoI), 1.0, places=12)
            np.testing.assert_allclose(hamilton_rotation(q), R_GtoI.T, atol=1e-12)

    def test_known_attitude(self):
        # IMU frame = world frame turned by +90 degrees about world z.
        R_ItoG = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        q = np.array([0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)])
        np.testing.assert_allclose(hamilton_rotation(q), R_ItoG, atol=1e-12)
        np.testing.assert_allclose(jpl_rotation(q), R_ItoG.T, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
