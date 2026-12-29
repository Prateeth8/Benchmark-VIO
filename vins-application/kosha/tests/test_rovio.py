"""Tests of kosha_frontend/systems/rovio.py: the ROVIO configuration files.

Run from the kosha folder:  python -m unittest tests.test_rovio -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from kosha_frontend import systems
from kosha_frontend.calibration import Calibration, Camera, quat_to_matrix
from kosha_frontend.systems import rovio

# Every entry of upstream cfg/rovio.info at commit 34735c0 (two cameras, no
# additional pose state). lightweight_filtering needs all entries that the
# filter registers; a binary built for one camera ignores Camera1.
UPSTREAM_ENTRIES = """
Common.doVECalibration Common.depthType Common.verbose Camera0.CalibrationFile Camera0.qCM_x
Camera0.qCM_y Camera0.qCM_z Camera0.qCM_w Camera0.MrMC_x Camera0.MrMC_y Camera0.MrMC_z
Camera1.CalibrationFile Camera1.qCM_x Camera1.qCM_y Camera1.qCM_z Camera1.qCM_w Camera1.MrMC_x
Camera1.MrMC_y Camera1.MrMC_z Init.State.pos_0 Init.State.pos_1 Init.State.pos_2 Init.State.vel_0
Init.State.vel_1 Init.State.vel_2 Init.State.acb_0 Init.State.acb_1 Init.State.acb_2
Init.State.gyb_0 Init.State.gyb_1 Init.State.gyb_2 Init.State.att_x Init.State.att_y
Init.State.att_z Init.State.att_w Init.Covariance.pos_0 Init.Covariance.pos_1 Init.Covariance.pos_2
Init.Covariance.vel_0 Init.Covariance.vel_1 Init.Covariance.vel_2 Init.Covariance.acb_0
Init.Covariance.acb_1 Init.Covariance.acb_2 Init.Covariance.gyb_0 Init.Covariance.gyb_1
Init.Covariance.gyb_2 Init.Covariance.vep Init.Covariance.att_0 Init.Covariance.att_1
Init.Covariance.att_2 Init.Covariance.vea ImgUpdate.updateVecNormTermination
ImgUpdate.maxNumIteration ImgUpdate.doPatchWarping ImgUpdate.doFrameVisualisation
ImgUpdate.visualizePatches ImgUpdate.useDirectMethod ImgUpdate.startLevel ImgUpdate.endLevel
ImgUpdate.nDetectionBuckets ImgUpdate.MahalanobisTh ImgUpdate.UpdateNoise.pix
ImgUpdate.UpdateNoise.int ImgUpdate.initCovFeature_0 ImgUpdate.initCovFeature_1
ImgUpdate.initCovFeature_2 ImgUpdate.initDepth ImgUpdate.startDetectionTh
ImgUpdate.scoreDetectionExponent ImgUpdate.penaltyDistance ImgUpdate.zeroDistancePenalty
ImgUpdate.statLocalQualityRange ImgUpdate.statLocalVisibilityRange
ImgUpdate.statMinGlobalQualityRange ImgUpdate.trackingUpperBound ImgUpdate.trackingLowerBound
ImgUpdate.minTrackedAndFreeFeatures ImgUpdate.removalFactor ImgUpdate.minRelativeSTScore
ImgUpdate.minAbsoluteSTScore ImgUpdate.minTimeBetweenPatchUpdate ImgUpdate.fastDetectionThreshold
ImgUpdate.alignConvergencePixelRange ImgUpdate.alignCoverageRatio ImgUpdate.alignMaxUniSample
ImgUpdate.patchRejectionTh ImgUpdate.alignmentHuberNormThreshold
ImgUpdate.alignmentGaussianWeightingSigma ImgUpdate.alignmentGradientExponent
ImgUpdate.useIntensityOffsetForAlignment ImgUpdate.useIntensitySqewForAlignment
ImgUpdate.removeNegativeFeatureAfterUpdate
ImgUpdate.maxUncertaintyToDepthRatioForDepthInitialization ImgUpdate.useCrossCameraMeasurements
ImgUpdate.doStereoInitialization ImgUpdate.noiseGainForOffCamera
ImgUpdate.discriminativeSamplingDistance ImgUpdate.discriminativeSamplingGain
ImgUpdate.MotionDetection.isEnabled ImgUpdate.MotionDetection.rateOfMovingFeaturesTh
ImgUpdate.MotionDetection.pixelCoordinateMotionTh
ImgUpdate.MotionDetection.minFeatureCountForNoMotionDetection
ImgUpdate.ZeroVelocityUpdate.UpdateNoise.vel_0 ImgUpdate.ZeroVelocityUpdate.UpdateNoise.vel_1
ImgUpdate.ZeroVelocityUpdate.UpdateNoise.vel_2 ImgUpdate.ZeroVelocityUpdate.MahalanobisTh0
ImgUpdate.ZeroVelocityUpdate.minNoMotionTime ImgUpdate.ZeroVelocityUpdate.isEnabled
Prediction.PredictionNoise.pos_0 Prediction.PredictionNoise.pos_1 Prediction.PredictionNoise.pos_2
Prediction.PredictionNoise.vel_0 Prediction.PredictionNoise.vel_1 Prediction.PredictionNoise.vel_2
Prediction.PredictionNoise.acb_0 Prediction.PredictionNoise.acb_1 Prediction.PredictionNoise.acb_2
Prediction.PredictionNoise.gyb_0 Prediction.PredictionNoise.gyb_1 Prediction.PredictionNoise.gyb_2
Prediction.PredictionNoise.vep Prediction.PredictionNoise.att_0 Prediction.PredictionNoise.att_1
Prediction.PredictionNoise.att_2 Prediction.PredictionNoise.vea Prediction.PredictionNoise.dep
Prediction.PredictionNoise.nor Prediction.MotionDetection.inertialMotionRorTh
Prediction.MotionDetection.inertialMotionAccTh PoseUpdate.UpdateNoise.pos_0
PoseUpdate.UpdateNoise.pos_1 PoseUpdate.UpdateNoise.pos_2 PoseUpdate.UpdateNoise.att_0
PoseUpdate.UpdateNoise.att_1 PoseUpdate.UpdateNoise.att_2 PoseUpdate.init_cov_IrIW
PoseUpdate.init_cov_qWI PoseUpdate.init_cov_MrMV PoseUpdate.init_cov_qVM PoseUpdate.pre_cov_IrIW
PoseUpdate.pre_cov_qWI PoseUpdate.pre_cov_MrMV PoseUpdate.pre_cov_qVM PoseUpdate.MahalanobisTh0
PoseUpdate.doVisualization PoseUpdate.enablePosition PoseUpdate.enableAttitude
PoseUpdate.noFeedbackToRovio PoseUpdate.doInertialAlignmentAtStart PoseUpdate.timeOffset
PoseUpdate.useOdometryCov PoseUpdate.qVM_x PoseUpdate.qVM_y PoseUpdate.qVM_z PoseUpdate.qVM_w
PoseUpdate.MrMV_x PoseUpdate.MrMV_y PoseUpdate.MrMV_z PoseUpdate.qWI_x PoseUpdate.qWI_y
PoseUpdate.qWI_z PoseUpdate.qWI_w PoseUpdate.IrIW_x PoseUpdate.IrIW_y PoseUpdate.IrIW_z
VelocityUpdate.UpdateNoise.vel_0 VelocityUpdate.UpdateNoise.vel_1 VelocityUpdate.UpdateNoise.vel_2
VelocityUpdate.MahalanobisTh0 VelocityUpdate.qAM_x VelocityUpdate.qAM_y VelocityUpdate.qAM_z
VelocityUpdate.qAM_w
""".split()


def rot(axis, angle):
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def make_calib(num_cams=2):
    T0 = np.eye(4)
    T0[:3, :3] = rot([0.3, -0.5, 0.8], 1.1)
    T0[:3, 3] = [0.01, -0.02, 0.03]
    T1 = np.eye(4)
    T1[:3, :3] = T0[:3, :3] @ rot([0, 1, 0], np.radians(75.0))
    T1[:3, 3] = [0.11, -0.02, 0.04]
    cams = [Camera(241.5, 242.25, 318.75, 239.5, 640, 480, T0), Camera(240.5, 240.75, 320.25, 241.0, 640, 480, T1)]
    return Calibration(cameras=cams[:num_cams], acc_noise=1.6e-2, gyr_noise=2.82e-4, acc_walk=1.0e-3,
                       gyr_walk=1.0e-4, imu_rate=1000.0, image_rate=10.0, info={"source": "test"})


def parse_info(text):
    """Leaves of a Boost INFO file as {'Section.entry': 'value'} (no includes)."""
    lines = [line.split(";")[0].strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    out, stack = {}, []
    for i, line in enumerate(lines):
        if line == "{":
            continue
        if line == "}":
            stack.pop()
            continue
        name, _, value = line.partition(" ")
        if i + 1 < len(lines) and lines[i + 1] == "{":
            stack.append(name)
        else:
            assert ".".join(stack + [name]) not in out, f"duplicate entry {name}"
            out[".".join(stack + [name])] = value.strip().strip('"')
    assert not stack, "unbalanced braces"
    return out


def write(calib, options=None):
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "run"
        args = rovio.write_config(calib, Path(tmp) / "input", run_dir, options or {})
        files = {p.name: p.read_text() for p in run_dir.iterdir()}
    return args, files, run_dir


class ModuleContract(unittest.TestCase):
    def test_declaration(self):
        module = systems.load("rovio")
        self.assertEqual(module.NAME, "rovio")
        self.assertEqual(module.CAMERAS, 1)
        self.assertTrue(module.USES_IMU)
        self.assertEqual(module.ESTIMATE_FRAME, "imu")
        self.assertEqual(module.ALIGN, "se3")

    def test_files_and_arguments(self):
        args, files, _ = write(make_calib())
        self.assertEqual(sorted(files), ["rovio.info", "rovio_cam0.yaml", "rovio_cam1.yaml", "rovio_native.info"])
        self.assertTrue(all(isinstance(a, str) for a in args))
        self.assertEqual(args[args.index("--cameras") + 1], "1")
        self.assertEqual(args[args.index("--min-track-age") + 1], "1")
        self.assertEqual(float(args[args.index("--init-window") + 1]), 0.2)
        self.assertNotIn("--max-frames", args)
        self.assertEqual(len(args) % 2, 0)  # "--key value" pairs, as kosha::parse_args expects

    def test_one_camera_calibration(self):
        _, files, _ = write(make_calib(1))
        self.assertNotIn("rovio_cam1.yaml", files)
        self.assertNotIn("Camera1.qCM_w", parse_info(files["rovio.info"]))


class Extrinsics(unittest.TestCase):
    def test_qcm_is_rotation_from_imu_to_camera(self):
        calib = make_calib()
        for cam in calib.cameras:
            q_wxyz, t = rovio.camera_extrinsics(cam.T_imu_cam)
            R_cm = quat_to_matrix([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])  # Hamilton
            np.testing.assert_allclose(R_cm, cam.T_imu_cam[:3, :3].T, atol=1e-12)
            np.testing.assert_allclose(t, cam.T_imu_cam[:3, 3])
            # a point seen by the camera, placed in the IMU frame the ROVIO way
            # (MrMP = MrMC + qCM^-1 CrCP), must agree with T_imu_cam
            p_cam = np.array([0.3, -0.2, 2.0])
            np.testing.assert_allclose(t + R_cm.T @ p_cam, (cam.T_imu_cam @ np.append(p_cam, 1.0))[:3], atol=1e-12)

    def test_convention_against_upstream_euroc(self):
        # T_BS of EuRoC cam0 (quoted in upstream cfg/euroc_cam0.yaml) and the
        # qCM / MrMC of upstream cfg/rovio.info. Upstream's numbers come from
        # another calibration run, hence the loose tolerance; a wrong
        # convention (inverse rotation) would differ by 1.4 in qCM_z.
        T = np.array([[0.0148655429818, -0.999880929698, 0.00414029679422, -0.0216401454975],
                      [0.999557249008, 0.0149672133247, 0.025715529948, -0.064676986768],
                      [-0.0257744366974, 0.00375618835797, 0.999660727178, 0.00981073058949],
                      [0.0, 0.0, 0.0, 1.0]])
        q_wxyz, t = rovio.camera_extrinsics(T)
        np.testing.assert_allclose(q_wxyz, [0.712115587266, 0.00666398307551, -0.0079168224269, -0.701985972528],
                                   atol=0.02)
        np.testing.assert_allclose(t, [-0.0111674199187, -0.0574640920022, 0.0207586947896], atol=0.02)

    def test_info_holds_the_extrinsics(self):
        calib = make_calib()
        _, files, _ = write(calib)
        for name in ("rovio.info", "rovio_native.info"):
            info = parse_info(files[name])
            for i, cam in enumerate(calib.cameras):
                q = [float(info[f"Camera{i}.qCM_{c}"]) for c in "xyzw"]
                np.testing.assert_allclose(quat_to_matrix(q), cam.T_imu_cam[:3, :3].T, atol=1e-12)
                t = [float(info[f"Camera{i}.MrMC_{c}"]) for c in "xyz"]
                np.testing.assert_allclose(t, cam.T_imu_cam[:3, 3])


class InfoFiles(unittest.TestCase):
    def test_every_upstream_entry_is_present(self):
        self.assertEqual(len(UPSTREAM_ENTRIES), 174)
        _, files, _ = write(make_calib())
        for name in ("rovio.info", "rovio_native.info"):
            info = parse_info(files[name])
            self.assertEqual(sorted(info), sorted(UPSTREAM_ENTRIES), name)
            for key, value in info.items():
                self.assertNotEqual(value, "", f"{name}: {key} has no value")

    def test_modes(self):
        _, files, _ = write(make_calib())
        tracks, native = parse_info(files["rovio.info"]), parse_info(files["rovio_native.info"])
        self.assertEqual(tracks["ImgUpdate.useDirectMethod"], "false")
        self.assertEqual(native["ImgUpdate.useDirectMethod"], "true")
        self.assertEqual(float(tracks["ImgUpdate.minAbsoluteSTScore"]), 0.0)
        self.assertEqual(float(native["ImgUpdate.minAbsoluteSTScore"]), 5.0)
        self.assertEqual(tracks["ImgUpdate.doPatchWarping"], "false")
        self.assertEqual(native["ImgUpdate.doPatchWarping"], "true")
        differing = sorted(k for k in tracks if tracks[k] != native[k])
        self.assertEqual(differing, ["ImgUpdate.doPatchWarping", "ImgUpdate.minAbsoluteSTScore",
                                     "ImgUpdate.useDirectMethod"])
        for info in (tracks, native):
            self.assertEqual(info["ImgUpdate.doFrameVisualisation"], "false")
            self.assertEqual(info["ImgUpdate.visualizePatches"], "false")
            self.assertEqual(info["Common.doVECalibration"], "false")
            self.assertEqual(info["Common.depthType"], "1")
            self.assertAlmostEqual(float(info["ImgUpdate.UpdateNoise.pix"]), 2.25)
            self.assertAlmostEqual(float(info["ImgUpdate.UpdateNoise.int"]), 400.0)
            self.assertLess(int(info["ImgUpdate.endLevel"]), int(info["ImgUpdate.startLevel"]))
            self.assertLess(int(info["ImgUpdate.startLevel"]), 4)  # ROVIO_NLEVELS of the build

    def test_prediction_noise_is_the_squared_density(self):
        calib = make_calib()
        _, files, _ = write(calib)
        info = parse_info(files["rovio.info"])
        for i in range(3):
            self.assertAlmostEqual(float(info[f"Prediction.PredictionNoise.vel_{i}"]), calib.acc_noise ** 2)
            self.assertAlmostEqual(float(info[f"Prediction.PredictionNoise.att_{i}"]), calib.gyr_noise ** 2)
            self.assertAlmostEqual(float(info[f"Prediction.PredictionNoise.acb_{i}"]), calib.acc_walk ** 2)
            self.assertAlmostEqual(float(info[f"Prediction.PredictionNoise.gyb_{i}"]), calib.gyr_walk ** 2)
        _, files, _ = write(calib, {"imu_noise_scale": "3"})
        scaled = parse_info(files["rovio.info"])
        self.assertAlmostEqual(float(scaled["Prediction.PredictionNoise.vel_0"]), 9 * calib.acc_noise ** 2)
        self.assertAlmostEqual(float(scaled["Prediction.PredictionNoise.gyb_2"]), 9 * calib.gyr_walk ** 2)

    def test_calibration_file_entry(self):
        _, files, run_dir = write(make_calib())
        text = files["rovio.info"]
        line = [l for l in text.splitlines() if "CalibrationFile" in l][0]
        self.assertIn('"', line)  # quoted, so that a path with spaces or ';' survives the parser
        info = parse_info(text)
        self.assertEqual(Path(info["Camera0.CalibrationFile"]), (run_dir / "rovio_cam0.yaml").resolve())
        self.assertTrue(Path(info["Camera0.CalibrationFile"]).is_absolute())


class CameraFile(unittest.TestCase):
    def test_layout_read_by_rovio_camera_load(self):
        calib = make_calib()
        _, files, _ = write(calib)
        text = files["rovio_cam0.yaml"]
        cam = calib.cameras[0]
        self.assertIn("distortion_model: plumb_bob", text)
        lines = text.splitlines()
        data = [l for l in lines if l.strip().startswith("data:")]
        K = [float(v) for v in data[0].split("[")[1].rstrip("]").split(",")]
        self.assertEqual(K, [cam.fx, 0.0, cam.cx, 0.0, cam.fy, cam.cy, 0.0, 0.0, 1.0])
        D = [float(v) for v in data[1].split("[")[1].rstrip("]").split(",")]
        self.assertEqual(D, [0.0] * 5)  # loadRadtan reads indices 0..4
        self.assertLess(lines.index("camera_matrix:"), lines.index(data[0]))
        self.assertLess(lines.index("distortion_coefficients:"), lines.index(data[1]))
        self.assertIn("image_width: 640", text)
        self.assertIn("image_height: 480", text)


class Options(unittest.TestCase):
    def test_options(self):
        args, files, _ = write(make_calib(), {
            "pixel_noise": "2", "mahalanobis_th": "5.99", "min_track_age": "3", "init_depth": "0.5",
            "init_window": "0", "ve_calibration": "true", "max_frames": "1000", "cameras": "2",
            "intensity_noise": "10"})
        info = parse_info(files["rovio.info"])
        self.assertAlmostEqual(float(info["ImgUpdate.UpdateNoise.pix"]), 4.0)
        self.assertAlmostEqual(float(info["ImgUpdate.UpdateNoise.int"]), 100.0)
        self.assertAlmostEqual(float(info["ImgUpdate.MahalanobisTh"]), 5.99)
        self.assertAlmostEqual(float(info["ImgUpdate.initDepth"]), 0.5)
        self.assertEqual(info["Common.doVECalibration"], "true")
        self.assertEqual(args[args.index("--cameras") + 1], "2")
        self.assertEqual(args[args.index("--min-track-age") + 1], "3")
        self.assertEqual(float(args[args.index("--init-window") + 1]), 0.0)
        self.assertEqual(args[args.index("--max-frames") + 1], "1000")

    def test_info_override(self):
        _, files, _ = write(make_calib(), {"info.ImgUpdate.penaltyDistance": "60",
                                           "info.ImgUpdate.UpdateNoise.pix": "3"})
        for name in ("rovio.info", "rovio_native.info"):
            info = parse_info(files[name])
            self.assertEqual(info["ImgUpdate.penaltyDistance"], "60")
            self.assertEqual(info["ImgUpdate.UpdateNoise.pix"], "3")

    def test_rejected_options(self):
        calib = make_calib()
        for bad in ({"pixelnoise": "1"}, {"info.ImgUpdate.noSuchEntry": "1"}, {"info.NoSection.x": "1"},
                    {"info.ImgUpdate.UpdateNoise": "1"}, {"cameras": "3"}, {"pixel_noise": "0"},
                    {"ve_calibration": "maybe"}, {"min_track_age": "-1"}):
            with self.assertRaises(ValueError, msg=str(bad)):
                write(calib, bad)
        with self.assertRaises(ValueError):
            write(make_calib(1), {"cameras": "2"})


if __name__ == "__main__":
    unittest.main()
