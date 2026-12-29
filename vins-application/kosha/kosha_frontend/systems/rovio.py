"""ROVIO (https://github.com/ethz-asl/rovio): monocular camera + IMU, iterated
EKF with robocentric landmarks.

``write_config`` writes into the run folder

* ``rovio_cam0.yaml`` (and ``rovio_cam1.yaml``): the camera files that
  ``rovio::Camera::load`` reads (pinhole camera matrix, ``plumb_bob`` model
  with zero coefficients: the LaMAria images are undistorted);
* ``rovio.info``: the filter configuration used with the track files. The
  innovation is the reprojection error (``useDirectMethod false``), the
  measured pixel being the track record;
* ``rovio_native.info``: the configuration used with ``--native-frontend``
  (FAST corners, patch alignment and the photometric innovation of upstream).

Both files start from ``cfg/rovio.info`` of upstream and differ from it only
in the entries listed in ``native/rovio/README.md``. The runner picks the file
that fits its mode.

Conventions (checked against rovio/FilterStates.hpp, RovioFilter.hpp and
kindr 1.x, whose RotationQuaternion is an Eigen (Hamilton) quaternion and
whose ``rotate(v)`` is ``R(q) v``):

* ``calib.cameras[i].T_imu_cam`` maps a point of the camera frame into the
  IMU frame: ``p_imu = R_ic p_cam + t_ic``.
* ROVIO calls the IMU frame M and the camera frame C. ``qCM`` "maps IMU
  coordinates to camera coordinates" (``v_C = qCM.rotate(v_M)``), so its
  rotation matrix is ``R_CM = R_ic^T`` and the entries ``qCM_w, qCM_x, qCM_y,
  qCM_z`` are the Hamilton quaternion of ``R_ic^T``.
* ``MrMC`` is the vector from the IMU to the camera expressed in the IMU
  frame (``WrWC = WrWM + qWM.rotate(MrMC)``), that is ``t_ic``.
* The entries of ``Prediction.PredictionNoise`` are continuous-time variances:
  ImuPrediction::jacNoise scales the noise by ``sqrt(dt)``, so the covariance
  grows by ``value * dt``. ``vel`` therefore is the square of the
  accelerometer noise density [m^2/s^3], ``att`` the square of the gyroscope
  noise density [rad^2/s], ``acb`` / ``gyb`` the squares of the bias random
  walks.
* Gravity is fixed in ROVIO to (0, 0, -9.81) in the world frame (z up).

Options (``--set key=value``): see ``OPTIONS`` below and the README.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Dict, List

import numpy as np

from ..calibration import matrix_to_quat

NAME = "rovio"
TITLE = "ROVIO"
CAMERAS = 1
USES_IMU = True
ESTIMATE_FRAME = "imu"
ALIGN = "se3"
UPSTREAM = "https://github.com/ethz-asl/rovio"

# name -> (default, meaning). Values arrive as strings.
OPTIONS = OrderedDict([
    ("cameras", ("1", "cameras the filter uses; 2 needs a binary built with ROVIO_NCAM=2")),
    ("pixel_noise", ("1.5", "standard deviation of a track position [px] (track mode)")),
    ("intensity_noise", ("20", "standard deviation of the photometric error [intensity] (native mode)")),
    ("mahalanobis_th", ("9.21", "gate on the squared Mahalanobis distance of an image innovation (2 dof)")),
    ("min_track_age", ("1", "a feature is created only from a track seen in this many earlier images")),
    ("init_depth", ("0.25", "initial inverse depth of a new feature [1/m]")),
    ("init_window", ("0.2", "accelerometer averaging time for the initial attitude [s]; 0: one sample")),
    ("ve_calibration", ("false", "estimate the camera-IMU extrinsics online (upstream default: true)")),
    ("imu_noise_scale", ("1.0", "factor on the four IMU noise standard deviations")),
    ("max_frames", ("0", "stop after this many images (0: all)")),
])

INFO_PREFIX = "info."  # --set info.ImgUpdate.startLevel=3 overrides any entry of both info files


def camera_extrinsics(T_imu_cam: np.ndarray):
    """(qCM as w, x, y, z; MrMC) of ROVIO from T_imu_cam. See the module text."""
    T = np.asarray(T_imu_cam, dtype=np.float64)
    q_xyzw = matrix_to_quat(T[:3, :3].T)  # Hamilton quaternion of R_CM = R_ic^T
    q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
    return q_wxyz, T[:3, 3].copy()


def camera_yaml(cam, name: str) -> str:
    """Camera file in the layout of upstream cfg/euroc_cam0.yaml."""
    return (
        f"image_width: {cam.width}\n"
        f"image_height: {cam.height}\n"
        f"camera_name: {name}\n"
        "camera_matrix:\n"
        "  rows: 3\n"
        "  cols: 3\n"
        f"  data: [{cam.fx!r}, 0.0, {cam.cx!r}, 0.0, {cam.fy!r}, {cam.cy!r}, 0.0, 0.0, 1.0]\n"
        "distortion_model: plumb_bob\n"
        "distortion_coefficients:\n"
        "  rows: 1\n"
        "  cols: 5\n"
        "  data: [0.0, 0.0, 0.0, 0.0, 0.0]\n"
    )


def _fmt(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    return str(value)


def _bool(text: str) -> bool:
    t = str(text).strip().lower()
    if t in ("1", "true", "yes", "on"):
        return True
    if t in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"not a boolean: {text!r}")


def build_info(calib, camera_files: List[str], native: bool, opt: Dict[str, str]) -> "OrderedDict":
    """The filter configuration as a nested dict (section -> entries).

    Every entry of upstream cfg/rovio.info (commit in native/rovio/build.sh) is
    present: lightweight_filtering stops reading at the first entry it misses.
    """
    scale = float(opt["imu_noise_scale"])
    acc_var = (scale * calib.acc_noise) ** 2
    gyr_var = (scale * calib.gyr_noise) ** 2
    acb_var = (scale * calib.acc_walk) ** 2
    gyb_var = (scale * calib.gyr_walk) ** 2

    info = OrderedDict()
    info["Common"] = OrderedDict([
        ("doVECalibration", _bool(opt["ve_calibration"])),
        ("depthType", 1),  # inverse depth
        ("verbose", False),
    ])
    # Both cameras are written whenever the calibration has them; a binary
    # built for one camera does not read Camera1.
    for i, path in enumerate(camera_files):
        q_wxyz, t = camera_extrinsics(calib.cameras[i].T_imu_cam)
        info[f"Camera{i}"] = OrderedDict([
            ("CalibrationFile", '"' + str(path).replace("\\", "\\\\").replace('"', '\\"') + '"'),
            ("qCM_x", q_wxyz[1]), ("qCM_y", q_wxyz[2]), ("qCM_z", q_wxyz[3]), ("qCM_w", q_wxyz[0]),
            ("MrMC_x", t[0]), ("MrMC_y", t[1]), ("MrMC_z", t[2]),
        ])
    info["Init"] = OrderedDict([
        ("State", OrderedDict(
            [(f"pos_{i}", 0) for i in range(3)] + [(f"vel_{i}", 0) for i in range(3)]
            + [(f"acb_{i}", 0) for i in range(3)] + [(f"gyb_{i}", 0) for i in range(3)]
            + [("att_x", 0), ("att_y", 0), ("att_z", 0), ("att_w", 1)])),
        ("Covariance", OrderedDict(
            [(f"pos_{i}", 0.0001) for i in range(3)] + [(f"vel_{i}", 1.0) for i in range(3)]
            + [(f"acb_{i}", 4e-4) for i in range(3)] + [(f"gyb_{i}", 3e-4) for i in range(3)]
            + [("vep", 0.0001)] + [(f"att_{i}", 0.1) for i in range(3)] + [("vea", 0.01)])),
    ])
    img = OrderedDict([
        ("updateVecNormTermination", 1e-4),
        ("maxNumIteration", 20),
        # The patch warp only serves patch alignment; without it the in-frame
        # tests of the patches use the plain square.
        ("doPatchWarping", native),
        ("doFrameVisualisation", False),  # no display
        ("visualizePatches", False),
        ("useDirectMethod", native),  # false: reprojection innovation on the track pixel
        ("startLevel", 2),
        ("endLevel", 1),
        ("nDetectionBuckets", 100),
        ("MahalanobisTh", float(opt["mahalanobis_th"])),
        ("UpdateNoise", OrderedDict([
            ("pix", float(opt["pixel_noise"]) ** 2),  # variance of the reprojection error [px^2]
            ("int", float(opt["intensity_noise"]) ** 2),  # variance of the photometric error
        ])),
        ("initCovFeature_0", 0.5),
        ("initCovFeature_1", 1e-5),
        ("initCovFeature_2", 1e-5),
        ("initDepth", float(opt["init_depth"])),
        ("startDetectionTh", 0.8),
        ("scoreDetectionExponent", 0.25),
        ("penaltyDistance", 100),
        ("zeroDistancePenalty", 100),
        ("statLocalQualityRange", 10),
        ("statLocalVisibilityRange", 100),
        ("statMinGlobalQualityRange", 100),
        ("trackingUpperBound", 0.9),
        ("trackingLowerBound", 0.8),
        ("minTrackedAndFreeFeatures", 0.75),
        ("removalFactor", 1.1),
        ("minRelativeSTScore", 0.75),
        # Track mode: a track record is a candidate whatever its Shi-Tomasi
        # score is (the score still orders the candidates).
        ("minAbsoluteSTScore", 5.0 if native else 0.0),
        ("minTimeBetweenPatchUpdate", 1.0),
        ("fastDetectionThreshold", 5),
        ("alignConvergencePixelRange", 10),
        ("alignCoverageRatio", 2),
        ("alignMaxUniSample", 1),
        ("patchRejectionTh", 50.0),
        ("alignmentHuberNormThreshold", 10),
        ("alignmentGaussianWeightingSigma", -1),
        ("alignmentGradientExponent", 0.0),
        ("useIntensityOffsetForAlignment", True),
        ("useIntensitySqewForAlignment", True),
        ("removeNegativeFeatureAfterUpdate", True),
        ("maxUncertaintyToDepthRatioForDepthInitialization", 0.3),
        ("useCrossCameraMeasurements", True),
        ("doStereoInitialization", True),
        ("noiseGainForOffCamera", 10.0),
        ("discriminativeSamplingDistance", 0.02),
        ("discriminativeSamplingGain", 1.1),
        ("MotionDetection", OrderedDict([
            ("isEnabled", False),
            ("rateOfMovingFeaturesTh", 0.5),
            ("pixelCoordinateMotionTh", 1.0),
            ("minFeatureCountForNoMotionDetection", 5),
        ])),
        ("ZeroVelocityUpdate", OrderedDict([
            ("UpdateNoise", OrderedDict([("vel_0", 0.01), ("vel_1", 0.01), ("vel_2", 0.01)])),
            ("MahalanobisTh0", 7.689997599999999),
            ("minNoMotionTime", 1.0),
            ("isEnabled", False),
        ])),
    ])
    info["ImgUpdate"] = img
    info["Prediction"] = OrderedDict([
        ("PredictionNoise", OrderedDict(
            [(f"pos_{i}", 1e-4) for i in range(3)]
            + [(f"vel_{i}", acc_var) for i in range(3)]
            + [(f"acb_{i}", acb_var) for i in range(3)]
            + [(f"gyb_{i}", gyb_var) for i in range(3)]
            + [("vep", 1e-8)]
            + [(f"att_{i}", gyr_var) for i in range(3)]
            + [("vea", 1e-8), ("dep", 0.0001), ("nor", 0.00001)])),
        ("MotionDetection", OrderedDict([
            ("inertialMotionRorTh", 0.1),
            ("inertialMotionAccTh", 0.5),
        ])),
    ])
    # The pose and velocity updates are not fed; their entries must exist.
    info["PoseUpdate"] = OrderedDict([
        ("UpdateNoise", OrderedDict(
            [(f"pos_{i}", 0.01) for i in range(3)] + [(f"att_{i}", 0.01) for i in range(3)])),
        ("init_cov_IrIW", 1), ("init_cov_qWI", 1), ("init_cov_MrMV", 1), ("init_cov_qVM", 1),
        ("pre_cov_IrIW", 1e-4), ("pre_cov_qWI", 1e-4), ("pre_cov_MrMV", 1e-4), ("pre_cov_qVM", 1e-4),
        ("MahalanobisTh0", 12.6511204),
        ("doVisualization", False),
        ("enablePosition", True),
        ("enableAttitude", True),
        ("noFeedbackToRovio", True),
        ("doInertialAlignmentAtStart", True),
        ("timeOffset", 0.0),
        ("useOdometryCov", False),
        ("qVM_x", 0), ("qVM_y", 0), ("qVM_z", 0), ("qVM_w", 1),
        ("MrMV_x", 0), ("MrMV_y", 0), ("MrMV_z", 0),
        ("qWI_x", 0), ("qWI_y", 0), ("qWI_z", 0), ("qWI_w", 1),
        ("IrIW_x", 0), ("IrIW_y", 0), ("IrIW_z", 0),
    ])
    info["VelocityUpdate"] = OrderedDict([
        ("UpdateNoise", OrderedDict([("vel_0", 0.0001), ("vel_1", 0.0001), ("vel_2", 0.0001)])),
        ("MahalanobisTh0", 7.689997599999999),
        ("qAM_x", 0), ("qAM_y", 0), ("qAM_z", 0), ("qAM_w", 1),
    ])
    return info


def set_entry(info: "OrderedDict", path: str, value: str) -> None:
    """Override an existing entry, e.g. ``ImgUpdate.UpdateNoise.pix``."""
    node = info
    parts = path.split(".")
    for part in parts[:-1]:
        if not isinstance(node.get(part), dict):
            raise ValueError(f"rovio.info has no section '{part}' (option info.{path})")
        node = node[part]
    if parts[-1] not in node or isinstance(node[parts[-1]], dict):
        raise ValueError(f"rovio.info has no entry '{path}'")
    node[parts[-1]] = value


def render_info(info: "OrderedDict", header: str = "") -> str:
    """Text in Boost's INFO format (``key value`` lines, ``;`` starts a comment)."""
    lines = ["; " + h for h in header.splitlines()]

    def emit(node, depth):
        pad = "    " * depth
        for key, value in node.items():
            if isinstance(value, dict):
                lines.append(f"{pad}{key}")
                lines.append(pad + "{")
                emit(value, depth + 1)
                lines.append(pad + "}")
            else:
                lines.append(f"{pad}{key} {_fmt(value)}")

    emit(info, 0)
    return "\n".join(lines) + "\n"


def write_config(calib, input_dir, run_dir, options):
    """Write the estimator's configuration files into run_dir.

    calib: kosha_frontend.calibration.Calibration; input_dir, run_dir:
    pathlib.Path; options: dict of str -> str from `--set key=value`.
    Returns the extra command-line arguments for kosha_rovio."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    opt = {key: default for key, (default, _) in OPTIONS.items()}
    overrides = OrderedDict()
    for key, value in (options or {}).items():
        if key.startswith(INFO_PREFIX):
            overrides[key[len(INFO_PREFIX):]] = str(value)
        elif key in opt:
            opt[key] = str(value)
        else:
            raise ValueError(
                f"unknown ROVIO option {key!r}; known: {', '.join(OPTIONS)} and {INFO_PREFIX}<Section.entry>")

    cameras = int(opt["cameras"])
    if cameras not in (1, 2):
        raise ValueError("cameras must be 1 or 2")
    if cameras > calib.num_cams:
        raise ValueError(f"cameras={cameras} but the calibration has {calib.num_cams} camera(s)")
    for name in ("pixel_noise", "intensity_noise", "mahalanobis_th", "init_depth", "imu_noise_scale"):
        if not float(opt[name]) > 0.0:
            raise ValueError(f"{name} must be positive")
    if float(opt["init_window"]) < 0.0 or int(opt["min_track_age"]) < 0 or int(opt["max_frames"]) < 0:
        raise ValueError("init_window, min_track_age and max_frames must not be negative")

    camera_files = []
    for i in range(min(calib.num_cams, 2)):
        path = run_dir / f"rovio_cam{i}.yaml"
        path.write_text(camera_yaml(calib.cameras[i], f"cam{i}"))
        camera_files.append(str(path.resolve()))

    source = calib.info.get("source", "the prepared input") if isinstance(calib.info, dict) else "the prepared input"
    for native, name in ((False, "rovio.info"), (True, "rovio_native.info")):
        info = build_info(calib, camera_files, native, opt)
        for path, value in overrides.items():
            set_entry(info, path, value)
        header = (
            f"ROVIO configuration written by kosha_frontend/systems/rovio.py from {source}.\n"
            + ("Mode: --native-frontend (FAST corners, patch alignment, photometric innovation).\n" if native else
               "Mode: track files (reprojection innovation on the pixels of the track records).\n")
            + "qCM: Hamilton quaternion of R_CM = R_imu_cam^T (IMU coordinates -> camera coordinates).\n"
            "MrMC: translation of T_imu_cam (IMU -> camera, expressed in the IMU frame) [m].\n"
            "Prediction.PredictionNoise: continuous-time variances; vel = acc_noise^2, att = gyr_noise^2,\n"
            "acb = acc_walk^2, gyb = gyr_walk^2 (densities of calib.txt"
            + (f", scaled by {float(opt['imu_noise_scale']):g}" if float(opt["imu_noise_scale"]) != 1.0 else "")
            + ").\nUpdateNoise.pix [px^2] and UpdateNoise.int [intensity^2] are variances."
        )
        (run_dir / name).write_text(render_info(info, header))

    args = ["--cameras", str(cameras),
            "--min-track-age", str(int(opt["min_track_age"])),
            "--init-window", repr(float(opt["init_window"]))]
    if int(opt["max_frames"]) > 0:
        args += ["--max-frames", str(int(opt["max_frames"]))]
    return args
