"""DM-VIO (monocular direct sparse odometry + IMU; camera 0 and the IMU).

``write_config`` writes the three files DM-VIO reads:

* ``camera.txt``: DSO's camera file for an undistorted pinhole image
  (``Pinhole fx fy cx cy 0`` / input size / ``none`` or the output camera /
  output size). DSO builds an image pyramid by halving the image, so the
  width and height have to be divisible by a power of two; if they are not,
  the file asks DSO's undistorter for a centred crop (no resampling) and the
  runner is told the crop offset, which it subtracts from the track positions.
* ``camchain.yaml``: ``cam0/T_cam_imu``, the transform that maps a point in the
  IMU frame into the camera frame (Kalibr's convention; the inverse of
  ``Calibration.T_i_c(0)``).
* ``settings.yaml``: the IMU noise values and any ``dmvio.<name>`` setting.

DM-VIO's IMU noise values are not the sensor's noise densities: its shipped
configurations use densities about 100 times larger (EuRoC: 0.2 against the
2.0e-3 of the ADIS16448 data sheet), because they are balanced against the
weight of the photometric error. The default here is therefore the set
DM-VIO ships for TUM-VI (a consumer-grade BMI160, the same class of sensor as
the IMUs of the Aria glasses), which its README recommends as the first thing
to try. ``--set imu_noise=calib`` uses the values of the calibration instead,
multiplied by ``imu_noise_factor`` / ``imu_walk_factor``.

The options (``--set key=value``) are listed in ``OPTIONS`` and described in
``native/dmvio/README.md``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

NAME = "dmvio"
TITLE = "DM-VIO"
CAMERAS = 1
USES_IMU = True
ESTIMATE_FRAME = "imu"
ALIGN = "se3"
UPSTREAM = "https://github.com/lukasvst/dm-vio"

CAMERA_FILE = "camera.txt"
CAMCHAIN_FILE = "camchain.yaml"
SETTINGS_FILE = "settings.yaml"

# dso/util/settings.h: PYR_LEVELS; dso/util/globalCalib.cpp: the pyramid stops
# when a level has at most this many pixels.
MAX_PYRAMID_LEVELS = 6
PYRAMID_STOP_PIXELS = 5000

# IMU noise sets of DM-VIO's own configuration files (configs/tumvi.yaml,
# configs/euroc.yaml): accelerometer and gyroscope noise density,
# accelerometer and gyroscope bias random walk.
IMU_NOISE_SETS = {
    "tumvi": (0.224, 0.01280, 0.0430, 0.00110),
    "euroc": (0.2, 0.016968, 0.003, 0.000019393),
}
# configs/*.yaml: the same value in all of them.
INTEGRATION_SIGMA = 0.316227

CANDIDATES = ("tracks", "tracks+gradient", "gradient")

# Options that change the configuration files.
_CONFIG_OPTIONS = {
    "imu_noise": str,            # tumvi (default) | euroc | calib
    "imu_noise_factor": float,   # with imu_noise=calib: factor on the two noise densities
    "imu_walk_factor": float,    # with imu_noise=calib: factor on the two bias random walks
    "integration_sigma": float,  # GTSAM integration covariance, default 0.316227
}

# Options passed on to kosha_dmvio as "--key value", only when set (the
# defaults live in kosha_dmvio.cpp).
_RUNNER_OPTIONS = {
    "candidates": str,        # tracks (default) | tracks+gradient | gradient
    "motion_prior": int,      # 1 (default) | 0
    "track_neighbors": int,   # 4: extra candidate pixels per track, 0 to 4
    "track_window": int,      # 8: they lie within this many pixels of the track
    "track_min_grad": float,  # 10: and need at least this gradient magnitude
    "min_track_points": int,  # 0: below this, a keyframe uses the pixel selector
    "mode": int,              # 1: DSO photometric mode (1 or 2 without calibration)
    "max_frames": int,        # 0: all images
    "quiet": int,             # 1: DM-VIO prints little
}

OPTIONS = tuple(sorted(list(_CONFIG_OPTIONS) + list(_RUNNER_OPTIONS)))
# Any other DM-VIO setting: --set dmvio.<name>=<value> is written to
# settings.yaml as "<name>: <value>".
PASSTHROUGH_PREFIX = "dmvio."


def _parse(options: Dict[str, str], key: str, kind, fallback):
    if key not in options:
        return fallback
    try:
        return kind(options[key])
    except (TypeError, ValueError):
        raise ValueError(f"dmvio: option {key}={options[key]!r} is not a valid {kind.__name__}")


def pyramid_levels(width: int, height: int) -> int:
    """Number of pyramid levels dso::setGlobalCalib uses for an image size."""
    w, h, levels = int(width), int(height), 1
    while w % 2 == 0 and h % 2 == 0 and w * h > PYRAMID_STOP_PIXELS and levels < MAX_PYRAMID_LEVELS:
        w //= 2
        h //= 2
        levels += 1
    return levels


def output_size(width: int, height: int) -> Tuple[int, int]:
    """Largest size not above (width, height) that DSO can halve until the
    coarsest level has at most PYRAMID_STOP_PIXELS pixels."""
    halvings, pixels = 0, float(width * height)
    while pixels > PYRAMID_STOP_PIXELS and halvings < MAX_PYRAMID_LEVELS - 1:
        pixels /= 4.0
        halvings += 1
    step = 2 ** halvings
    return (int(width) // step) * step, (int(height) // step) * step


def camera_text(cam) -> Tuple[str, int, int]:
    """camera.txt for camera `cam`, and the crop offset (x, y) in pixels.

    Pixel coordinates have their origin at the centre of the top-left pixel in
    the track files and in DSO alike, so fx, fy, cx, cy are written as they
    are. Without a crop the third line is ``none`` (DSO then passes the image
    through). With a crop the third line is the output camera in DSO's
    relative format, which it converts with K(0,2) = value * width - 0.5."""
    w, h = int(cam.width), int(cam.height)
    wo, ho = output_size(w, h)
    if wo < 64 or ho < 64:
        raise ValueError(f"dmvio: a {w} x {h} image is too small for DSO's image pyramid")
    first = f"Pinhole {float(cam.fx)!r} {float(cam.fy)!r} {float(cam.cx)!r} {float(cam.cy)!r} 0"
    if float(cam.cx) < 1.0 and float(cam.cy) < 1.0:
        raise ValueError("dmvio: cx and cy below 1 would be read by DSO as relative values")
    ox, oy = (w - wo) // 2, (h - ho) // 2
    if (wo, ho) == (w, h):
        third = "none"
    else:
        third = (f"{float(cam.fx) / wo!r} {float(cam.fy) / ho!r} "
                 f"{(float(cam.cx) - ox + 0.5) / wo!r} {(float(cam.cy) - oy + 0.5) / ho!r} 0")
    return "\n".join([first, f"{w} {h}", third, f"{wo} {ho}"]) + "\n", ox, oy


def camchain_text(T_cam_imu: np.ndarray) -> str:
    """camchain.yaml as dmvio::IMUCalibration::loadFromFile reads it: only
    cam0/T_cam_imu, a list of four rows."""
    T = np.asarray(T_cam_imu, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError("dmvio: T_cam_imu must be 4x4")
    lines = ["cam0:", "  T_cam_imu:"]
    for row in T:
        lines.append("  - [" + ", ".join(repr(float(v)) for v in row) + "]")
    return "\n".join(lines) + "\n"


def imu_noise(calib, options: Dict[str, str]) -> Tuple[str, Tuple[float, float, float, float]]:
    """(name of the set, (acc noise, gyr noise, acc walk, gyr walk))."""
    name = _parse(options, "imu_noise", str, "tumvi").strip().lower()
    if name in IMU_NOISE_SETS:
        return name, IMU_NOISE_SETS[name]
    if name != "calib":
        raise ValueError(f"dmvio: imu_noise must be tumvi, euroc or calib, not {name!r}")
    fn = _parse(options, "imu_noise_factor", float, 1.0)
    fw = _parse(options, "imu_walk_factor", float, 1.0)
    if not (fn > 0.0 and fw > 0.0):
        raise ValueError("dmvio: imu_noise_factor and imu_walk_factor must be positive")
    return name, (fn * float(calib.acc_noise), fn * float(calib.gyr_noise),
                  fw * float(calib.acc_walk), fw * float(calib.gyr_walk))


def settings_text(calib, options: Dict[str, str]) -> str:
    """settings.yaml: the entries dmvio::SettingsUtil reads by name."""
    name, (an, gn, aw, gw) = imu_noise(calib, options)
    sigma = _parse(options, "integration_sigma", float, INTEGRATION_SIGMA)
    for value in (an, gn, aw, gw, sigma):
        if not (np.isfinite(value) and value > 0.0):
            raise ValueError("dmvio: the IMU noise values must be positive")
    lines = [
        "# Written by kosha_frontend/systems/dmvio.py; it is rewritten per run.",
        f"# IMU noise set: {name} (DM-VIO's values are inflated sensor densities, see systems/dmvio.py)",
        f"accelerometer_noise_density: {an!r}",
        f"gyroscope_noise_density: {gn!r}",
        f"accelerometer_random_walk: {aw!r}",
        f"gyroscope_random_walk: {gw!r}",
        f"integration_sigma: {sigma!r}",
    ]
    reserved = {"accelerometer_noise_density", "gyroscope_noise_density", "accelerometer_random_walk",
                "gyroscope_random_walk", "integration_sigma"}
    extra = sorted(k for k in options if k.startswith(PASSTHROUGH_PREFIX))
    if extra:
        lines.append("# from --set dmvio.<name>=<value>")
    for key in extra:
        setting = key[len(PASSTHROUGH_PREFIX):].strip()
        value = str(options[key]).strip()
        if not setting or not value or any(c in setting + value for c in ":#\n\r{}[],&*!|>'\"%@`"):
            raise ValueError(f"dmvio: cannot write {key}={options[key]!r} to settings.yaml")
        if setting in reserved:
            lines = [line for line in lines if not line.startswith(setting + ":")]
        lines.append(f"{setting}: {value}")
    return "\n".join(lines) + "\n"


def write_config(calib, input_dir, run_dir, options) -> List[str]:
    """Write the estimator's configuration files into run_dir.

    calib: kosha_frontend.calibration.Calibration; input_dir, run_dir:
    pathlib.Path; options: dict of str -> str from `--set key=value`.
    Returns the extra command-line arguments for kosha_dmvio."""
    options = dict(options or {})
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    unknown = sorted(k for k in options if k not in _CONFIG_OPTIONS and k not in _RUNNER_OPTIONS
                     and not k.startswith(PASSTHROUGH_PREFIX))
    if unknown:
        print(f"dmvio: ignoring unknown option(s) {', '.join(unknown)}; known: {', '.join(OPTIONS)}, "
              f"and {PASSTHROUGH_PREFIX}<DM-VIO setting>", file=sys.stderr)

    camera, crop_x, crop_y = camera_text(calib.cameras[0])
    camera_path = run_dir / CAMERA_FILE
    camera_path.write_text(camera)

    T_cam_imu = np.linalg.inv(np.asarray(calib.T_i_c(0), dtype=np.float64))
    camchain_path = run_dir / CAMCHAIN_FILE
    camchain_path.write_text(camchain_text(T_cam_imu))

    settings_path = run_dir / SETTINGS_FILE
    settings_path.write_text(settings_text(calib, options))

    args = ["--camera", str(camera_path), "--camchain", str(camchain_path), "--settings", str(settings_path),
            "--crop_x", str(crop_x), "--crop_y", str(crop_y)]
    for key in sorted(_RUNNER_OPTIONS):
        if key not in options:
            continue
        value = _parse(options, key, _RUNNER_OPTIONS[key], None)
        if key == "candidates" and value not in CANDIDATES:
            raise ValueError(f"dmvio: candidates must be one of {', '.join(CANDIDATES)}")
        if key == "mode" and value not in (1, 2):
            raise ValueError("dmvio: mode must be 1 or 2 (there is no photometric calibration)")
        if key == "track_neighbors" and not 0 <= value <= 4:
            raise ValueError("dmvio: track_neighbors must be 0 to 4")
        if key == "track_window" and value < 1:
            raise ValueError("dmvio: track_window must be at least 1")
        args += [f"--{key}", str(options[key]).strip()]
    return args
