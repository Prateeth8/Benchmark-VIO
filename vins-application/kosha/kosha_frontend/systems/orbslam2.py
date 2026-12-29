"""ORB-SLAM2 (monocular, camera 0, no IMU).

Only camera 0 is used. ORB-SLAM2's stereo mode needs a rectified pair with
parallel optical axes; the two Aria cameras point about 75 degrees apart and
cannot be rectified to one, so stereo is not offered. A monocular trajectory
has no metric scale, hence ``ALIGN = "sim3"``.

``write_config`` writes two ORB-SLAM2 settings files, because it is not told
which front end the run uses:

* ``orbslam2_tracks.yaml`` for the default mode (tracks from files), and
* ``orbslam2_native.yaml`` for ``--native-frontend`` (ORB features).

``kosha_orbslam2`` picks the one that fits. The options (``--set key=value``)
are listed in ``OPTIONS`` and described in ``native/orbslam2/README.md``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

NAME = "orbslam2"
TITLE = "ORB-SLAM2"
CAMERAS = 1
USES_IMU = False
ESTIMATE_FRAME = "cam0"
ALIGN = "sim3"
UPSTREAM = "https://github.com/raulmur/ORB_SLAM2"

TRACKS_SETTINGS = "orbslam2_tracks.yaml"
NATIVE_SETTINGS = "orbslam2_native.yaml"

# ORB extractor of the native front end: the values of ORB-SLAM2's monocular
# examples for 640x480 images (Examples/Monocular/TUM1.yaml).
ORB_DEFAULTS = {
    "nfeatures": 1000,
    "scale_factor": 1.2,
    "nlevels": 8,
    "ini_fast": 20,
    "min_fast": 7,
}

# Options that only change the settings files.
_SETTINGS_OPTIONS = {
    "fps": float,           # Camera.fps; default: image rate of the sequence
    "nfeatures": int,       # ORBextractor.* of the native front end
    "scale_factor": float,
    "nlevels": int,
    "ini_fast": int,
    "min_fast": int,
}

# Options passed on to kosha_orbslam2 as "--key value". They are passed only
# when set: the defaults live in kosha_orbslam2.cc because some of them differ
# between the two front ends.
_RUNNER_OPTIONS = {
    "ini_min_keypoints": int,        # tracks 60, native 100 (upstream)
    "ini_min_matches": int,          # tracks 60, native 100 (upstream)
    "ini_min_map_points": int,       # tracks 50, native 100 (upstream)
    "min_inliers": int,              # 30 (upstream)
    "min_inliers_after_reloc": int,  # 50 (upstream)
    "reloc_min_inliers": int,        # tracks 30, native 50 (upstream)
    "track_sigma_px": float,         # 1.0; tracks only
    "max_lost_frames": int,          # tracks 10, native -1 (never give a map up)
    "max_frames": int,               # 0: all images
    "mapping_timeout_s": float,      # 60
    "segment": str,                  # longest | first | last
    "loop_closing": int,             # native only: 1
    "vocabulary": str,               # native only: path of ORBvoc.txt
}

OPTIONS = tuple(sorted(list(_SETTINGS_OPTIONS) + list(_RUNNER_OPTIONS)))


def _parse(options: Dict[str, str], key: str, kind, fallback):
    if key not in options:
        return fallback
    try:
        return kind(options[key])
    except (TypeError, ValueError):
        raise ValueError(f"orbslam2: option {key}={options[key]!r} is not a valid {kind.__name__}")


def camera_fps(calib, options: Dict[str, str]) -> float:
    """Camera.fps. ORB-SLAM2 uses it as a frame count: the longest stretch
    without a new keyframe, and how long the stricter inlier threshold holds
    after a relocalization. It must be at least 1."""
    fps = _parse(options, "fps", float, float(getattr(calib, "image_rate", 0.0) or 0.0))
    if not fps > 0.0:
        fps = 10.0  # LaMAria images arrive at 10 to 20 Hz
    return max(1.0, float(round(fps)))


def settings_text(calib, fps: float, orb: Dict[str, float], comment: str) -> str:
    """An ORB-SLAM2 settings file (OpenCV FileStorage YAML) for camera 0.

    The images are undistorted pinhole images, so the distortion is zero.
    Camera.bf is the stereo baseline times fx; it is not used in monocular
    mode and written as 0."""
    cam = calib.cameras[0]
    lines = [
        "%YAML:1.0",
        "",
        f"# {comment}",
        "# Written by kosha_frontend/systems/orbslam2.py; do not edit, it is rewritten per run.",
        "",
        f"Camera.fx: {float(cam.fx)!r}",
        f"Camera.fy: {float(cam.fy)!r}",
        f"Camera.cx: {float(cam.cx)!r}",
        f"Camera.cy: {float(cam.cy)!r}",
        "",
        "Camera.k1: 0.0",
        "Camera.k2: 0.0",
        "Camera.p1: 0.0",
        "Camera.p2: 0.0",
        "",
        f"Camera.width: {int(cam.width)}",
        f"Camera.height: {int(cam.height)}",
        "",
        f"Camera.fps: {float(fps)!r}",
        "Camera.bf: 0.0",
        "",
        "# 0: BGR, 1: RGB (the images are grayscale, so it is ignored)",
        "Camera.RGB: 0",
        "",
        f"ORBextractor.nFeatures: {int(orb['nfeatures'])}",
        f"ORBextractor.scaleFactor: {float(orb['scale_factor'])!r}",
        f"ORBextractor.nLevels: {int(orb['nlevels'])}",
        f"ORBextractor.iniThFAST: {int(orb['ini_fast'])}",
        f"ORBextractor.minThFAST: {int(orb['min_fast'])}",
        "",
    ]
    return "\n".join(lines)


def write_config(calib, input_dir, run_dir, options) -> List[str]:
    """Write the estimator's configuration files into run_dir.

    calib: kosha_frontend.calibration.Calibration; input_dir, run_dir:
    pathlib.Path; options: dict of str -> str from `--set key=value`.
    Returns the extra command-line arguments for kosha_orbslam2."""
    options = dict(options or {})
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    unknown = sorted(k for k in options if k not in _SETTINGS_OPTIONS and k not in _RUNNER_OPTIONS)
    if unknown:
        print(f"orbslam2: ignoring unknown option(s) {', '.join(unknown)}; known: {', '.join(OPTIONS)}",
              file=sys.stderr)

    fps = camera_fps(calib, options)

    orb = {key: _parse(options, key, _SETTINGS_OPTIONS[key], default)
           for key, default in ORB_DEFAULTS.items()}
    if orb["nfeatures"] < 1 or orb["nlevels"] < 1 or not orb["scale_factor"] > 1.0:
        raise ValueError("orbslam2: nfeatures and nlevels must be >= 1 and scale_factor > 1")

    native_path = run_dir / NATIVE_SETTINGS
    native_path.write_text(settings_text(
        calib, fps, orb, "ORB-SLAM2 monocular, camera 0, ORB front end (--native-frontend)"))

    # With tracks no ORB feature is extracted. Tracking still constructs its
    # extractor objects from these entries, and every frame is given one
    # level of scale 1 (KoshaTracks.cc), so the values only have to be valid.
    tracks_orb = dict(ORB_DEFAULTS, nlevels=1)
    tracks_path = run_dir / TRACKS_SETTINGS
    tracks_path.write_text(settings_text(
        calib, fps, tracks_orb,
        "ORB-SLAM2 monocular, camera 0, tracks from files (the ORBextractor entries are not used)"))

    args = ["--settings", str(tracks_path), "--settings-native", str(native_path)]
    for key in sorted(_RUNNER_OPTIONS):
        if key not in options:
            continue
        value = _parse(options, key, _RUNNER_OPTIONS[key], None)
        if key == "segment" and value not in ("longest", "first", "last"):
            raise ValueError("orbslam2: segment must be longest, first or last")
        if key == "track_sigma_px" and not value > 0.0:
            raise ValueError("orbslam2: track_sigma_px must be positive")
        args += [f"--{key}", str(options[key]).strip()]
    return args
