# Adapter contract

How an estimator is attached to the shared DISK + LightGlue + MAGSAC++ front
end. Each estimator ("system") owns three things and nothing else:

| What | Where |
|---|---|
| native runner, patches, build script | `kosha/native/<system>/` |
| configuration writer (Python) | `kosha/kosha_frontend/systems/<system>.py` |
| unit test of the configuration writer | `kosha/tests/test_<system>.py` |

System names: `openvins`, `vins_fusion`, `orbslam2`, `rovio`, `envio`, `dmvio`.

## Data flow

```
<data-root>/<tag>/{cam0,cam1,imu0,calibration.json,gt/pose_gt.txt}      LaMAria, ASL layout
      │  scripts/prepare_sequence.py
      ▼
<run>/input/{images.csv, imu.csv, calib.txt, calibration.json, meta.json}
      │  scripts/make_tracks.py            DISK + LightGlue + MAGSAC++ (GPU), once per sequence
      ▼
<run>/tracks/{<timestamp_ns>.bin, frames.csv}
      │  scripts/run_estimator.py <system>   writes the system's config, starts kosha_<system>
      ▼
<run>/<system>/run/{estimate.txt, stats.txt, native.log, config files}
      │  scripts/evaluate_gt.py
      ▼
<run>/<system>/eval/{metrics.csv, trajectory_plot.png}
```

All six estimators read the same track files, so they are compared on
identical image measurements.

## Prepared input

* `images.csv`: `#timestamp_ns,cam0,cam1` then one row per image with absolute
  paths. Images are 8-bit grayscale PNG, undistorted **pinhole** images (no
  distortion coefficients). The two cameras are synchronized (one timestamp).
  Aria's two cameras point about 75 degrees apart: they are **not** a
  rectified pair and share only a strip of the view. An estimator must take
  the extrinsics as they are and must not assume parallel optical axes.
* `imu.csv`: `#timestamp_ns,wx,wy,wz,ax,ay,az`, rad/s and m/s^2, about 1000 Hz,
  increasing timestamps. The file starts before the first image and ends
  after the last one (1 s margin where the recording has it).
* `calib.txt`: see `kosha_frontend/calibration.py` (`Calibration.save_text`).
  `camN_T_imu_cam` is a row-major 4x4 that maps a point in the camera frame
  into the IMU frame. Noise values are continuous-time densities.
  `calibration.json` holds the same numbers for Python.

`native/common/kosha_io.hpp` reads all of it (and the track files) with the
standard library only.

## Track files

`<tracks>/<timestamp_ns>.bin`: records `int32 id, int32 cam, float32 x,
float32 y`. One id is one landmark across frames and cameras. Camera-0 records
come first; a camera-1 record is the stereo match of the camera-0 record with
the same id in the same file. Typically 150 to 300 camera-0 records per image
(new tracks start one per empty 40 px cell), of which a minority has a
camera-1 record. A track ends when its id is absent from an image; ids are
never reused.

`<tracks>/frames.csv`: per image the counts and the relative motion of camera
0 from the previous image (rotation and unit translation direction from the
MAGSAC++ essential matrix), for estimators that have no point features. See
`kosha_frontend/tracks_io.py`.

## The native runner

`$BUILD_ROOT/bin/kosha_<system>`, no ROS, no display:

```
kosha_<system> --input DIR --tracks DIR --output DIR [--native-frontend] [system options]
```

* Reads images, IMU and tracks from the folders above and feeds the estimator
  in time order, as fast as it can (offline; nothing may be dropped for being
  "late").
* **The estimator's own feature detection, tracking / matching and outlier
  rejection between images are replaced by the track files.** What that means
  for a given estimator is written down in `native/<system>/README.md`.
* `--native-frontend` (optional but wanted): run the estimator's original
  front end on the same input, as the reference the learned front end is
  compared with. `--tracks` is then not needed.
* Writes `DIR/estimate.txt`: `timestamp_ns tx ty tz qx qy qz qw`, one pose per
  processed image from the moment the estimator is initialized, timestamps
  equal to image timestamps of `images.csv`, increasing. The pose is
  world_from_imu, or world_from_cam0 for an estimator without IMU; the Python
  module says which (`ESTIMATE_FRAME`).
* Writes `DIR/stats.txt` (`key value` lines) with at least `frontend`
  (`disk_lightglue` or `native`), `frames` (images fed), `poses` (lines of
  estimate.txt), `track_observations` (track records handed to the estimator).
* Exit status 0 when it ran to the end, also with few poses; nonzero on an
  error, with the reason on stderr.

## The build script

`native/<system>/build.sh`, called by `scripts/setup_runpod.sh` with the
environment variables `BUILD_ROOT` (persistent folder for all systems), `JOBS`
and `KOSHA_DIR` (this `kosha/` folder):

* sources go to `$BUILD_ROOT/<system>/`: upstream is cloned at a **pinned
  commit**, then the patches in `native/<system>/patches/` are applied
  (`git apply`), or the runner is compiled against the unpatched sources;
* the binary is installed as `$BUILD_ROOT/bin/kosha_<system>`;
* running it again continues or skips what is done (`FORCE=1` rebuilds);
* `native/<system>/apt.txt` lists the Ubuntu packages it needs, one per line;
  the setup script installs them first. Libraries that are not packaged are
  built from source by `build.sh` under `$BUILD_ROOT/<system>/deps`.

It has to work on Ubuntu 22.04 and 24.04 (GCC 11 to 13, OpenCV 4.5 / 4.6,
Eigen 3.4, Boost 1.74 / 1.83, Ceres 2.0 / 2.2), without ROS and without an X
server.

## The Python module

`kosha_frontend/systems/<system>.py`:

```python
NAME = "openvins"            # the system name
TITLE = "OpenVINS"           # for tables
CAMERAS = 2                  # cameras of the rig the estimator uses: 1 or 2
USES_IMU = True
ESTIMATE_FRAME = "imu"       # frame of the poses in estimate.txt: "imu" or "cam0"
ALIGN = "se3"                # alignment to the ground truth: "se3", or "sim3"
                             # for an estimator without metric scale
UPSTREAM = "https://github.com/rpng/open_vins"   # where the estimator comes from

def write_config(calib, input_dir, run_dir, options):
    """Write the estimator's configuration files into run_dir.

    calib: kosha_frontend.calibration.Calibration; input_dir, run_dir:
    pathlib.Path; options: dict of str -> str from `--set key=value`.
    Returns the extra command-line arguments for kosha_<system>."""
```

It may import numpy and the standard library only. Its test runs without the
binary and without a GPU.
