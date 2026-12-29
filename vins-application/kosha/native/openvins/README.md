# OpenVINS adapter (`kosha_openvins`)

OpenVINS (ov_core, ov_init, ov_msckf of https://github.com/rpng/open_vins) run
without ROS on a prepared input folder. By default its image measurements come
from the track files of the DISK + LightGlue + MAGSAC++ front end; with
`--native-frontend` OpenVINS's own KLT tracker runs on the images.

```
kosha_openvins --input DIR --tracks DIR --output DIR --config FILE
               [--native-frontend] [--max-frames N] [--init-max-tracks N]
```

`--config` is the `estimator_config.yaml` that
`kosha_frontend/systems/openvins.py` writes next to `kalibr_imu_chain.yaml`
and `kalibr_imucam_chain.yaml` (default: `<output>/estimator_config.yaml`).

## Files

| File | Purpose |
|---|---|
| `build.sh` | fetches OpenVINS at the pinned commit, builds, runs `test_pose`, installs `$BUILD_ROOT/bin/kosha_openvins` |
| `CMakeLists.txt` | compiles the OpenVINS sources as one static library (no ROS, no ArUco, no simulator) and the runner |
| `main.cpp` | the runner |
| `kosha_pose.hpp`, `test_pose.cpp` | JPL to Hamilton orientation conversion and its test (built and run by `build.sh`) |
| `kosha_prelude.hpp` | standard headers force-included in all files (precaution for GCC 13) |
| `apt.txt` | Ubuntu packages |

Upstream: `rpng/open_vins`, commit `69488123ed9362dd44b6f28e7f4680abbff1442b`
(master, 2025-11-30), license GPL-3.0. The sources are fetched on the build
machine and are not part of this repository. No patch is applied: the runner
derives from `ov_msckf::VioManager`, whose members are `protected`.
Libraries: Eigen 3 (MPL2), OpenCV 4 (Apache-2.0), Boost (BSL-1.0), Ceres
(BSD-3-Clause), all from Ubuntu packages; nothing else is built from source.

## What is replaced

In OpenVINS the MSCKF update, the SLAM-feature update, the zero-velocity
update and the initializer read image measurements from one place, the
`FeatureDatabase` of the tracker `VioManager::trackFEATS`. A database entry is
a feature id with, per camera, lists of time stamps, raw pixel positions and
normalized positions.

In the default mode `KoshaVioManager` (in `main.cpp`):

1. replaces the tracker (`TrackKLT`) by `ov_core::TrackSIM`, the tracker
   OpenVINS uses for its simulator, and creates the initializer and the
   zero-velocity updater again so that they point to its database
   (as `VioManager::feed_measurement_simulation` does);
2. per image, gives the records of the track file to
   `TrackSIM::feed_measurement_simulation`: camera-0 records become
   measurements of camera 0, camera-1 records measurements of camera 1 of the
   feature with the same id. `TrackSIM` normalizes the pixel position with the
   camera model of the state and adds a constant id offset
   (`4 * num_aruco + 1`), which keeps the ids outside the range OpenVINS
   reserves for ArUco corners;
3. then runs the steps of `VioManager::track_image_and_update` that follow
   tracking, unchanged: zero-velocity check, `try_to_initialize` (ov_init,
   static or dynamic), `do_feature_propagate_update` (propagation, clone,
   MSCKF and SLAM updates, marginalization).

So detection, association over time, association between the cameras and the
outlier rejection of the front end (MAGSAC++) all come from the track files.
Not running: FAST detection, KLT tracking, the tracker's fundamental-matrix
RANSAC, histogram equalization. Still running, because they are part of the
filter and not of the front end: triangulation of each feature and the
chi-square test of each update, which discard measurements that disagree with
the state.

Differences from a run of OpenVINS with its own tracker, apart from the
measurements:

* Until the filter is initialized, at most `init_max_features` (default 100)
  camera-0 tracks per image are fed (`--init-max-tracks`, 0 = all). OpenVINS's
  tracker does the same (it follows `init_max_features` features until then);
  the dynamic initializer builds a dense linear system over all features of
  its window. A chosen track stays chosen while it lives. After
  initialization all tracks are fed.
* The stereo pairs are those of the front end. OpenVINS has no notion of a
  rectified pair in its updates: a feature seen by both cameras simply has
  measurements in both, and the known extrinsics relate them.
* The ArUco tracker is not built; `use_aruco` and `use_mask` are rejected.
* OpenVINS has no loop closing, so nothing had to be switched off for that.
* `VioManager::retriangulate_active_tracks` (used by the ROS visualization)
  still runs; it receives blank images of the camera size.

With `--native-frontend` the runner calls `feed_measurement_camera` with the
two images of each row of `images.csv` (masks empty). The configuration is the
same. `use_stereo` is `false` by default, which makes OpenVINS track each
camera on its own: its stereo mode matches the two images by KLT and expects
largely overlapping views.

## Feeding order and time

Times are converted to seconds counted from 100 s before the first sample.
For each image the runner feeds the IMU samples up to `t_cam + dt` and one
sample beyond it (the propagator interpolates at the image time), then the
image; this is the condition OpenVINS's ROS node waits for. `dt` is
`timeshift_cam_imu`, with `t_imu = t_cam + dt` (the convention of both
OpenVINS and `calib.txt`). Every image is processed (`track_frequency` is only
used by the ROS node). Images after the end of the IMU file cannot be
processed and are counted in `frames_without_imu`. An image without a track
file is skipped and counted in `frames_without_tracks`.

## Output

`estimate.txt`: after each image, if the filter is initialized and its state
is at that image time, the pose of the IMU: position `p_IinG` and the Hamilton
quaternion of `R_ItoG = R_GtoI^T`, computed from the rotation matrix of the
state (`kosha_pose.hpp` explains the JPL convention of OpenVINS). The world
frame has z up and starts at the pose of initialization. The first poses
(fewer than five clones) are IMU propagation without a visual update.

`stats.txt`: `frontend`, `frames`, `poses`, `track_observations`,
`frames_without_tracks`, `frames_without_imu`, `track_records_ignored`,
`poses_dropped_nonfinite`, `first_pose_frame`, `first_pose_delay_s`,
`cam_time_offset_s` (final value; differs from the input only with
`calib_cam_timeoffset=true`), `wall_time_s`, `openvins_commit`.

A configuration error makes OpenVINS call `std::exit(EXIT_FAILURE)` after a
message on standard output; other errors are reported on standard error with
exit status 1.

## Configuration and options

`--set key=value` accepts every entry of `DEFAULTS` in
`kosha_frontend/systems/openvins.py` under its OpenVINS name, and:

| Option | Meaning |
|---|---|
| `sigma_px` | sets `up_msckf_sigma_px` and `up_slam_sigma_px` (default 1 px) |
| `imu_noise_scale` | factor on the four IMU noise densities |
| `timeshift_cam_imu` | time offset in seconds instead of the calibration's |
| `max_frames` | stop after this number of images |
| `init_max_tracks` | tracks per image until initialization (0 = all) |

Defaults that differ from OpenVINS's EuRoC example, and why:

* `calib_cam_extrinsics`, `calib_cam_intrinsics`, `calib_cam_timeoffset`:
  `false`. The calibration is known. `calib_cam_timeoffset=true` estimates the
  offset starting from the given one.
* Initialization. OpenVINS chooses per attempt: if the mean feature
  displacement in both halves of the last `init_window_time` (2 s) is below
  `init_max_disparity` (2 px), it uses the static initializer, which also
  needs the accelerometer deviation below `init_imu_thresh` (0.5 m/s^2);
  otherwise, with `init_dyn_use=true` (default here), the dynamic initializer,
  which needs at least `init_dyn_min_deg` (5 degrees) of rotation in the
  window. A recording that starts still initializes statically, one that
  starts walking dynamically.
* `try_zupt=true`, `zupt_only_at_beginning=true`, `zupt_max_disparity=0.5`,
  `zupt_chi2_multipler=0`: with the zero-velocity update enabled the static
  initializer does not wait for a jerk but initializes while standing, and
  the update holds the state until the first motion. It is limited to the
  beginning because it is triggered by image displacement alone, and DISK
  keypoints sit on whole pixels: a slow motion can show a mean displacement
  below the threshold.
* `init_dyn_mle_max_time=0.5`: the run is offline, the refinement may take
  longer than the 0.05 s of the real-time examples.
* `use_stereo=false`: see above (native front end only).

## Limits and risks

* Nothing here has been compiled together with the runner on the development
  machine (it has no toolchain). The 29 upstream source files of the build
  were passed once through the clang front end with `-std=c++17`,
  `ROS_AVAILABLE=0`, `ENABLE_ARUCO_TAGS=0` and OpenCV 4.10, Boost 1.90,
  Ceres 2.2, Eigen 3.4 headers, and it reported no error in them; GCC and
  the library versions of Ubuntu 22.04 / 24.04 were not tried. `main.cpp`
  and `CMakeLists.txt` were checked only by reading the upstream
  declarations they use.
* The thresholds of the static initializer and of the zero-velocity update
  are in pixels and m/s^2 and were not tuned on LaMAria. If no pose appears,
  look for `[init]` lines in `native.log`; `init_max_disparity`,
  `init_imu_thresh`, `init_dyn_min_deg` and `try_zupt` are the entries to
  change.
* The dynamic initializer assumes roughly known biases (`init_dyn_bias_g`,
  `init_dyn_bias_a`, zero by default).
* An MSCKF without loop closing drifts over a recording of several minutes.
