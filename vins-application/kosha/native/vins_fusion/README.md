# VINS-Fusion adapter (`kosha_vins_fusion`)

VINS-Fusion with both cameras and the IMU, built without ROS, reading the
track files of the shared DISK + LightGlue + MAGSAC++ front end instead of
running its own feature tracker.

```
kosha_vins_fusion --input DIR --tracks DIR --output DIR --config FILE
                  [--native-frontend] [--max-tracks N] [--reject-feedback 0|1]
                  [--imu-lead-s S] [--max-frames N]
```

`scripts/run_estimator.py vins_fusion ...` writes the configuration
(`kosha_frontend/systems/vins_fusion.py`) and starts the runner; the options
below are given there with `--set key=value`.

## Sources

The estimator is not cloned: `vins_estimator/` and `camera_models/` of this
repository are used (engcang/vins-application, commit
`ba777bdf3fdd82baad3f7a179c7995b159681db6` was its head when this adapter was
written). Compared with upstream VINS-Fusion
(https://github.com/HKUST-Aerial-Robotics/VINS-Fusion, commit
`be55a937a57436548ddfb1bd324bc1e9a9e828e0`) that copy differs only outside the
estimation: frame names (`map` for `world`), an optional image mask for the
feature tracker, the format of the result file, `cv::COLOR_GRAY2RGB` for
OpenCV 4, and the removed KITTI programs. The camera model files that are
compiled here are identical to upstream.

Those two folders are not edited. `build.sh` copies `vins_estimator/src` and
`camera_models/{src,include}` to `$BUILD_ROOT/vins_fusion/src`, applies
`patches/0001-external-tracks-ceres-manifold.patch` there, and overwrites
`utility/visualization.{h,cpp}` with the files in `stub/`.

What the patch changes:

| File | Change |
|---|---|
| `factor/pose_local_parameterization.{h,cpp}` | With Ceres 2.1 or newer the class derives from `ceres::Manifold` (Ceres 2.2 has no `LocalParameterization`). `Plus` is unchanged; `PlusJacobian` is the old `ComputeJacobian`; `Minus` and `MinusJacobian` are new. |
| `estimator/estimator.cpp` | The two `AddParameterBlock` calls take a `PoseLocalParameterization *` (works with both Ceres interfaces). `vector2double()` stops the program instead of writing past `para_Feature`. The ids removed by `outliersRejection()` are also stored in `Estimator::koshaRejected`. `relativePose()` uses `FOCAL_LENGTH` where it had the literal 460. |
| `estimator/estimator.h` | Member `std::set<int> koshaRejected`. |
| `estimator/parameters.{h,cpp}` | `NUM_OF_F` 1000 -> 6000. `FOCAL_LENGTH` is a variable (default 460) set by the optional configuration entry `focal_length`. The unused `readParam(ros::NodeHandle &, ...)` template is removed. |
| `initial/initial_sfm.cpp` | `ceres::QuaternionManifold` with Ceres 2.1 or newer (monocular initialization only; not reached with two cameras). |

`ros_shim/` holds the few ROS headers the compiled files include
(`ros/ros.h`, `ros/console.h`, `ros/assert.h`, `ros/time.h`,
`std_msgs/Header.h`, `std_msgs/Float32.h`): logging to stderr (`ROS_DEBUG` is
compiled out), assertions that abort with file and line, a `ros::Time` that
holds seconds. `stub/visualization.cpp` implements every `pub*` function the
estimator calls; only `pubOdometry` does something (it keeps the pose that the
original writes to its result file). `utility/CameraPoseVisualization.cpp` and
`rosNodeTest.cpp` are not built. Of camodocal only the camera models and
`gpl.cc` are built (no calibration tool, no chessboard code).

Licenses: VINS-Fusion is GPL-3.0 (`LICENCE` of upstream; each source file
carries the notice). `camera_models` is the part of CamOdoCal that VINS-Fusion
ships under the same terms. engcang/vins-application is BSD 3-Clause
(`LICENSE` at the top of the module). The patch and the stub files are
derived from GPL-3.0 files and fall under GPL-3.0.

## What the estimator receives (default mode)

Replaced by the track files: `FeatureTracker::trackImage`, that is corner
detection (`goodFeaturesToTrack`), temporal tracking and the left-to-right
stereo matching (pyramidal Lucas-Kanade with the forward-backward check), and
the selection of points by track age and minimum distance. Upstream's
`rejectWithF` (fundamental matrix RANSAC) is commented out in the tracker, so
the MAGSAC++ check of the shared front end replaces the forward-backward check
as the only image-level outlier test.

For every image that has a track file the runner builds what `trackImage`
returns and calls `Estimator::inputFeature(t, featureFrame)`:

```
feature id -> [(0, [x, y, 1, u, v, vx, vy]), optionally (1, [x, y, 1, u, v, vx, vy])]
```

* `u, v`: the pixel of the track record; `x, y`: its normalized coordinates
  from `m_camera[cam]->liftProjective` of the camera files of the
  configuration (pinhole, zero distortion), as `undistortedPts` does.
* `vx, vy`: `(x, y)` minus the position of the same id in the previous fed
  image of the same camera, divided by the time between the two images; zero
  for an id that was not in that image. This is `ptsVelocity`, also for the
  right camera. With `estimate_td: 0` and a constant `td` the factors
  multiply the velocity by zero.
* The camera-1 entry exists for ids with a camera-1 record in the same file;
  it becomes `FeaturePerFrame::rightObservation` (`is_stereo`).
* Feature ids are numbered by the runner in order of first appearance. A
  track id that is absent from one fed image and comes back later gets a new
  feature id, because `FeatureManager` stores the observations of a feature as
  consecutive frames.

Kept from VINS-Fusion: everything after the tracker. `FeatureManager`
(keyframe decision by parallax, triangulation, PnP of new frames during
initialization), the stereo + IMU initialization, the sliding window
optimization with marginalization, and the back-end outlier rejection
(`Estimator::outliersRejection`, mean reprojection error above
3 / FOCAL_LENGTH in normalized coordinates).

Feedback from the back end to the tracker: upstream calls
`featureTracker.removeOutliers(removeIndex)` and
`featureTracker.setPrediction(...)` after each optimization. In track mode the
`FeatureTracker` object holds no points, so both calls do nothing. The
removal is reproduced by the runner: ids in `Estimator::koshaRejected` are
not fed again (`reject_feedback=1`, the default), as the original tracker
drops such a point for good. The prediction (initial guess for the optical
flow) has no counterpart, the matches being computed beforehand.

Not used: `multiple_thread`. The runner forces `MULTIPLE_THREAD = 0`, so
`inputFeature` / `inputImage` process the image before returning; nothing is
dropped and the run is repeatable. (With `multiple_thread: 1` upstream's
`inputImage` uses every second image only; here every image is used in both
modes.) VINS-Fusion's loop closure and global fusion nodes are not part of
this build.

Stereo with diverging cameras: `FeatureManager::triangulate` builds both
projection matrices from the IMU pose and `body_T_cam0/1`, and the factors
`ProjectionOneFrameTwoCamFactor` / `ProjectionTwoFrameTwoCamFactor` transform
through both extrinsics, so the 75 degree angle between the cameras needs no
special handling; no rectification or disparity is assumed. The residual is
taken on the plane z = 1 of the observing camera, which is defined for the
points in front of it (the track records are such points).

## Output

`estimate.txt`: after each image, if `solver_flag == NON_LINEAR`, the pose
that `pubOdometry` writes: `Ps[WINDOW_SIZE]`, `Rs[WINDOW_SIZE]`, the newest
state of the window after `slideWindow()`. With the IMU this is
world_from_imu (`ESTIMATE_FRAME = "imu"`); the time stamp is that of the
image. The world frame has z up and starts at the first IMU pose with zero
yaw. The first pose appears with the 11th image fed (the window must be full
before the stereo + IMU initialization finishes).

`stats.txt`: `frontend`, `frames`, `poses`, `track_observations` (records
handed over, both cameras), `stereo_observations`, `tracks_started`,
`tracks_rejected_by_back_end`, `track_starts_over_limit`,
`invalid_track_records`, `images_listed`, `images_without_tracks`,
`images_before_imu`, `images_after_imu`, `images_with_bad_time`,
`first_pose_at_frame`, `poses_dropped`, `cameras`, `seconds`.

The estimator has no working failure detection (`failureDetection()` returns
false at its first line, upstream too). If it diverges the poses are still
written as long as they are finite.

## Configuration

`vins_fusion.yaml` in the run folder holds every entry `readParameters()`
reads, and the camera files `vins_fusion_cam0.yaml`, `vins_fusion_cam1.yaml`.

* `body_T_cam0/1` = `T_imu_cam` of the calibration (the estimator computes
  `p_imu = RIC p_cam + TIC`); `estimate_extrinsic: 0`.
* `td` = `cam_time_offset_s` (the estimator compares `image time + td` with
  the IMU time); `estimate_td: 0`.
* IMU noise: `IntegrationBase` treats `acc_n`, `gyr_n`, `acc_w`, `gyr_w` as
  standard deviations of one IMU sample, so the continuous-time densities of
  the calibration are multiplied by `sqrt(imu_rate)`. With the "tuned" noise
  of `prepare_sequence.py` at 1000 Hz this gives acc_n 0.51, gyr_n 0.0089,
  acc_w 0.032, gyr_w 0.0032 (upstream's EuRoC file has 0.1, 0.01, 0.001,
  0.0001, values chosen by hand).
* `max_solver_time: 0.5`, `max_num_iterations: 12` (0.04 s and 8 in the
  real-time files of upstream).
* `focal_length: 460`: see below.

Options (`--set key=value`):

| Option | Default | Meaning |
|---|---|---|
| `cameras` | 2 | 1: camera 0 + IMU (monocular initialization of VINS-Mono) |
| `imu_noise_convert` | 1 | 0: write the densities unchanged |
| `imu_noise_scale`, `acc_n_scale`, `gyr_n_scale`, `acc_w_scale`, `gyr_w_scale` | 1 | multipliers |
| `acc_n`, `gyr_n`, `acc_w`, `gyr_w` | | the entry itself |
| `g_norm` | calibration | gravity magnitude |
| `td`, `estimate_td` | calibration, 0 | time offset and its online estimation |
| `estimate_extrinsic` | 0 | 1: refine the extrinsics |
| `max_solver_time`, `max_num_iterations` | 0.5, 12 | limits of one Ceres solve |
| `keyframe_parallax` | 10.0 | keyframe threshold, pixel at `focal_length` |
| `focal_length` | 460 | the estimator's FOCAL_LENGTH; `camera`: fx of camera 0 |
| `max_tracks` | 0 | at most this many camera-0 tracks per image; running tracks are never cut, new ones wait (0: all) |
| `reject_feedback` | 1 | 0: feed tracks again after the back end rejected them |
| `imu_lead_s` | 0.5 | IMU data before the first image used for the gravity direction |
| `max_frames` | 0 | stop after this many images |
| `max_cnt`, `min_dist`, `F_threshold`, `flow_back` | 150, 30, 1.0, 1 | original tracker (`--native-frontend`) |

About `focal_length`: VINS-Fusion converts pixel quantities to normalized
coordinates with the constant 460 whatever the camera is. A reprojection
residual is weighted with 460 / 1.5, the back end rejects a feature above a
mean error of 3 / 460, the keyframe parallax is `keyframe_parallax` / 460.
For a camera with a smaller focal length f these correspond to 1.5 f / 460,
3 f / 460 and `keyframe_parallax` f / 460 pixels of the real image. The
default keeps upstream's behaviour; `focal_length=camera` makes them 1.5, 3
and `keyframe_parallax` real pixels.

## `--native-frontend`

The images go through `Estimator::inputImage`, i.e. the original
`FeatureTracker` (same configuration file, `max_cnt`, `min_dist`,
`flow_back`), with the same IMU handling and output. `--tracks` is not
needed; `track_observations` is 0.

## Building

`build.sh` (see its header) needs the packages of `apt.txt`; nothing is built
from source besides the estimator. It works with Ceres 2.0 (Ubuntu 22.04) and
2.2 (24.04) through the version check in the patch, and compiles as C++17.
About 20 translation units; a few minutes with 4 jobs. `FORCE=1` starts over;
otherwise the source copy and the binary are rebuilt only when their inputs
changed (checksums in `$BUILD_ROOT/vins_fusion/*.stamp`).

## Known limits

* More than 6000 features with four or more observations in the window stop
  the run with a message (`NUM_OF_F`). With 300 tracks per image the window of
  11 images cannot hold more than 3300.
* The solver uses `DENSE_SCHUR`; with 150 to 300 tracks per image one image
  takes noticeably longer than with the 150 points of the original tracker.
  `max_tracks` bounds it.
* Initialization takes the first 11 images as they come, also when the device
  stands still or the stereo overlap holds few matches; there is no check and
  no restart.
