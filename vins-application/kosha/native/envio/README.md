# EnVIO adapter (`kosha_envio`)

EnVIO ("Photometric Visual-Inertial Navigation with Uncertainty-Aware
Ensembles", Jung, Choe and Park, IEEE T-RO 2022; ROS package `ensemble_vio`,
<https://github.com/lastflowers/envio>) is a stereo + IMU iterated EKF with a
photometric update. This folder builds it without ROS and feeds it the track
files of the DISK + LightGlue + MAGSAC++ front end.

Nothing in this folder has been compiled or run yet (the development machine
has no toolchain). The first build happens on the pod; see "State of
verification" at the end.

## What EnVIO does (pinned commit `15906141`)

All references are to `src/` of the upstream repository.

* **State** (`core/sl_iekf.h`): IMU pose and velocity `Xi_` on SE_2(3), the two
  biases, a copy `T0_` of the IMU pose at the previous image, and one depth
  (or inverse depth) per feature. A feature is a pixel `uv_l_` of the
  **previous left image** with its depth along the optical axis, plus a stored
  intensity patch. The covariance is ordered [15 IMU, 6 previous pose, N
  depths].
* **Detection and stereo** (`core/vision_meas.cpp`, `processStereoImage`): the
  pixel with the largest Sobel gradient in each cell of an `nx` x `ny` grid,
  outside a mask around the existing features; each is matched into the right
  image with pyramidal LK that starts at the same pixel position, filtered by
  a fundamental-matrix RANSAC, and triangulated (`TwoViewTriangulation`). A
  pixel becomes a feature only if both depths are within
  `[min_depth, max_depth]` and the left-right pixel distance exceeds
  `min_parallax`. **Every feature therefore needs a stereo depth.** The right
  image is used for nothing else.
* **Update** (`sl_iekf::filterUpdate`): each feature is warped from the
  previous into the current left image with the two poses and its depth; the
  residual is the difference between the stored patch and the current image
  at the warped position (5 pixels, 3 pyramid levels, noise `R_std` in gray
  levels). Weak image gradients are replaced by a gradient estimated from an
  ensemble of perturbed states (`computeStochasticGradient`).
* **Temporal association** (`sl_iekf::trackFeatures`): there is no tracker.
  After the update each feature is moved to the pixel its 3D position
  projects to in the current image. It is removed if that pixel is closer
  than 10 px to the border, if the depth is negative, if the centre intensity
  changed by more than `max_diff`, if the NCC of the 13 x 13 neighbourhoods
  is below 0.8, or after `max_lifetime` images. These tests are EnVIO's only
  outlier rejection in time; it has no chi-square gate.
* **Conventions**: `cam0/T_cam_imu` maps IMU-frame points into camera 0;
  `cam1/T_cn_cnm1` maps camera-0 points into camera 1; the process noises
  `Q/*` are continuous-time densities (`propagateCovariance` adds
  `G Q G^T dt`); the world z axis points along gravity (`grav_ = (0,0,9.81)`);
  the rotation in `Xi_` is R_world_imu and `dcm2quat` is a Hamilton
  quaternion, scalar first.
* **Initialization** (`sl_iekf::InitializeState`): roll and pitch from the
  mean accelerometer reading of the first `num_init_samples` IMU samples,
  gyroscope bias = mean rotation rate, zero velocity. **EnVIO assumes the
  device is at rest during that window.**

EnVIO does not assume a rectified pair in its equations (the triangulation
uses the full extrinsics), but its stereo matcher does assume nearly parallel
cameras: LK starts at the same pixel position in the right image, and the
parallax test compares pixel coordinates of the two images.

## How the tracks are used (default mode)

`src/track_backend.cpp` (class `kosha_envio::TrackBackend`, a friend of
`sl_iekf`) replaces `sl_iekf::processMeasurement` for one image:

1. **Lifetime.** A feature whose track id is absent from the camera-0 records
   of the image is removed (`marginalizeFromIndex`). `max_lifetime` is not
   applied: a track that still exists would be re-created at once.
2. **Update.** Two choices, `--set update=...`:
   * `reprojection` (default): `TrackBackend::reprojectionUpdate`. The
     tracked pixel position of each feature is the measurement; the residual
     is `z - project(warp(anchor, depth, T0_, Xi_))` in pixels with noise
     `px_std`. The function follows `filterUpdate` (same normal equations,
     same warp, same Jacobians with the image gradient replaced by the focal
     lengths, same retraction `X = Exp(-dx) X_prior`), on one image level.
     Two additions: the Gauss-Newton term of an iterated EKF and the
     relinearization of the depths in each iteration (no effect with
     `max_iter=1`), and a chi-square gate on each feature's innovation
     (`chi2_gate`, 2 degrees of freedom). The gate is new: EnVIO has none,
     and a filter that takes point measurements needs one for the matches
     that pass MAGSAC++ but are wrong (points on moving people, matches along
     the epipolar line). If more than `gate_max_fraction` of the features
     fail in one image, the gate is ignored for that image, because then the
     prediction is wrong, not the matches.
   * `photometric`: EnVIO's `filterUpdate`, unchanged. The tracks then decide
     only where patches are anchored and how long a feature lives.
3. **Re-anchoring** (`TrackBackend::reanchor`, replaces `trackFeatures`): the
   anchor of each feature moves to its **tracked pixel** in the current image
   (EnVIO: to the projection of the updated 3D point); the depth is that of
   the updated 3D point. With `patch_check=1` EnVIO's two patch tests (NCC
   and centre intensity) are evaluated at the tracked position.
4. `sl_iekf::stateReplacement`, unchanged.
5. **New features** (`TrackBackend::createFeatures`, replaces the detector
   and `initializeFeatures`): tracks not yet in the state, up to `thr_num`
   features. A track with a camera-1 record is triangulated from the two
   records with the formula of `TwoViewTriangulation` and enters with
   EnVIO's initial variance (`P0/idepth` or `P0/depth`), as in EnVIO.

Why reprojection is the default: the benchmark compares estimators on the
same image measurements. In the photometric mode the matched positions never
enter the filter as measurements, and a direct update at 10 to 20 images per
second with head motion starts far from its optimum. The photometric mode is
there because it is EnVIO's actual measurement model; the ensemble gradient
is used only in it.

The model of the reprojection mode has two approximations that come from
EnVIO's parametrization: the anchor pixel is treated as exact although it is
a tracked position with the same noise as the measurement, and consecutive
residuals of a feature share that pixel. `px_std` (1.5 px) is meant to cover
both.

### Features seen by camera 0 only

The two Aria cameras are about 75 degrees apart (the rotation is about the
image x axis; the baseline is about 0.14 m), so only a strip of each image is
shared and only a minority of the tracks has a camera-1 record. EnVIO as
published cannot use the others (`initializeDelayFeatures` is declared but
not implemented).

* `features=all` (default with `update=reprojection`): a track without a
  usable camera-1 record enters with a prior on its **inverse depth**: mean
  = 1 / (median depth of the features that have been in the state for three
  images, or `mono_depth` = 3 m if there are fewer than five), standard
  deviation `mono_idepth_std` = 0.3 1/m (at least half the mean). Its depth
  is then estimated from the motion between images by the same update. This
  needs `inverse_depth=true`, which is the default with the track files
  (EnVIO's launch files use the depth; the default in its code is the
  inverse depth). Such a track is used from its second image on
  (`mono_min_obs`). Stereo tracks are taken first when `thr_num` limits the
  number.
* `features=stereo` (default with `update=photometric`): only tracks with a
  camera-1 record and an accepted depth become features, as in EnVIO. All
  features then lie in the shared strip of camera 0. How many that is has
  not been measured (no data on the development machine); `stats.txt` of
  every run reports it: `cam1_records_mean` (stereo matches per image),
  `stereo_features_mean` and `features_mean`.

The stereo parallax test is the angle between the two viewing rays times the
focal length (> `min_parallax`), which equals EnVIO's pixel distance for
parallel cameras; the pixel distance itself has no meaning here.

## Native front end (`--native-frontend`)

EnVIO's own pipeline on the same images: `vision_meas::processStereoImage`
and `sl_iekf::processMeasurement`, with the parameters of
`launch/nesl_envio_euroc.launch` (depth parametrization, 150 features).
Two things differ from upstream:

* `stereo_warp=1` (set automatically when the cameras are more than 5
  degrees apart or differ in size): before LK the right image is resampled
  with the homography of the plane at infinity, so that a distant point has
  the same pixel position in both images; the matches are mapped back for
  the triangulation, the RANSAC runs on the pairs LK accepted, and the
  parallax is measured in the resampled image. Without it LK finds no match
  on this rig and the filter runs on the IMU alone.
* Every feature still needs stereo, so all features lie in the shared strip.
  This is a property of EnVIO, kept in the reference.

The image "undistortion" of `vision_meas::LoadParameters` runs with zero
coefficients (an identity remap up to its fixed-point rounding).

## Other differences from the ROS node

* `envio_node.cpp` is replaced by `src/kosha_envio.cpp`: the same pairing of
  IMU samples and images and the same propagation steps, single-threaded, no
  image dropped. Times are counted from the first sample.
* The publishers of `sl_iekf` are compiled out (`KOSHA_NO_ROS`).
* `ros_shim/` provides `ros::Time`, a `ros::NodeHandle` whose parameters come
  from `envio_config.txt`, the log macros, and the message structs.
* `max_itime` (time limit of the iterated update, 0.03 s upstream) is 1e6, so
  the number of iterations does not depend on the machine. The ensemble
  generator gets a fixed `seed`.
* `P0/velocity` is 0.5 m/s (0.1 upstream), and if the mean rotation rate in
  the initialization window exceeds `init_max_gyro` (0.05 rad/s) the
  gyroscope bias starts at zero instead of at that mean. Both are for
  recordings that do not start at rest. EnVIO has no other initialization;
  a start in motion begins with a wrong velocity (zero) and a tilt biased by
  the acceleration.
* An image without a track file gives no measurement: all features leave the
  state and the pose is the IMU prediction.

## Output

`estimate.txt`: pose of the IMU in EnVIO's world frame (z down) for every
image after the initialization window (`init_seconds`, 1 s), Hamilton
quaternion x y z w of R_world_imu. `stats.txt`: the contract's keys and the
counters of the back end (`stereo_inits`, `mono_inits`, `gate_rejected`,
`gate_overridden_frames`, `dropped_*`, `update_failures`, `diverged`, ...).
If the state becomes non-finite the run stops there, `diverged 1`, exit 0.

## Options (`--set key=value`)

| key | default | meaning |
|---|---|---|
| `update` | `reprojection` | `reprojection` or `photometric` |
| `features` | `all` (`stereo` with photometric) | use tracks without a camera-1 record |
| `px_std` | 1.5 | pixel noise of the reprojection update |
| `chi2_gate` | 9.21 | gate of the reprojection update, 0 = off |
| `gate_max_fraction` | 0.5 | above this share of failures the gate is ignored for the image |
| `patch_check` | 0 (1 with photometric) | EnVIO's NCC / intensity test at the tracked position (reads the images) |
| `ncc_min` | 0.8 | threshold of that test |
| `mono_depth`, `mono_idepth_std`, `mono_min_obs` | 3, 0.3, 2 | prior of features without stereo |
| `max_rejects` | 2 | a track the filter rejected this often is not used again |
| `thr_num` | 200 (native 150) | features in the state |
| `max_iter` | 3 | iterations of the update (per pyramid level in the photometric update) |
| `inverse_depth` | true (native false) | depth parametrization |
| `min_depth`, `max_depth`, `min_parallax` | 0.3, 20, 1 | accepted stereo depth [m], parallax [px] |
| `P0/attitude`, `P0/position`, `P0/velocity`, `P0/ba`, `P0/bg`, `P0/depth`, `P0/idepth` | launch values, velocity 0.5 | initial standard deviations |
| `Q/velocity`, `Q/attitude`, `Q/ba`, `Q/bg` | from the calibration | continuous-time IMU noise |
| `imu_noise_scale` | 1 | multiplies the four `Q` values |
| `init_seconds` / `num_init_samples` | 1.0 s | initialization window |
| `init_max_gyro` | 0.05 | see above, 0 = always use the mean rate |
| `R_std`, `max_diff`, `thr_stop`, `N_en`, `use_stochastic_gradient`, `thr_weak`, `max_itime`, `max_lifetime`, `uniform_dist`, `nx`, `ny`, `ransac_thr` | EuRoC launch file | EnVIO parameters of the photometric update and the native front end |
| `stereo_warp` | automatic | native front end, see above |
| `seed`, `verbose` | 1, 0 | `verbose=1` keeps EnVIO's per-image printouts |

A value given with `--set` applies to both front ends.

## Build

`build.sh` clones EnVIO at commit
`15906141e57c85addb0b270a5b23013aa345e79b`, applies
`patches/0001-kosha-ros-free-hooks.patch` and compiles the four upstream
source files with the runner (C++17, OpenCV and Eigen from Ubuntu, packages
in `apt.txt`). No other library is built from source. Expected build time:
one to two minutes.

The patch: `KOSHA_NO_ROS` guards around the publishers; `friend class
kosha_envio::TrackBackend` and a track id in `photometric_map`;
`cv::INTER_LINEAR` for OpenCV 4; `std::fabs` for an `abs` on a double; the
`stereo_warp` path and a guard for an empty RANSAC mask in
`processStereoImage`.

## State of verification

Checked: the patch applies to a fresh checkout of the pinned commit
(`git apply --check`); the four patched upstream files compiled (no linking)
with clang, C++17, against the headers of OpenCV 4.5.4 and Eigen 3.4.0 and
`ros_shim/`, before the log macros of `ros_shim/ros/ros.h` were rewritten;
the configuration writer has a unit test (`tests/test_envio.py`).

Not compiled, checked by reading against the upstream sources only:
`src/track_backend.cpp`, `src/kosha_envio.cpp`, the current log macros,
`CMakeLists.txt`. Never run: everything, including the reprojection update
and all default values.

## Licenses

EnVIO is GPLv3 (it contains snippets from VINS-Mono, GPLv3, and slambook2,
MIT). `src/track_backend.*` and `src/kosha_envio.cpp` are derived from
EnVIO's `sl_iekf.cpp` and `envio_node.cpp` and are therefore under GPLv3 as
well, as is the patch. OpenCV: Apache 2.0. Eigen: MPL 2.0.
