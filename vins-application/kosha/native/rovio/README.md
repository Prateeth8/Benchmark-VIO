# ROVIO adapter (`kosha_rovio`)

ROVIO is a monocular visual-inertial odometry: an iterated extended Kalman
filter whose state holds the IMU pose, velocity, biases, the camera-IMU
extrinsics and a fixed number of landmarks (bearing vector and inverse depth
in the camera frame). Upstream is a ROS node. `kosha_rovio` is a ROS-free
program that feeds the same filter from a prepared input folder and, by
default, from the track files of the DISK + LightGlue + MAGSAC++ front end.

| | |
|---|---|
| Cameras used | 1 (camera 0). A two-camera build exists as an untested option, see below. |
| IMU | yes |
| Pose in `estimate.txt` | world_from_imu, one line per processed image |
| World frame | z up (ROVIO fixes gravity to (0, 0, -9.81)), origin at the first pose, yaw arbitrary |
| Alignment to the ground truth | SE(3) |

## What the track files replace

Upstream's front end has three parts (`rovio/ImgUpdate.hpp`):

1. **Detection.** When fewer than `startDetectionTh * N` feature slots are
   filled, FAST corners are detected on the pyramid levels `endLevel` to
   `startLevel` and `FeatureSetManager::addBestCandidates` picks new features
   by Shi-Tomasi score, with a penalty for candidates near existing features.
2. **Temporal association.** In every image each feature is located again by
   multilevel patch alignment around its predicted position
   (`MultilevelPatchAlignment::align2DAdaptive`), or, in the default "direct"
   mode, implicitly by the photometric innovation of the iterated EKF.
3. **Outlier rejection.** A patch intensity error threshold
   (`patchRejectionTh`), the Mahalanobis gate of the filter innovation, and a
   per-feature tracking quality that removes features which fail often.

With track files (the default mode of `kosha_rovio`):

* A feature slot is **bound to a track id** when it is created. The candidate
  list of step 1 is the list of camera-0 track records of the image whose id
  is not bound to a feature and whose track has been present in at least
  `min_track_age` earlier images (default 1, so the track has passed one
  LightGlue match and one MAGSAC++ test). No FAST detection runs.
  `addBestCandidates` is used unchanged on that list: it keeps the spacing
  logic and orders candidates by the Shi-Tomasi score of their patch, with
  `minAbsoluteSTScore 0` so that a record is not refused for its score. It
  still requires that the patch of a candidate lies inside the image (about
  16 px from the border at `startLevel 2`, patch size 6).
* In every image the **measured position of a feature is the pixel of the
  record of its track**. No patch alignment runs. The filter uses ROVIO's
  reprojection innovation (`useDirectMethod false`: measured pixel minus
  predicted pixel, standard EKF update, noise `UpdateNoise.pix`).
* A feature whose track id is **absent from the image is released at once**
  (slot freed, covariance reset, as upstream does for a removed feature). The
  front end never resumes a track, so waiting would only keep a dead slot.
* Outlier rejection between images comes from the front end (MAGSAC++). What
  remains in the filter is its own back-end robustness: the **Mahalanobis gate**
  on each innovation (`MahalanobisTh`), and the unchanged tracking-quality
  rule, which removes a feature that the gate rejects repeatedly. The patch
  intensity test does not run.
* The predicted position of a feature only has to project into the camera
  (in front of it); upstream requires the whole patch to be inside the image
  because it reads the patch there.

Image pyramids are still built from the real images. They are needed for the
Shi-Tomasi score of the candidates and for the patch bookkeeping of the
feature manager; they do not influence the measurements in track mode.

Only `N` (default 25) of the 150 to 300 tracks of an image are used at a time.
That is how ROVIO works: every landmark is part of the filter state.

`--native-frontend` runs upstream's behaviour on the same images: FAST
detection, patch alignment and the direct photometric iterated EKF update.
The patch does not change that path (the new branches are behind
`useExtTracks_`, which is false then).

## Differences from the upstream node in both modes

* `rovio/RovioNode.hpp` (ROS) is replaced by `kosha_rovio.cpp`. It queues IMU
  samples and images as the node's callbacks do and calls
  `FilterBase::updateSafe` after every image.
* The node waits 0.1 s for late measurements (`MeasurementTimeline::
  maxWaitTime_`). The runner sets this to 0, because it feeds everything in
  time order; an image is processed as soon as the IMU samples up to its time
  are queued. Nothing is dropped.
* Initialization: upstream sets the attitude from the first accelerometer
  sample. The runner starts the filter at the last IMU sample before the first
  image and uses the mean specific force of the preceding `init_window`
  seconds (default 0.2; 0 gives the single sample). The device is assumed not
  to accelerate much during that window. Position starts at zero and velocity
  at zero with variance 1 (m/s)^2.
* The configuration file is read with the same steps as
  `PropertyHandler::readFromInfo`, but an entry that the file lacks is
  reported and taken from the filter's default instead of silently stopping
  the read, and an unreadable value ends the program. The applied
  configuration is written to `rovio_effective.info`.
* No display: `doFrameVisualisation false`, the OpenGL scene (`MAKE_SCENE`) is
  not built.
* Online calibration of the camera-IMU extrinsics is **off** by default
  (`ve_calibration=false`; upstream default is on), because the Aria factory
  calibration is used as it is by all estimators of the benchmark.
* Compiled as C++14 without `-march=native` (see `CMakeLists.txt`).
* Not used: the pose update and velocity update of ROVIO (external sensors),
  zero-velocity updates and visual motion detection (off, as upstream).

## Configuration written by `kosha_frontend/systems/rovio.py`

`rovio.info` (track mode), `rovio_native.info` (`--native-frontend`) and
`rovio_cam0.yaml` / `rovio_cam1.yaml` in the run folder. Both `.info` files
contain every entry of upstream `cfg/rovio.info`; they differ from it in:

| Entry | Upstream | Here | Why |
|---|---|---|---|
| `Camera*.qCM`, `MrMC`, `CalibrationFile` | EuRoC | from `calib.txt` | `qCM` = Hamilton quaternion of `R_imu_cam^T`, `MrMC` = translation of `T_imu_cam` |
| `Common.doVECalibration` | true | false | see above |
| `ImgUpdate.doFrameVisualisation` | true | false | no display |
| `ImgUpdate.initDepth` | 0.5 | 0.25 | inverse depth of a new feature: 4 m instead of 2 m (walking, rooms and streets) |
| `ImgUpdate.UpdateNoise.int` | 400 | 400 (`intensity_noise`^2) | unchanged |
| `Prediction.PredictionNoise.vel/att/acb/gyb` | tuned for EuRoC | squares of the densities in `calib.txt` | continuous-time variances |
| track mode only: `useDirectMethod` | true | false | reprojection innovation on the track pixel |
| track mode only: `UpdateNoise.pix` | 2 | 2.25 (`pixel_noise`^2) | variance of a track position in px^2 |
| track mode only: `minAbsoluteSTScore` | 5.0 | 0.0 | a track record is a candidate whatever its score |
| track mode only: `doPatchWarping` | true | false | the patch warp only serves patch alignment |

Options (`--set key=value`, or `SET_rovio="key=value ..."` for
`run_benchmark.sh`):

| Option | Default | Meaning |
|---|---|---|
| `pixel_noise` | 1.5 | standard deviation of a track position [px] (track mode) |
| `mahalanobis_th` | 9.21 | gate on the squared Mahalanobis distance of an image innovation (chi-square, 2 dof, 99 %) |
| `min_track_age` | 1 | earlier images a track must have before a feature is created from it |
| `init_depth` | 0.25 | initial inverse depth of a new feature [1/m] |
| `init_window` | 0.2 | accelerometer averaging time for the initial attitude [s] |
| `ve_calibration` | false | estimate the camera-IMU extrinsics online |
| `imu_noise_scale` | 1.0 | factor on the four IMU noise standard deviations |
| `intensity_noise` | 20 | standard deviation of the photometric error (native mode) |
| `max_frames` | 0 | stop after this many images (0: all) |
| `cameras` | 1 | 2 needs a binary built with `ROVIO_NCAM=2` |
| `info.<Section.entry>` | | overrides any entry of both `.info` files, e.g. `info.ImgUpdate.penaltyDistance=60` |

## Build

`build.sh` clones into `$BUILD_ROOT/rovio/`:

| Source | Commit | License |
|---|---|---|
| https://github.com/ethz-asl/rovio | `34735c0bfd786d44f6d21d31c0776290f1f91185` | BSD 3-clause (Autonomous Systems Lab, ETH Zurich) |
| its submodule https://bitbucket.org/bloesch/lightweight_filtering | `0c8517a5eb19a00a4f8d36dac4ffdc45dac6a363` | BSD 3-clause (Autonomous Systems Lab, ETH Zurich) |
| https://github.com/ANYbotics/kindr (header only) | `244644419fb3f79039d4c8f3ea9fbb2195e84665` | BSD 3-clause (ANYbotics AG) |

and applies

* `patches/0001-rovio-external-tracks.patch` (`ImgUpdate.hpp`,
  `FeatureManager.hpp`): the track records in the image measurement, the
  track id of a feature, the branches described above, and
  `cv::COLOR_GRAY2RGB` for OpenCV 4;
* `patches/0002-lightweight_filtering-template-keyword.patch` (`State.hpp`):
  removes a `template` keyword in front of a non-template member call, which
  recent compilers reject.

The program consists of `kosha_rovio.cpp` and upstream's `Camera.cpp`,
`FeatureCoordinates.cpp`, `FeatureDistance.cpp`; ROVIO's own `CMakeLists.txt`
(catkin) is not used. System packages: `apt.txt` (Eigen, OpenCV, Boost
headers, yaml-cpp). The filter is one large template instantiation: expect a
few minutes and a few GB of memory for the single compiler process.

Build options (environment variables of `build.sh`; a change rebuilds):

* `ROVIO_NMAXFEATURE` (default 25, upstream's default): feature slots of the
  filter state. It is a compile-time constant. The state dimension is
  21 + 6 x cameras + 3 x slots, and ROVIO allocates sigma-point sets whose
  size grows with the square of that, so memory rises quickly (roughly a few
  hundred MB at 25, four times that at 50). 25 to 50 is the sensible range.
* `ROVIO_NCAM` (default 1): `ROVIO_NCAM=2` builds the two-camera filter. Run it
  with `--set cameras=2`. In track mode a camera-1 record then is the
  measurement of its track in camera 1, and replaces the stereo patch match at
  feature creation. **This variant was neither compiled nor run** when the
  adapter was written; Aria's cameras share only a narrow strip, so few
  features would get a second measurement. The benchmark uses the one-camera
  build.

```
ROVIO_NMAXFEATURE=40 FORCE=1 SYSTEMS=rovio bash scripts/setup_runpod.sh native
```

## Output

`estimate.txt` holds the IMU pose of the filter's safe state after the update
with each image (`WrWM` and the rotation of `qWM`, which is what the ROS node
publishes as odometry). `stats.txt` holds, besides the keys of the contract:
`feature_slots`, `cameras`, `mean_valid_features`,
`features_bound_to_tracks`, `features_released_track_ended`,
`track_measurements_used` (records that entered a filter update),
`track_measurements_gated` (of those, rejected by the Mahalanobis gate),
`frames_without_track_file`, `frames_not_processed`, `poses_dropped`,
`info_entries_defaulted`, `diverged`, `seconds`. `track_observations` counts
all camera-0 records read; only the records of bound tracks enter the filter.

## Limits

* ROVIO has no relocalization or loop closure, and no reinitialization in
  this runner. If the state becomes non-finite the runner stops writing poses,
  sets `diverged 1` and ends with status 0.
* The filter starts with zero velocity. A recording that starts in motion
  needs some seconds until the velocity and the scale have converged.
* Between two images all IMU samples are merged into one covariance
  prediction step (upstream's `usePredictionMerge_`); at 10 Hz images that
  step is 0.1 s long.
* An image without a track file is skipped in track mode.
