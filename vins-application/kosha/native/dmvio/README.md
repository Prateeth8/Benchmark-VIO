# DM-VIO adapter (`kosha_dmvio`)

DM-VIO (von Stumberg and Cremers, RA-L 2022) is DSO, a direct sparse visual
odometry, with an IMU and delayed marginalization, built on GTSAM. It uses one
camera (camera 0 here) and the IMU. `kosha_dmvio` runs it on a prepared input
folder without ROS and without a display, and writes the trajectory as
`estimate.txt` (world_from_imu, metric after the IMU initialization).

```
kosha_dmvio --input DIR --tracks DIR --output DIR [--native-frontend]
            --camera camera.txt --camchain camchain.yaml --settings settings.yaml
            [--crop_x N --crop_y N] [options below]
```

`scripts/run_estimator.py dmvio ...` writes the three configuration files
(`kosha_frontend/systems/dmvio.py`) and starts the runner.

## What the track files replace, and what they cannot replace

DM-VIO has no keypoints, no descriptors and no matching. It selects pixels
with a large image gradient, estimates their depth by a search along the
epipolar line, and aligns images by minimising photometric errors. The DISK +
LightGlue + MAGSAC++ front end therefore cannot replace "the feature tracker";
it enters at the two places where DM-VIO decides where to look and where to
start. The hooks are in `kosha_dmvio_hooks.h`; the patch
`patches/0001-kosha-frontend-hooks.patch` calls them.

1. **Candidate pixels of a new keyframe** (`FullSystem::makeNewTraces`).
   Upstream calls `PixelSelector::makeMaps`, which picks about 1500 pixels per
   keyframe by gradient magnitude. With `candidates=tracks` (the default) this
   call is not made. The candidates are instead
   * the pixel at every camera-0 track position of that image (a DISK keypoint
     that LightGlue matched and MAGSAC++ kept, or a newly started track), and
   * per track, up to `track_neighbors` (4) further pixels: in each of the four
     quadrants around the track, the pixel with the largest gradient magnitude
     that lies 3 to `track_window` (8) pixels away in x and in y and has a
     gradient magnitude of at least `track_min_grad` (10 grey levels per pixel).

   The neighbours exist because a photometric system needs many more points
   than a feature-based one: upstream wants 1500 candidates per keyframe and
   1000 active points in the window, and the track files hold 150 to 300
   camera-0 records per image. With four neighbours a keyframe gets about 750
   to 1500 candidates, all within 8 pixels of a position the learned front end
   chose. `track_neighbors=0` uses the track positions alone.

   A candidate is only a place where DM-VIO starts a depth search. Whether it
   becomes a map point is still decided by DM-VIO's own checks
   (`ImmaturePoint::traceOn`, the activation in `activatePointsMT`, the
   outlier removal), which are unchanged.

2. **Start poses of the coarse tracker** (`FullSystem::trackNewCoarse`).
   Upstream aligns each new image to the last keyframe starting from a list of
   pose guesses (constant motion, double, half and zero motion, 26 small
   rotations). With `motion_prior=1` (the default) two guesses are put in
   front of that list, built from the row of `frames.csv` for the image pair
   (previous image, this image): the MAGSAC++ rotation with the MAGSAC++
   translation direction scaled to the length of the previous frame-to-frame
   translation in the map (the essential matrix gives no length), and the
   rotation alone. Upstream's guesses stay in the list behind them. The
   guesses are only made when the two images are consecutive and `rel_valid`
   is 1.

   This applies **only while DM-VIO runs without the IMU in its coarse
   tracker**, that is from the end of the visual initializer until the IMU
   initialization is taken over (`first_inertial_frame` in `stats.txt`).
   Afterwards DM-VIO starts from the IMU prediction and solves each tracking
   iteration jointly with its IMU factor graph (`IMUIntegration::
   computeCoarseUpdate`), which keeps its own state and cannot be restarted
   from a second guess; that path is not touched. `stats.txt` reports how
   often a MAGSAC++ guess was offered and how often it gave the lowest
   residual (`motion_prior_offered`, `motion_prior_won`, `coarse_tracked`,
   `coarse_with_imu_hint`).

Not replaced, and why:

* **The visual initializer** (`CoarseInitializer`, the first seconds). It
  selects its own pixels by gradient on every pyramid level and regularises
  each point with its ten nearest neighbours; 150 to 300 points on the finest
  level alone do not support that. The map points it creates belong to the
  first keyframe and leave the window with it after a few keyframes.
* **The epipolar depth search and all photometric residuals.** They are the
  estimator itself. The MAGSAC++ inlier decision is not applied to them: a
  candidate has no match in another image that could be tested.
* **Camera 1.** DM-VIO is monocular; the camera-1 records of the track files
  are counted (`stereo_records_ignored`) and not used.
* DM-VIO has no loop closing, so nothing had to be switched off.

`--native-frontend` runs the unmodified behaviour (`candidates=gradient`,
`motion_prior=0`) with the same configuration files. The patch then only
changes one thing: where upstream calls `exit(1)` after a complete tracking
failure, the runner gets an exception and writes the poses up to that image.

## Options (`--set key=value` of `run_estimator.py`)

| Option | Default | Meaning |
|---|---|---|
| `candidates` | `tracks` | `tracks`: track positions and their neighbours. `tracks+gradient`: the same, and the pixel selector fills up to upstream's 1500 candidates (at least a quarter of them). `gradient`: upstream's pixel selector only. |
| `motion_prior` | `1` | MAGSAC++ start poses for the coarse tracker (see above). |
| `track_neighbors` | `4` | Extra candidate pixels per track, 0 to 4. |
| `track_window` | `8` | Neighbours lie within this many pixels of the track. |
| `track_min_grad` | `10` | Smallest gradient magnitude of a neighbour. |
| `min_track_points` | `0` | If a keyframe gets fewer candidates than this from its tracks, it uses the pixel selector instead (counted in `candidate_keyframes_fallback`). 0: never. |
| `imu_noise` | `tumvi` | IMU noise set: `tumvi` or `euroc` (the values of DM-VIO's `configs/tumvi.yaml` / `configs/euroc.yaml`), or `calib` (the values of the calibration times `imu_noise_factor` and `imu_walk_factor`). |
| `imu_noise_factor`, `imu_walk_factor` | `1` | See `imu_noise=calib`. |
| `integration_sigma` | `0.316227` | GTSAM integration covariance (upstream's value). |
| `mode` | `1` | DSO photometric mode. 1: no photometric calibration, affine brightness estimated per image (what upstream prescribes without a response and vignette calibration). 2: brightness assumed constant. |
| `max_frames` | `0` | Stop after this many images (0: all). |
| `quiet` | `1` | 0 prints DM-VIO's per-iteration output (large). |
| `dmvio.<name>` | | Any setting DM-VIO registers (`IMUSettings.h`, `IMUInitSettings.h`, `MainSettings.cpp`), written to `settings.yaml`, e.g. `--set dmvio.init_pgba_delay=50`. Booleans are written `true` / `false`. |

The default `candidates=tracks` is the mode in which the candidate pixels
really come from the track files. It gives DM-VIO fewer and less evenly spread
points than its own selector. If a run loses tracking or does not initialize,
`candidates=tracks+gradient` is the fallback; it keeps the track candidates
but most points then come from the gradient selector, so it measures the
learned front end less.

## Configuration

* `camera.txt`: `Pinhole fx fy cx cy 0`, the image size, `none`, the image
  size. The images are undistorted already and DSO passes them through. DSO
  halves the image for its pyramid and needs a width and height divisible by a
  power of two (640 x 480 gives 4 levels). For other sizes the file asks DSO's
  undistorter for a centred crop without resampling, and `--crop_x/--crop_y`
  tell the runner the offset to subtract from the track positions.
* `camchain.yaml`: `cam0/T_cam_imu`, which maps IMU-frame points into the
  camera frame (the inverse of `cam0_T_imu_cam` of `calib.txt`).
* `settings.yaml`: IMU noise. DM-VIO's noise values are not sensor densities:
  its own configurations use densities about 100 times the data-sheet values,
  balanced against the photometric weight, and its README recommends trying
  the TUM-VI set first. That set is the default; the calibration's values
  (which other estimators of this benchmark use directly) are available with
  `imu_noise=calib`.
* Fixed by the runner, as `dmvio_dataset` is run for evaluation: `preset=0`
  (1500 candidates, 1000 active points, 5 to 7 keyframes, no real-time
  enforcing: tracking and mapping alternate and no image is skipped),
  `nogui=1`, `useimu=1`, no gamma and vignette files. The gravity magnitude is
  taken from `calib.txt`.
* IMU data per image: all measurements after the previous image time up to
  this image time, each with the time since the one before, and one
  measurement interpolated at exactly the image time. This is the association
  of upstream's `ImageFolderReader::loadIMUData`, which expects that
  interpolated measurement in its input file. `cam_time_offset_s` of
  `calib.txt` is added to the image times first. With the first image the
  runner hands in the measurements of one image period before it; DM-VIO only
  averages them for the gravity direction.

## Output

`estimate.txt` holds every image DM-VIO tracked since the visual initializer
finished, as `dmvio_dataset` writes `resultScaled.txt`: keyframes with their
optimized pose, other images relative to the keyframe they were tracked
against, transformed to world_from_imu with the final scale, gravity direction
and `T_cam_imu`. It is written once at the end, so all poses share one scale.
Timestamps are the integer nanoseconds of `images.csv`.

The scale is metric only if the IMU initialization succeeded: check
`imu_initialized 1` and `scale` in `stats.txt`. With `imu_initialized 0` the
trajectory is in the arbitrary scale of the visual map and has to be aligned
with a similarity (`sim3`), not with `ALIGN = "se3"`.

If DM-VIO resets (failed initialization within the first 250 images, or a
reset requested by its IMU initializer), the poses before the reset are lost,
as upstream; `resets` counts them. `stop_reason` is `end_of_sequence`,
`estimator_failed` (tracking failed entirely or GTSAM threw; exit status 0,
the poses up to there are written), `lost`, `imu_data_ended`, or
`dmvio_called_exit` (DM-VIO called `exit(1)`, e.g. on NaN in its IMU graph;
the poses are written by an exit handler and the exit status is nonzero).
DM-VIO's own log files are written next to it with the prefix `dmvio_`.

## Build

`build.sh` builds GTSAM (tag 4.2a6, commit `fb3f42f7`, the version DM-VIO's
README names, with `GTSAM_POSE3_EXPMAP`, `GTSAM_ROT3_EXPMAP`,
`GTSAM_USE_SYSTEM_EIGEN`, without TBB, tests, examples and the unstable part)
under `$BUILD_ROOT/dmvio/deps`, fetches DM-VIO at commit `e3063280`, applies
the patch and compiles DM-VIO's sources together with the runner using the
`CMakeLists.txt` of this folder. Upstream's own CMake file is not used.

* Pangolin is not needed. The only Pangolin dependency of the library part is
  `pangolin::Var` in `src/util/SettingsUtil.h` (GUI sliders); the patch puts a
  small stand-in behind `KOSHA_NO_PANGOLIN`. The viewer sources are not
  compiled, and DSO's dummy image display is used instead of the OpenCV one,
  so no window is opened.
* libzip, SuiteSparse and librealsense are not needed (`src/live` is not
  compiled; the DSO sources include no SuiteSparse header).
* Sophus and sse2neon are the copies inside the DM-VIO repository.
* The build type is Release (`-O3 -DNDEBUG`; upstream's default keeps the
  assertions). `DMVIO_BUILD_TYPE=RelWithDebInfo bash build.sh` rebuilds with
  assertions.

## Licenses

* DM-VIO and the DSO code in it: GNU GPL v3. The patch and
  `kosha_dmvio_hooks.h` / `kosha_dmvio.cpp`, which are compiled into the same
  program, are distributed under the same license.
* GTSAM: BSD. Sophus (bundled in DM-VIO): MIT. sse2neon (bundled): MIT.
  Eigen: MPL 2.0. Boost: Boost Software License. yaml-cpp: MIT. OpenCV:
  Apache 2.0.

No third-party source is stored in this repository; the patch holds only the
changed lines.
