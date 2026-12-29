# OpenVIO with the Kosha learned front end

[OpenVIO](https://github.com/93won/openvio) (upstream `997de9b`) with the first
front end of [Basalt-VIO-Kosha](https://github.com/Prateeth8/Basalt-VIO-Kosha)
in place of its optical-flow feature tracker: **DISK** keypoints, **LightGlue**
matching (both from kornia) and **MAGSAC++** outlier rejection, run on the
LaMAria sequences `R_01_easy`, `R_02_easy` and `R_03_easy`.

**Status: written on a machine without a compiler or a GPU. Nothing here has
been built or run yet; only the syntax of the Python and shell files was
checked.** The smoke test below is the first real test, and it is written to
say which stage fails.

```
cam0, cam1 ─> preprocessing ─> DISK ─> LightGlue ─> MAGSAC++ ─> tracks/<image>.bin
              (CLAHE,          (keypoints)  (previous image,   (essential      id, camera, x, y
               bilateral,                    cam0 -> cam1)      matrix)              │
               unsharp mask)   + optical flow for unmatched tracks                   │
               + SGBM dense stereo for the cam1 pixels LightGlue misses              ▼
IMU ──────────────────────────────────────────────────────────> vio odometry --tracks_path tracks
cam0 image (patches of lost landmarks) ───────────────────────>   OpenVIO estimator (C++)
                                                                       │
                                              trajectory_tum.txt ──> evaluation against ground truth
```

## Quick start (RunPod GPU pod)

```bash
git clone -b openvio-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git /root/Benchmark-VIO
bash /root/Benchmark-VIO/openvio/kosha/scripts/setup_pod.sh   # packages, .venv (pip upgraded), build

source /root/Benchmark-VIO/openvio/.venv/bin/activate
cd /root/Benchmark-VIO/openvio/kosha
bash scripts/run_benchmark.sh smoke     # 400 frames of R_01_easy, checks every stage
bash scripts/run_benchmark.sh small     # the first 1000 frames of R_01_easy
bash scripts/run_benchmark.sh full      # R_01_easy, R_02_easy, R_03_easy against the ground truth
```

`BASELINE=1 bash scripts/run_benchmark.sh full` also runs OpenVIO's own tracker
with the same configuration, and the table at the end shows both.

Input is read from `/workspace/prateeth/lamaria/data/training/<tag>/` with
`cam0`, `cam1`, `imu0`, `calibration.json` and `gt/pose_gt.txt`, the folders
Basalt-VIO-Kosha reads (`DATA_ROOT`). Results go to
`/workspace/prateeth/lamaria/benchmark-vio-out/openvio/<tag>/<stage>_<date_time>/`
(`OUTPUT_ROOT`, `RUN_NAME`). One sequence by hand:

```bash
python run_openvio.py R_01_easy --max-frames 1000
python run_openvio.py R_01_easy --frontend klt                  # OpenVIO's own tracker
python run_openvio.py R_02_easy --tracks-from <earlier run>     # other estimator settings, same tracks
python run_openvio.py R_01_easy --vio-set estimator.max_landmarks=100
```

## What was changed in OpenVIO

`vio odometry` (and `vio gui`) take three new flags; without them OpenVIO runs
as before.

| Flag | Meaning |
|---|---|
| `--tracks_path DIR` | External front end: the features of every image are read from `DIR/<image name>.bin` instead of being tracked by optical flow. |
| `--max_images N` | Process the first N images. |
| `--frames_path FILE` | One CSV line per image with a state: counts, position, velocity, biases, time offset. |

A track file holds little-endian records of `int32 track id, int32 camera,
float32 x, float32 y`. One id is one point across images; `camera` 1 is the
pixel of the same point in the second camera.

| File | Change |
|---|---|
| `src/vio/feature/feature_tracker.{h,cc}` | `SetExternalFeatures()` fills the frame from the tracks in place of `TrackFeatures()`: a track continues the feature of the previous frame with the same external id (track length + 1), any other track gets a new id; pixels outside the trackable region are dropped, then the per-cell cap applies; the losses are recorded with their reason. `CheckExternalStereo()` takes the camera-1 pixels in place of `MatchStereo()` and applies its two checks (distance to the epipolar plane, both rays meet in front of the cameras). `TrackFeatures()` and `MatchStereo()` are untouched. |
| `src/vio/odometry/visual_inertial_odometry.{h,cc}` | `ProcessImage()` takes optional tracks and calls the two functions above. Landmark search, initialization and the estimator are unchanged. |
| `src/vio/pipeline/odometry_pipeline.{h,cc}` | Reads the track file of every image, `--max_images`, `--frames_path`, a summary line `External tracks: ...`. The camera-1 images are not read with track files. |
| `src/vio/apps/vio.cc` | The three flags. |

Because the frame is filled the same way, OpenVIO's landmark search works on
the learned tracks: a landmark whose track the front end ends is searched at
its predicted pixel by patch correlation, as with the optical-flow tracker. A
landmark found that way is found again by the search in every later image (the
track files do not know about it), not by optical flow. `--vio-set
estimator.landmark_dormant_time=0` turns the search off.

## The front end

`kosha_openvio/frontend.py` is `kosha_vio/frontend.py` of Basalt-VIO-Kosha
(its `--frontend disk`), with `klt.py`, `stereo.py` and `preprocess.py`,
copied unchanged. Per frame:

1. CLAHE, noise-adaptive bilateral filter, unsharp mask (`--no-preprocess`).
2. DISK detects up to 1024 keypoints in cam0 (`--max-detections`).
3. LightGlue matches the active tracks of the previous frame to them.
4. Tracks LightGlue does not match are followed by optical flow for up to 10
   frames (`--no-klt` turns this off: the front end of versions 1-2).
5. MAGSAC++ fits an essential matrix to matches and flow tracks together
   (1.5 px, `--magsac-px`; twice that on sudden motion) and removes outliers.
6. A new track starts on the best detection of every 40 px cell without a
   track (`--grid-size`).
7. Stereo (`--stereo both|sgbm|lightglue|none`): the cam1 pixel of a track
   comes from LightGlue, or from rectification + SGBM where LightGlue has no
   match. On Aria the cameras point 75 degrees apart, so only tracks in the
   shared strip get one.

## Calibration

`kosha_openvio/calibration.py` reads the LaMAria pinhole `calibration.json`
(or a `basalt_calib.json` of Basalt-VIO-Kosha) and writes
`openvio_config.yaml` per run:

- `camera`, `camera1`: `PINHOLE_RADTAN` with zero distortion (the ASL images
  are undistorted), `fx fy cx cy` and the image size from the file.
- `rig.imu_from_camera`, `rig.imu_from_camera1`: `T_b_s` of the cameras. The
  body frame is the right IMU, so this is `T_imu_cam`, the same reading as in
  Basalt-VIO-Kosha. Checked against `R_01_easy`: 75.2 degrees between the
  optical axes, 13.8 cm baseline.
- `imu`: `--imu-noise openvio` (default) uses the noise OpenVIO ships for a
  hand-held consumer IMU (`config/tum_vi.yaml`); `kosha` the model of
  Basalt-VIO-Kosha; `datasheet` the densities of the file.
- The method settings come from `configs/lamaria.yaml`: the values of
  OpenVIO's `config/tum_vi_stereo.yaml` with the pixel thresholds converted to
  this image scale. OpenVIO estimates the camera-IMU time offset and
  extrinsics online, starting from these values.

The IMU samples of the ASL folders are raw (no factory rectification). OpenVIO
estimates the biases; `--imu-intrinsics imu_intrinsics.json` applies the file
written by `check_calibration.py` of Basalt-VIO-Kosha.

## Evaluation

`kosha_openvio/evaluation.py` is the file of Basalt-VIO-Kosha, unchanged, and
`run_openvio.py` calls it the same way: the estimate is interpolated at the
ground-truth time stamps, aligned with SE(3) (`--align sim3` adds scale), and
ATE, APE rotation, RTE and RRE over 1 s are written to `metrics.csv` with
rmse, mean, median, std, min, max. The sensor the ground truth refers to (cam0
or IMU) is detected as there. `trajectory_plot.png` shows estimate and ground
truth. The run also prints which part of the sequence the estimate covers: a
run that stops early has a small ATE over a short piece.

## Settings that are guesses until the first runs

- `estimator.pixel_sigma` and `initializer.pixel_sigma` are set to 1.5 px for
  the learned tracks (`--pixel-sigma`); OpenVIO uses 1.0 for sub-pixel optical
  flow. Basalt-VIO-Kosha doubled Basalt's value for the same reason.
- The number of tracks is set by the front end, not by OpenVIO's
  `feature_tracker.max_features` (200, and 50 while initializing). In the
  version 1 run of Basalt-VIO-Kosha on `R_02_easy` the front end gave about
  165 tracks per frame, before the optical-flow continuation was added. Fewer
  tracks: a larger `--grid-size`.
- `configs/lamaria.yaml` was not tuned on LaMAria.

## Layout

```
run_openvio.py             one sequence: tracks -> vio -> evaluation
kosha_openvio/
  frontend.py klt.py stereo.py preprocess.py   front end (from Basalt-VIO-Kosha)
  dataset.py evaluation.py plotting.py         reader, metrics, plot (from Basalt-VIO-Kosha)
  calibration.py           LaMAria calibration -> rig for the front end, OpenVIO YAML
  tracks_io.py             track files
configs/lamaria.yaml       method settings for OpenVIO
scripts/setup_pod.sh       packages, Python environment, build
scripts/run_benchmark.sh   smoke / small / full / all
scripts/summarize.py       table of the runs
requirements.txt
```
