# DISK + LightGlue + MAGSAC++ front end

This adds a learned front end to AnchorFlow VIO for the Benchmark-VIO
comparison. The estimator (pinned Basalt plus `patches/basalt-f29.patch`) is
unchanged: no C++ was edited and the native build is the one in
[build.md](build.md).

**Status: not yet run on data.** The code was written on a CPU-only machine.
What was checked there: the unit tests, and the scripts end to end against a
stand-in estimator and stand-in networks. DISK, LightGlue, the native build on
the pod and every accuracy number are still to be measured; the stages below
are how.

## How it fits together

```
cam0 images ──> DISK keypoints ──> LightGlue (previous image -> current) ──> MAGSAC++ essential matrix
                                                                                  │ tracks: id -> pixel
                                    tracks/bin/<timestamp_ns>.bin  <──────────────┘
                                                  │ BASALT_TRACKS_DIR, mode "replace"
IMU ───────────────────────────────> basalt_vio (AnchorFlow estimator) ──> trajectory.txt, estimate.txt
```

The patched Basalt already reads tracks from files: `applyExternalTracks` in
`frame_to_frame_optical_flow.h` replaces the output of its optical flow, frame
by frame, with the records of `$BASALT_TRACKS_DIR/<timestamp_ns>.bin`
(`int32 track id, int32 camera, float32 x, float32 y`). So the front end runs
first, over the whole sequence, and the estimator runs second.

| File | Role |
|---|---|
| `learned_frontend/disk_lightglue.py` | The front end, ported from `kosha_vio/frontend.py` of Basalt-VIO-Kosha without its stereo part. DISK and LightGlue come from kornia, MAGSAC++ from OpenCV (`cv2.USAC_MAGSAC`). |
| `learned_frontend/tracks_io.py` | The track file format. |
| `learned_frontend/klt.py` | Optional optical-flow continuation (Kosha version 3), off by default. |
| `scripts/prepare_lamaria_input.py` | One-camera input from the Kosha data layout, with Kosha's calibration handling. |
| `scripts/make_tracks.py` | Runs the front end, writes `tracks/`. |
| `scripts/run_sequence.py --tracks DIR` | Runs the estimator on those tracks. |
| `scripts/evaluate_gt.py` | Comparison with the ground truth, ported from `kosha_vio/evaluation.py`. |
| `scripts/run_benchmark.sh` | The stages: smoke, small, full. |
| `configs/disk_lightglue.json`, `configs/basalt_disk_lightglue.json` | Policy and estimator configuration of this front end. |
| `configs/klt_reference.json` | AnchorFlow's own front end under the same calibration, as the reference. |

Track rules are those of the Kosha front end: the tracks of the previous image
are matched to the detections of the current one; matches that fit the
MAGSAC++ essential matrix (1.5 px, 3 px when the gyroscope reports more than
3 rad/s since the last image) continue their track; the best unmatched
detection of each empty 40 px cell starts a new one. Images go to DISK as they
are: Kosha's CLAHE, bilateral filter and unsharp mask are not ported.

## Setup on the pod

```sh
cd /root
git clone -b anchorflow-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git
cd Benchmark-VIO/anchorflow-vio
bash scripts/setup_runpod.sh
```

The script installs the system packages, creates `.venv`, upgrades pip,
installs `requirements-frontend.txt`, clones Basalt at the pinned commit and
builds the native runtime with `scripts/build_native.py`.

- `/root` is wiped when a RunPod pod restarts. The native build therefore goes
  to `/workspace/prateeth/benchmark-vio-build/anchorflow-vio` and is skipped
  when it is already there; after a restart, clone again and run
  `bash scripts/setup_runpod.sh python`.
- The first native build compiles Basalt's vcpkg dependencies and takes long.
  If `/workspace/prateeth/basalt-vio-code/vcpkg-binary-cache` exists (the
  Basalt-VIO-Kosha build, same Basalt commit), it is used as the package
  cache; whether its packages match depends on compiler and CMake versions.
- A failed build continues from the failed package when the script is run
  again. The log is `setup.log` in the build folder.
- Paths (`DATA_ROOT`, `OUTPUT_ROOT`, `BUILD_ROOT`, `VENV`) are set in
  `scripts/pod_env.sh` and can be overridden from the environment.

## The three runs

```sh
bash scripts/run_benchmark.sh smoke    # simple test: unit tests, then 200 images of R_01_easy end to end
bash scripts/run_benchmark.sh small    # first 1000 images of R_01_easy, compared with the ground truth
bash scripts/run_benchmark.sh full     # R_01_easy, R_02_easy, R_03_easy complete, compared with the ground truth
bash scripts/run_benchmark.sh all      # the three in order; a failing stage stops the rest
```

Input is `$DATA_ROOT/<tag>/{cam0,imu0,calibration.json,gt/pose_gt.txt}`, the
layout Basalt-VIO-Kosha reads (`DATA_ROOT` defaults to
`/workspace/prateeth/lamaria/data/training`). Every run gets its own folder:

```
$OUTPUT_ROOT/disk_lightglue/<tag>/<stage>_<date_time>/
  input/      prepared one-camera view, calib.json, manifest.json
  tracks/     bin/<timestamp_ns>.bin, frame_stats.csv, manifest.json
  run/        trajectory.txt (estimated poses), estimate.txt, native.log, coverage.json, sensor_audit.json
  eval/       metrics.csv, trajectory_plot.png, eval.json
  run.log
$OUTPUT_ROOT/summary_<stage>_<date_time>.csv
```

The smoke stage also checks the numbers (`scripts/check_run.py`): DISK finds
keypoints, at least 30 tracks per image survive LightGlue and MAGSAC++, the
estimator received exactly the observations the front end wrote, it produced
poses for at least half of the images, and ground-truth poses overlap them.

The same stages with AnchorFlow's own optical flow, for the comparison:

```sh
FRONTEND=native_klt bash scripts/run_benchmark.sh full
python scripts/summarize_runs.py "$OUTPUT_ROOT" full_<date_time>    # both front ends, if run with the same STAMP
```

Set `STAMP=<name>` on both invocations to give them the same run name, so that
the summary lists them side by side.

## Comparison with the ground truth

As in Basalt-VIO-Kosha: the estimate is interpolated at the ground-truth
timestamps, aligned rigidly (se3), and `metrics.csv` holds ATE, APE rotation,
RTE and RRE over 1 s, each with rmse, mean, median, std, min and max. Whether
the ground truth holds cam0 or IMU poses is detected from the orientation
error. `eval.json` adds the scale a similarity alignment would choose
(`sim3_scale`, 1.0 = metric scale is right) and the ATE after it.

The scored trajectory is `run/trajectory.txt`, the poses the estimator
produced. `run/estimate.txt` is the LaMAria submission file; it repeats the
first pose for the images before initialisation and is not scored here.

## Calibration

`prepare_lamaria_input.py` follows `kosha_vio/lamaria.py`: cam0 intrinsics and
`T_imu_cam0` from the LaMAria pinhole calibration, and the IMU noise model
Basalt ships for consumer IMUs (accelerometer 1.6e-2, gyroscope 2.82e-4, bias
random walks 1e-3 and 1e-4). IMU samples are used as recorded and no time
offset is applied.

This differs from the frozen AnchorFlow release in two ways, both selectable:

| | Here (default) | AnchorFlow release (`configs/mono.json`) | Option |
|---|---|---|---|
| IMU samples | as recorded | factory rectification (gyroscope and accelerometer matrix and bias) | `--factory-imu configs/factory_imu/cc5c2f57.json` |
| IMU timestamps | unchanged | 4.2 ms subtracted | `--subtract-imu-timestamp-ns 4200000` |

`cc5c2f57.json` is the fixture recovered from R_01_easy. The release looks the
fixture up by the MD5 of the Aria calibration JSON, which the Kosha layout does
not hold, so the file is named explicitly here. Whether R_02_easy and
R_03_easy were recorded with the same device is not checked by this option.
`--imu-intrinsics FILE` applies an `imu_intrinsics.json` written by Kosha's
`check_calibration.py` instead. To use them in the stages:

```sh
PREPARE_EXTRA="--factory-imu configs/factory_imu/cc5c2f57.json --subtract-imu-timestamp-ns 4200000" \
  bash scripts/run_benchmark.sh small
```

## Settings that are first guesses

- `configs/basalt_disk_lightglue.json` is `configs/basalt.json` with
  `vio_obs_std_dev` 0.5 -> 1.0 and `vio_obs_huber_thresh` 1.0 -> 2.0, the
  values Basalt-VIO-Kosha uses for DISK keypoints (they sit on whole pixels).
- Optical-flow continuation is off, so a track ends when DISK does not detect
  its keypoint again or LightGlue does not match it. Kosha measured a track
  life of about six frames in that mode. `TRACKS_EXTRA="--klt"` turns the
  continuation on; `frame_stats.csv` and `tracks/manifest.json` report the
  track age either way.
- The estimator's settings (`BASALT_*` in the policy) are AnchorFlow's, tuned
  for its own optical flow. Only `BASALT_FIXED_TEMPLATE` differs (0: there is
  no template tracker to configure).
- Basalt's optical flow still runs inside the estimator and its result is
  discarded. This costs CPU time, not accuracy.

## Single steps

```sh
P=.venv/bin/python
$P scripts/prepare_lamaria_input.py /workspace/prateeth/lamaria/data/training/R_01_easy out/input --max-frames 1000
$P scripts/make_tracks.py out/input out/tracks
$P scripts/run_sequence.py out/input out/run --runtime <BUILD_ROOT>/native/runtime \
    --policy configs/disk_lightglue.json --tracks out/tracks
$P scripts/evaluate_gt.py out/run --sequence /workspace/prateeth/lamaria/data/training/R_01_easy \
    --calib out/input/calib.json --out-dir out/eval
```

## Credits

DISK (Tyszkiewicz, Fua, Trulls, NeurIPS 2020) and LightGlue (Lindenberger,
Sarlin, Pollefeys, ICCV 2023) are used through
[kornia](https://github.com/kornia/kornia); their pretrained weights are
downloaded at first use and carry their own licenses. MAGSAC++ (Barath, Noskova,
Ivashechkin, Matas, CVPR 2020) is OpenCV's implementation. The front end, the
calibration conversion and the evaluation are ported from
[Basalt-VIO-Kosha](https://github.com/Prateeth8/Basalt-VIO-Kosha) (MIT).
