# DISK + LightGlue + MAGSAC++ front end for six estimators

The first front end of [Basalt-VIO-Kosha](https://github.com/Prateeth8/Basalt-VIO-Kosha)
(DISK keypoints, LightGlue matching from kornia, MAGSAC++ essential-matrix
outlier rejection) attached to the estimators this folder holds configuration
files for: **OpenVINS, VINS-Fusion, ORB-SLAM2, ROVIO, EnVIO and DM-VIO**. Each
one runs on the LaMAria sequences and is compared with the ground truth the
way Basalt-VIO-Kosha does it.

**State: written and checked on a machine without a compiler or GPU. Nothing
here has been built or run on data yet.** The Python parts are covered by 103
unit tests; the C++ runners were checked by reading them against the upstream
sources, and parts of them by a compiler front end (see the `README.md` of
each estimator for what exactly). Expect compile errors on the first pod
build; `scripts/setup_runpod.sh` builds each estimator on its own and prints
the failing log.

## How it works

```
<data-root>/<tag>/{cam0,cam1,imu0,calibration.json,gt/pose_gt.txt}      LaMAria, ASL layout
      │  scripts/prepare_sequence.py      calibration as in Basalt-VIO-Kosha
      ▼
<run>/input/                              images.csv, imu.csv, calib.txt
      │  scripts/make_tracks.py           DISK + LightGlue + MAGSAC++ on the GPU, once per sequence
      ▼
<run>/tracks/                             per image: track id, camera, pixel; relative camera motion
      │  scripts/run_estimator.py <system>      kosha_<system>: the estimator without ROS
      ▼
<run>/<system>/run/estimate.txt           timestamp_ns tx ty tz qx qy qz qw
      │  scripts/evaluate_gt.py
      ▼
<run>/<system>/eval/                      metrics.csv (ATE, APE rotation, RTE, RRE), trajectory_plot.png
```

The front end runs once per sequence and writes track files. Every estimator
reads the same files instead of running its own detection, tracking and
outlier rejection between images, so all six are compared on identical image
measurements. The estimators are built from pinned upstream sources without
ROS; `native/<system>/build.sh` clones, patches and compiles each.

| Estimator | Sensors used | What the track files replace | Details |
|---|---|---|---|
| OpenVINS | 2 cameras + IMU | FAST + KLT + RANSAC. Tracks fill its feature database through `TrackSIM`; its own initialization and MSCKF/SLAM updates run unchanged. No upstream patch. | [native/openvins](native/openvins/README.md) |
| VINS-Fusion | 2 cameras + IMU | `FeatureTracker::trackImage` (corners, LK in time and between the cameras). Tracks go to `Estimator::inputFeature`. Sources: the copy in `../vins_estimator`, patched in a build copy. | [native/vins_fusion](native/vins_fusion/README.md) |
| ORB-SLAM2 | camera 0, no IMU | ORB extraction and every descriptor match. Keypoints are the track positions; map points are associated by track id. Loop closing is off (it needs ORB descriptors). Monocular: scale is free, evaluated with a similarity alignment. | [native/orbslam2](native/orbslam2/README.md) |
| ROVIO | camera 0 + IMU | FAST candidates and the patch alignment. Each filter feature is bound to a track; its measurement is the track's pixel (reprojection update instead of the photometric one). 25 feature slots, as upstream. | [native/rovio](native/rovio/README.md) |
| EnVIO | 2 cameras + IMU | Its detector, stereo LK and feature propagation. Features are anchored at track pixels; default update is a reprojection update on the tracked pixel (`--set update=photometric` keeps the original one). Tracks without a stereo match enter with a depth prior. | [native/envio](native/envio/README.md) |
| DM-VIO | camera 0 + IMU | A direct method has no keypoints. The tracks decide where candidate pixels of a keyframe are taken (track positions and up to 4 high-gradient neighbours), and the MAGSAC++ relative motion is the first start pose of the coarse tracker until the IMU is initialized. The photometric optimization itself is unchanged. | [native/dmvio](native/dmvio/README.md) |

Two things to know before reading results:

- ORB-SLAM2 has no metric scale; DM-VIO has one only after its IMU
  initialization succeeded (`imu_initialized` in `stats.txt`). The summary
  table therefore always lists the scale of a similarity alignment and the
  ATE with it next to the rigid one.
- ORB-SLAM2 cannot relocalize without descriptors. When tracking is lost it
  starts a new map; `estimate.txt` holds the longest map (`segments` in
  `stats.txt`, the others in `estimate_segment_<k>.txt`). Compare `poses`
  with `frames`.

`REFERENCE=1` runs every estimator a second time with its original front end
(`--native-frontend`) on the same input, as the baseline.

## On the pod

The laptop only holds the code; everything below runs on the RunPod pod.

```bash
mkdir -p /root/vins-application && cd /root/vins-application
git clone -b vins-application-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git
cd Benchmark-VIO/vins-application/kosha

bash scripts/setup_runpod.sh             # venv + pip upgrade + requirements, unit tests, the six native builds
bash scripts/run_benchmark.sh smoke      # simple test: unit tests, then 200 images of R_01_easy through every estimator
bash scripts/run_benchmark.sh small      # first 1000 images of R_01_easy, compared with the ground truth
bash scripts/run_benchmark.sh full       # R_01_easy, R_02_easy, R_03_easy complete, compared with the ground truth
```

`setup_runpod.sh` creates the Python environment in `.venv` (inside this
folder), upgrades pip, installs `requirements.txt` and runs the unit tests;
then it installs the Ubuntu packages listed in `native/*/apt.txt` and builds
the six runners into `/workspace/prateeth/benchmark-vio-build/vins-application/bin`.
The builds are on the persistent volume, so after a pod restart only
`bash scripts/setup_runpod.sh python` is needed again. A build that fails does
not stop the others; the script ends with the list of built and failed
estimators and the last lines of each failing `build.log`. The longest build
is GTSAM for DM-VIO (10 to 20 minutes); the others take a few minutes each.

Useful variations:

```bash
SYSTEMS="openvins vins_fusion" bash scripts/setup_runpod.sh native    # build selected estimators
FORCE=1 SYSTEMS=rovio bash scripts/setup_runpod.sh native             # rebuild one
SYSTEMS="openvins vins_fusion" bash scripts/run_benchmark.sh small    # run selected estimators
REFERENCE=1 bash scripts/run_benchmark.sh small                       # also with the original front ends
SET_dmvio="candidates=tracks+gradient" bash scripts/run_benchmark.sh small    # an option of one estimator
PREPARE_EXTRA="--imu-noise datasheet" bash scripts/run_benchmark.sh small
bash scripts/run_benchmark.sh full R_04_medium                        # other sequences
```

Paths (`scripts/pod_env.sh`, each can be set in the environment):

| Variable | Default |
|---|---|
| `DATA_ROOT` | `/workspace/prateeth/lamaria/data/training` |
| `OUTPUT_ROOT` | `/workspace/prateeth/lamaria/benchmark-vio-out/vins-application` |
| `BUILD_ROOT` | `/workspace/prateeth/benchmark-vio-build/vins-application` |
| `VENV` | `.venv` in this folder |

## Results

```
$OUTPUT_ROOT/<tag>/<stage>_<date_time>/
    input/  tracks/                  shared by all estimators
    <system>/run/                    estimate.txt, stats.txt, native.log, run.json, the estimator's config
    <system>/eval/                   metrics.csv, eval.json, trajectory_plot.png
    <system>_native/...              the same with the original front end (REFERENCE=1)
    run.log
$OUTPUT_ROOT/summary_<stage>_<date_time>.csv
```

Each stage ends with a table: per sequence and estimator the number of poses,
the share of images with a pose, ATE, APE rotation, RTE and RRE (RMSE), the
scale of a similarity alignment and the run time.

The comparison is that of Basalt-VIO-Kosha (`kosha_vio/evaluation.py`): the
estimate is interpolated at the ground-truth timestamps, aligned rigidly
(Umeyama; with scale for ORB-SLAM2), then ATE, APE rotation and the relative
errors over 1 s are computed. Whether the ground truth refers to camera 0 or
to the IMU is detected as there (the frame with the smaller median rotation
error).

The simple test passes when the tracks are usable and every built estimator
ran to the end, consumed track records and wrote at least 3 poses. It does
not judge accuracy.

## Calibration

`prepare_sequence.py` reads the LaMAria pinhole calibration of the sequence
folder exactly as Basalt-VIO-Kosha does (`kosha_vio/lamaria.py`): pinhole
cameras without distortion, `T_b_s` of a camera as `T_imu_cam`, the IMU as
body frame. The IMU noise is by default the "tuned" model Basalt-VIO-Kosha
uses since its version 3 (`--imu-noise datasheet` takes the values of the
file). `--imu-intrinsics FILE` applies the `imu_intrinsics.json` of its
`check_calibration.py` to the raw IMU samples. Each estimator's configuration
is generated from these numbers by `kosha_frontend/systems/<system>.py`; how
an estimator interprets noise values differs and is described in its README
(for example DM-VIO defaults to its own TUM-VI noise set, VINS-Fusion gets
per-sample values).

## Layout

```
kosha_frontend/
  frontend.py        DISK + LightGlue + MAGSAC++ and track management (Basalt-VIO-Kosha, first version)
  preprocess.py      noise-adaptive bilateral filter, sudden-motion flag (same origin)
  calibration.py     LaMAria calibration
  dataset.py         ASL folder reader
  tracks_io.py       track file format
  evaluation.py      ATE, APE rotation, RTE, RRE (same origin)
  plotting.py        trajectory plot
  systems/           per estimator: configuration writer, output frame, alignment
native/
  common/kosha_io.hpp    input/output of all runners (standard library only)
  <system>/              runner, patches, build.sh, apt.txt, README.md
scripts/
  setup_runpod.sh  run_benchmark.sh  pod_env.sh
  prepare_sequence.py  make_tracks.py  check_tracks.py
  run_estimator.py  evaluate_gt.py  summarize_runs.py
tests/               unit tests (no GPU, no binaries; the front-end test uses stand-in networks)
docs/adapter_contract.md   what a runner reads and writes
```
