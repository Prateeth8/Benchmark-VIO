# OKVIS2 with a DISK + LightGlue + MAGSAC++ front end

[OKVIS2](https://github.com/ethz-mrl/okvis2) (upstream `b348162`) with the
front end of the first Basalt-VIO-Kosha version: **DISK** keypoints,
**LightGlue** matching (both from kornia) and **MAGSAC++** verification.
It runs on the LaMAria sequences `R_01_easy`, `R_02_easy`, `R_03_easy` with
the calibration handling and the evaluation of
[Basalt-VIO-Kosha](https://github.com/Prateeth8/Basalt-VIO-Kosha).

**Status: code written; not yet compiled or run.** The development machine
has no compiler and no GPU, so only the Python and shell syntax was checked.
The first thing to do on the pod is `setup_pod.sh` (it compiles the C++
changes) and then the smoke test.

## How it works

OKVIS2 detects BRISK keypoints and associates them only by comparing their
48-byte BRISK descriptors (Hamming distance below 60). All of its matching,
stereo triangulation, RANSAC and its estimator are built on that.

The learned front end is put in without touching any of this:

1. **Python, GPU, before OKVIS2 starts** (`kosha_okvis2/frontend.py`): for
   every frame and camera, DISK keypoints; LightGlue matches to the previous
   frame of the same camera, kept if they are MAGSAC++ inliers of an essential
   matrix; LightGlue matches to up to two older *anchor* frames, which find
   tracks again that were lost for some frames; LightGlue matches between
   cam0 and cam1, kept if they agree with the calibrated rig (epipolar
   distance, positive depth). Every keypoint gets a **track id**; matched
   keypoints share one. Two ids are merged only if that never puts the same
   id twice into one image. Result: `tracks.bin`.
2. **C++, in OKVIS2** (`okvis::ExternalTracks`): `Frontend::detectAndDescribe`
   takes the keypoints of the frame from `tracks.bin` instead of running
   BRISK. The descriptor of a keypoint is a fixed pseudo-random 48-byte code
   of its track id. Keypoints of one track therefore have Hamming distance 0,
   keypoints of different tracks about 192, far above the threshold of 60, so
   OKVIS2 associates exactly the keypoints the front end matched. Its own
   checks (reprojection, RANSAC, triangulation) still run on top.

Changes to upstream files are small: `Frontend.hpp/.cpp` (use the external
keypoints), `ThreadedSlam.hpp` (setter), two `CMakeLists.txt`. New files:
`okvis_frontend/{include/okvis,src}/ExternalTracks.{hpp,cpp}` and
`okvis_apps/src/okvis_app_kosha.cpp`, a headless application (no windows;
output folder as argument; additionally writes the tracking state per frame).
Without a tracks file the application is plain OKVIS2, which gives the
baseline (`--frontend brisk`).

### Limitation: no loop closure with the learned front end

OKVIS2 recognises places with a bag-of-words vocabulary of BRISK descriptors.
The codes used here carry no appearance information, so place recognition
cannot work and is switched off for `--frontend disk` (it stays on for the
BRISK baseline). The result is visual-inertial odometry with OKVIS2's
keyframe window, comparable to Basalt, not full SLAM. Keep this in mind when
comparing with the baseline on sequences that revisit places.

## Setup on the pod

```bash
git clone -b okvis2-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git /root/Benchmark-VIO
bash /root/Benchmark-VIO/okvis2/kosha/scripts/setup_pod.sh
```

The script installs the system packages, creates the Python environment
`okvis2/.venv` (pip upgraded, `requirements.txt` installed), fetches brisk,
DBoW2, ceres-solver and opengv at the commits OKVIS2 pins, and builds
`okvis2/build/okvis_app_kosha`. It can be run again after a failure.
Everything is on the pod's local disk (the `/workspace` volume refuses the
file operations git and CMake need), and `/root` is wiped when a pod
restarts: clone and run the script again then.

## The three tests

```bash
source /root/Benchmark-VIO/okvis2/.venv/bin/activate
cd /root/Benchmark-VIO/okvis2/kosha
bash scripts/run_benchmark.sh smoke     # simple test: 200 frames of R_01_easy
bash scripts/run_benchmark.sh small     # 1000 frames of R_01_easy, compared with GT
bash scripts/run_benchmark.sh full      # R_01_easy, R_02_easy, R_03_easy complete, compared with GT
```

- `smoke` checks the environment, the track bookkeeping (`selftest.py`), then
  runs 200 frames and verifies every stage: tracks continue from frame to
  frame, no id twice in an image, OKVIS2 read exactly the frames and
  keypoints that were written, a pose for at least 80 % of the frames,
  tracking not lost, landmarks present, metrics written. It ends with
  `SMOKE TEST PASSED` or says what failed.
- `small` and `full` end with a table per sequence: ATE, APE rotation, RTE,
  RRE, scale.
- `BASELINE=1 bash scripts/run_benchmark.sh full` also runs unmodified
  OKVIS2 (BRISK, loop closures on) and prints both tables.

Data is expected in `/workspace/prateeth/lamaria/data/training/<tag>/`
(`cam0`, `cam1`, `imu0`, `calibration.json`, `gt/pose_gt.txt`), results go to
`/workspace/prateeth/lamaria/benchmark-vio-out/okvis2/<tag>/<run-name>/`
(`DATA_ROOT`, `OUTPUT_ROOT`, `RUN_NAME` change that).

A single run, with options:

```bash
python run_okvis2.py R_01_easy --max-frames 1000 --run-name test
python run_okvis2.py R_01_easy --frontend brisk              # baseline
python run_okvis2.py R_01_easy --tracks <run>/tracks.bin     # reuse the front end result
python run_okvis2.py --help
```

## Calibration

As in Basalt-VIO-Kosha, `calibration.json` of the sequence is used directly:
the images are already undistorted pinhole images, so OKVIS2 gets the
intrinsics with zero distortion and `T_SC = T_imu_cam` (OKVIS2's sensor frame
is the IMU). OKVIS2's online refinement of the camera extrinsics is off.
The IMU noise defaults to OKVIS2's own values (`--imu-noise okvis`);
`--imu-noise basalt` uses the values Basalt-VIO-Kosha runs with and
`--imu-noise-scale` scales them. The IMU data is used as recorded (no
intrinsics correction, as in Basalt-VIO-Kosha's default).

## Evaluation

Identical to Basalt-VIO-Kosha (`kosha_okvis2/evaluation.py` is its
`kosha_vio/evaluation.py`): the estimate is associated with the ground truth
by time, aligned with SE(3) (no scale), and ATE, APE rotation, RTE and RRE
are written to `metrics.csv`; the ground-truth sensor (IMU or camera) is
detected automatically. A sim3 alignment is run in addition only to report
the scale of the estimate.

Two trajectories are evaluated:

| File | What | Metrics |
|---|---|---|
| `estimate.txt` | the pose at the time each frame was processed (causal; what Basalt's output is too) | `metrics.csv`, `trajectory_plot.png` |
| `estimate_final.txt` | all states after the last optimisation | `metrics_final.csv`, `trajectory_plot_final.png` |

Compare `metrics.csv` with Basalt-VIO-Kosha's numbers.

Other outputs: `tracks.bin`, `frontend_stats.csv`, `frontend_summary.json`
(front end), `okvis2_config.yaml`, `okvis2.log`, `states.csv` (tracking
quality and landmarks per frame), `run_summary.json`, `run.log`.

## Options worth knowing

| Option | Default | Meaning |
|---|---|---|
| `--max-detections` | 768 | DISK keypoints per image |
| `--magsac-px` | 1.5 | MAGSAC++ threshold |
| `--anchors` | 2 | older frames a new frame is also matched to; 0 = frame to frame only |
| `--no-stereo` | | no cam0-cam1 matching |
| `--keypoint-sigma-px` | 1.0 | measurement noise OKVIS2 assumes for a keypoint |
| `--loop-closures` | auto | off for `disk`, on for `brisk` |
| `--imu-noise`, `--imu-noise-scale` | okvis, 1 | IMU noise model |
| `--okvis-set SECTION.KEY=VALUE` | | any value of the OKVIS2 configuration |

## Licenses

OKVIS2: BSD 3-clause (see `../LICENSE`). DISK weights and LightGlue as
distributed with kornia (Apache 2.0).
