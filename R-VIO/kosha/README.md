# R-VIO with a DISK + LightGlue + MAGSAC++ front end

[R-VIO](https://github.com/rpng/R-VIO) (robocentric visual-inertial odometry,
upstream `48757e5`) with its visual front end replaced, run on the LaMAria
sequences `R_01_easy`, `R_02_easy`, `R_03_easy` and compared with the ground
truth. The front end, the calibration handling and the evaluation follow
[Basalt-VIO-Kosha](https://github.com/Prateeth8/Basalt-VIO-Kosha) (its first
front end: DISK and LightGlue from kornia, MAGSAC++ from OpenCV).

**Status: written, not yet built or run.** Nothing here has been compiled or
executed; the first `setup_pod.sh` and `run_benchmark.sh smoke` on the pod are
the first test of the C++ and of the pipeline.

## What changed

| | original R-VIO | here |
|---|---|---|
| features | Shi-Tomasi corners (`FeatureDetector`) | DISK keypoints |
| tracking | KLT optical flow, image to image | LightGlue matches, image to image |
| outlier rejection | 2-point RANSAC with the gyroscope rotation | MAGSAC++ essential matrix |
| filter (propagation, update, sliding window) | | unchanged |
| runs as | ROS node on a bag | `rvio_offline`, no ROS, on an ASL folder |

The pipeline has two programs:

1. `kosha/run_rvio.py` runs the front end on the GPU over cam0 (R-VIO is
   monocular; cam1 is not used) and writes `tracks.txt`: for every image the
   list of `track id, u, v`.
2. `rvio_offline` (C++) reads the settings, the IMU file and `tracks.txt`, and
   runs the R-VIO filter. `src/rvio/TrackReader.cc` takes the place of
   `Tracker.cc` and hands the features to the update by the same rules (a
   feature is used when its track ends after at least 3 images, or when it
   reaches 15 images).

Files:

| File | Content |
|---|---|
| `kosha/kosha_rvio/frontend.py` | DISK + LightGlue + MAGSAC++ tracking on cam0 |
| `kosha/kosha_rvio/calibration.py` | LaMAria `calibration.json` -> R-VIO settings (YAML) |
| `kosha/kosha_rvio/evaluation.py` | ATE, APE rotation, RTE, RRE (copy from Basalt-VIO-Kosha) |
| `kosha/run_rvio.py` | settings, front end, filter, evaluation for one or more sequences |
| `src/rvio/TrackReader.{h,cc}` | reads `tracks.txt`, replaces `Tracker` in `rvio_offline` |
| `src/rvio_offline.cc` | R-VIO on recorded data without ROS |
| `src/rvio/RosCompat.h`, `System.*`, `Updater.*`, `CMakeLists.txt` | ROS parts behind `RVIO_WITH_ROS`; the ROS node still builds where catkin is found |

## Run on the pod

```bash
git clone -b rvio-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git /root/Benchmark-VIO
bash /root/Benchmark-VIO/R-VIO/kosha/scripts/setup_pod.sh    # packages, .venv, pip, build, checks

cd /root/Benchmark-VIO/R-VIO/kosha
bash scripts/run_benchmark.sh smoke     # 300 images of R_01_easy, every stage checked
bash scripts/run_benchmark.sh small     # first 1000 images of R_01_easy vs ground truth
bash scripts/run_benchmark.sh full      # R_01_easy R_02_easy R_03_easy complete vs ground truth
bash scripts/run_benchmark.sh all       # the three in order; stops at the first failure
```

`setup_pod.sh` creates the Python environment `R-VIO/.venv`, upgrades pip,
installs `kosha/requirements.txt`, builds `rvio_offline` and checks that the
GPU, MAGSAC++ and the DISK and LightGlue weights work. The scripts use the
environment themselves; activate it (`source /root/Benchmark-VIO/R-VIO/.venv/bin/activate`)
only to call `run_rvio.py` by hand.

Paths (override from the environment, see `scripts/pod_env.sh`):

| | default |
|---|---|
| `DATA_ROOT` | `/workspace/prateeth/lamaria/data/training` with `<tag>/{cam0,imu0,calibration.json,gt/pose_gt.txt}` |
| `OUTPUT_ROOT` | `/workspace/prateeth/lamaria/benchmark-vio-out/R-VIO` |
| `BUILD_DIR` | `/workspace/prateeth/benchmark-vio-build/R-VIO/build` |

## Output

`$OUTPUT_ROOT/<tag>/<stage>_<date_time>/`:

| File | Content |
|---|---|
| `rvio_settings.yaml` | settings given to R-VIO (calibration, IMU noise, tracker) |
| `tracks.txt`, `frame_stats.csv` | front-end tracks; per image: detections, matches, tracks continued, track age |
| `estimate.txt` | `timestamp [ns] px py pz qx qy qz qw`, pose of the IMU in R-VIO's world frame |
| `states.csv` | per pose: velocity, biases, features given to and used by the update, timing |
| `metrics.csv`, `metrics_sim3.csv` | ATE, APE rotation, RTE, RRE with rigid and with similarity alignment |
| `trajectory_plot.png` | estimate against ground truth |
| `summary.json`, `run.log`, `rvio.log` | numbers of the run; logs |

`$OUTPUT_ROOT/summary_<stage>_<date_time>.csv` has one line per sequence.

## Comparison with the ground truth

As in Basalt-VIO-Kosha: the estimate is interpolated at the ground-truth
timestamps, aligned to the ground truth, and compared.

- `metrics.csv` uses a rigid alignment (SE3). R-VIO gets its scale from the
  IMU, so a scale error counts as an error here.
- `metrics_sim3.csv` also fits a scale. Its `alignment_scale` shows how far the
  scale of the estimate is off (1 = correct).
- The frame the ground-truth poses refer to (IMU or cam0) is detected from the
  orientation error, as in Basalt-VIO-Kosha (`--gt-sensor` to force it).

## Calibration

From the LaMAria `calibration.json` (pinhole model, undistorted images):

- cam0 intrinsics; distortion coefficients zero.
- `Camera.T_BC0` = `T_b_s` of cam0: the body frame is the IMU.
- IMU noise: the "tuned" model of Basalt-VIO-Kosha by default
  (`--imu-noise datasheet` for the values of the file).
- Feature noise 1 px (`--sigma-px`), camera rate from the image timestamps,
  IMU rate from the IMU timestamps, time offset 0 (`--time-offset-ms`).

## Options worth knowing

`EXTRA="..." bash scripts/run_benchmark.sh small` passes options to `run_rvio.py`.

| Option | Effect |
|---|---|
| `--tracks <tracks.txt>` | skip the front end and repeat the filter with other settings (seconds instead of minutes) |
| `--klt` | follow the tracks LightGlue does not match with optical flow (longer tracks; off by default, the front end is DISK + LightGlue + MAGSAC++ only) |
| `--max-features 300`, `--grid-size 40`, `--max-detections 1024`, `--inlier-px 1.5` | front end |
| `--init-velocity-sigma`, `--init-gravity-sigma` | initial uncertainty of velocity and gravity direction, see below |

## Known limits

- **Start in motion.** R-VIO initializes by averaging the IMU while the device
  stands still, then starts with velocity zero and no uncertainty on it. In
  the three LaMAria sequences the device moves within the first 0.5 s
  (measured on earlier Basalt-VIO-Kosha estimates), so the start is poor by
  design. If the scale or the first seconds are off, try
  `EXTRA="--init-velocity-sigma 0.5 --init-gravity-sigma 0.05"`. Both default
  to 0, which is the original behaviour. The values 0.5 and 0.05 are
  suggestions, not tested.
- **No reference run with the original front end.** `rvio_offline` reads
  tracks only; the KLT front end still needs ROS (and OpenCV 3: `Tracker.cc`
  uses the old C API).
- **Feature accuracy.** DISK keypoints are not refined to sub-pixel accuracy,
  unlike R-VIO's corners; the filter is told 1 px.
