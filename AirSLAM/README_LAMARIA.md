# AirSLAM with a DISK + LightGlue + MAGSAC++ front end, on LaMAria

This folder is [AirSLAM](https://github.com/sair-lab/AirSLAM) (commit `cde5830`, GPL-3.0, see `LICENSE.md`
and the original `README.md`) with one more front end and what is needed to run it on the LaMAria sequences
`R_01_easy`, `R_02_easy` and `R_03_easy` and compare the result with the ground truth.

The front end is the one Basalt-VIO-Kosha started with:

```
cam0 ──> DISK keypoints (kornia) ──> LightGlue (kornia) ──> MAGSAC++ (OpenCV) ──> AirSLAM tracking,
            1024 per image             to the last keyframe    essential matrix      local bundle adjustment,
cam1 ──> DISK ──> LightGlue cam0-cam1 ──> triangulation with the calibration        IMU preintegration
            (keyframes only)               = depth of the stereo points
```

AirSLAM's back end (tracking, keyframes, local map optimization, IMU) is unchanged. Its own networks
(SuperPoint / PLNet and LightGlue with TensorRT) are still there and are still the default; the new front end is
selected in the config file with

```yaml
frontend:
  type: disk_lightglue
```

Nothing of this has been compiled or run yet on the machine it was written on (no compiler, no GPU). The first
build and the first run happen on the pod; `scripts/setup_pod.sh` stops at the first error and keeps the log in
`setup.log`.

## Setup on the pod

```bash
cd /root
git clone -b airslam-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git
bash Benchmark-VIO/AirSLAM/scripts/setup_pod.sh
```

(`-b airslam-disk-lightglue` until that branch is merged into `main`.) The script installs the system packages, creates the Python environment `/root/Benchmark-VIO/.venv`, upgrades pip,
installs `requirements.txt`, builds g2o, builds `build/airslam_vo` and checks that DISK and LightGlue run on the
GPU. It needs Ubuntu 22.04 or newer (OpenCV >= 4.5 for MAGSAC++). ROS and TensorRT are not needed.

`/root` is cleared when a RunPod pod restarts; the results go to `/workspace`. After a restart run the three lines
again, or clone into `/workspace` instead.

## Runs

```bash
source /root/Benchmark-VIO/.venv/bin/activate
cd /root/Benchmark-VIO/AirSLAM

bash scripts/run_lamaria_tests.sh smoke    # simple test: networks, then 200 frames of R_01_easy with checks
bash scripts/run_lamaria_tests.sh small    # 1000 frames of R_01_easy, compared with the ground truth
bash scripts/run_lamaria_tests.sh full     # R_01_easy, R_02_easy, R_03_easy complete, compared with the ground truth
bash scripts/run_lamaria_tests.sh          # all three, stops at the first failure
```

Or directly:

```bash
python lamaria/run_airslam.py R_01_easy --max-frames 1000
python lamaria/run_airslam.py R_01_easy R_02_easy R_03_easy
python lamaria/run_airslam.py -h
```

Input: `<data-root>/<tag>/{cam0,cam1,imu0,calibration.json,gt/pose_gt.txt}`, default data root
`/workspace/prateeth/lamaria/data/training` (the folders Basalt-VIO-Kosha uses).
Output: `<output-root>/<tag>/<run-name>/`, default output root
`/workspace/prateeth/lamaria/airslam-out/disk_lightglue`; the run name is the date and time unless `--run-name`
is given, so nothing is overwritten.

| File | Content |
|---|---|
| `metrics.csv` | all frames against the ground truth: ATE, APE rotation, RTE, RRE with rmse, mean, median, std, min, max |
| `metrics_keyframes.csv` | the same for the keyframes (their poses are the ones the bundle adjustment refined) |
| `trajectory_plot.png` | estimate and ground truth: x-z, y-z, x-y and 3D |
| `estimate.txt`, `estimate_keyframes.txt` | `timestamp[ns] tx ty tz qx qy qz qw`, world from IMU |
| `trajectory_v0.txt`, `frame_trajectory.txt` | what AirSLAM wrote: cam0 in the world, TUM format, keyframes and all frames |
| `stage_times.txt` | AirSLAM's time per stage and its counters (frames tracked / lost, LightGlue matches, MAGSAC++ inliers, stereo points) |
| `camera.yaml`, `vo_config.yaml`, `run_config.json` | what the run used |
| `run.log` | everything AirSLAM printed |

`<output-root>/summary_<run-name>.csv` has one row per sequence.

The evaluation is the one of Basalt-VIO-Kosha (`lamaria/evaluation.py` is its `kosha_vio/evaluation.py`): the
estimate is interpolated at the ground-truth time stamps, aligned with a rigid transformation (`--align sim3` adds a
scale), and the sensor the ground truth refers to (IMU or cam0) is detected as there. The numbers of the two systems
can be compared directly; for `--frontend disk` of Basalt-VIO-Kosha they are in its output folders.

Options of the odometry config can be changed per run:

```bash
python lamaria/run_airslam.py R_01_easy --max-frames 1000 \
    --set frontend.max_keypoints=2048 --set keyframe.min_init_stereo_feature=15
```

## What was changed in AirSLAM

**Front end.** `core/src/kornia_frontend.cc` starts a Python interpreter inside the AirSLAM process (pybind11) and
calls `python/airslam_kornia/disk_lightglue.py`, which holds DISK and LightGlue from kornia with the settings of
`kosha_vio/frontend.py`. `FeatureDetector` uses it for the keypoints of every frame and `PointMatcher` (matcher 2)
for the matches. DISK descriptors have 128 values; they fill the first half of AirSLAM's 256-value descriptor
columns. There are no lines and no junctions with this front end.

**MAGSAC++.** The matches of a frame to its keyframe go through `cv::findEssentialMat(..., cv::USAC_MAGSAC)` with
the intrinsics of the images (`core/src/point_matcher.cc`), 1.5 px and confidence 0.999 as in Basalt-VIO-Kosha.
With fewer than 12 matches no model is estimated and all are kept. AirSLAM's own matchers keep their RANSAC.

**The camera pair of the glasses.** AirSLAM expects a rectified stereo pair. The two cameras of Aria point 75
degrees apart, and rectifying them would leave the shared strip only. With `stereo_model: 1` in the camera file
(`core/src/camera.cc`) cam0 is used as it is, a cam0-cam1 match is checked against the epipolar geometry of the
calibration (`|b0' E b1| < 0.005` on unit bearings, as in Basalt) and triangulated, and the depth is stored as the
position the point would have in a rectified right image. Map and optimization work on that as before.
`lamaria/calibration.py` writes this camera file from `calibration.json`.

**Fewer stereo points.** The pair shares a narrow strip, so a frame has a few dozen stereo points where EuRoC has
hundreds. `keyframe.min_stereo_feature` (new, upstream fixed it at 10) is 0 and `min_init_stereo_feature` is 20 in
`configs/visual_odometry/vo_lamaria_disk.yaml`; most map points are triangulated from the motion.

**Dataset reader.** `core/src/dataset.cc` reads `cam0/data.csv`, `cam1/data.csv` and `imu0/data.csv` when they
exist and pairs the images by time stamp. The time stamps of LaMAria are nanoseconds of the device clock (13
digits); the upstream reader takes the first 10 digits as seconds, which is right for EuRoC only.

**Without ROS.** `standalone/` builds `airslam_vo`, which runs the mapping on a dataset folder
(`--max_frames` limits it). `-DAIRSLAM_WITH_TENSORRT=OFF` (the default there) leaves the TensorRT networks out, so
the pod needs neither TensorRT nor ROS. The ROS packages build as before, with TensorRT; add
`-DAIRSLAM_WITH_KORNIA=ON` to have both front ends.

**All frames in the output.** AirSLAM saves the keyframe poses. `frame_trajectory.txt` (new) has every frame, each
stored relative to its reference keyframe, so that it follows the keyframes after the optimization.

## Not tuned, not covered

- The thresholds in `vo_lamaria_disk.yaml` are first values: the EuRoC ones with the match counts scaled to 1024
  keypoints. Whether 20 stereo points are reached at the start of each sequence is the first thing the simple test
  shows (`Not enough stereo points to initialize!` in `run.log` otherwise).
- Stereo points come from LightGlue matches only. Basalt-VIO-Kosha later added dense stereo (SGBM) for more of them;
  that is not here.
- The IMU samples are used raw, with the noise model Basalt-VIO-Kosha calls `tuned` (`--imu-noise datasheet` for
  the values of the calibration file). Its `--imu-intrinsics` correction is not applied.
- Map refinement (loop closing) and relocalization use a vocabulary trained on SuperPoint descriptors; they are not
  meant to be used with DISK features.
