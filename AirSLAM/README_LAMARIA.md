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

The code is written on a machine without a compiler and without a GPU; it is built and run on the pod only.
`scripts/setup_pod.sh` stops at the first error and keeps the log in `setup.log`.

## Versions

| Version | Front end | Results (default output root) |
|---|---|---|
| 1 | DISK + LightGlue + MAGSAC++, stereo depth from LightGlue matches | `airslam-out/disk_lightglue` |
| 2 | version 1 + CLAHE, bilateral filter and unsharp mask before DISK + dense stereo (SGBM) for keypoints without a stereo match; local map optimization with a bounded number of fixed keyframes; speed limit on frame poses | `airslam-out/version2` |
| 3 (default) | version 2 + line segments on the keyframes (points and lines, as in AirSLAM) + MixVPR place recognition with verified loop closures, applied to the trajectory by a pose graph + gyroscope rotation for frames held at the previous position | `airslam-out/version3` |

`VERSION=2 bash scripts/run_lamaria_tests.sh ...` or `--pipeline-version 2` runs an earlier version with the same
binary (`configs/visual_odometry/vo_lamaria_disk.yaml`, `vo_lamaria_disk_v2.yaml`, `vo_lamaria_disk_v3.yaml`).

Results on the complete sequences (all frames, SE(3) alignment):

| | R_01_easy ATE rmse | R_02_easy ATE rmse |
|---|---|---|
| version 1 | 0.63 m | diverged (26 km) |
| version 2 | 0.44 m | 26.4 m (rotation error up to 179 deg: tracking is lost in places) |

### What version 3 changes

- **Points and lines.** AirSLAM's map and optimization use points and lines; with DISK there were points only.
  Keyframes now get line segments from OpenCV's FastLineDetector (on the preprocessed image, the 80 longest of at
  least `plnet.line_length_threshold` pixels). The rest is AirSLAM's own line handling: a line is tied to the DISK
  keypoints that lie on it, matched between keyframes through their LightGlue matches, triangulated from the map
  points on it and optimized together with the points. The two cameras are not rectified, so lines have no stereo
  observation; they are triangulated from the motion.
- **MixVPR place recognition and loop closures** (`core/src/loop_detector.cc`,
  `python/airslam_kornia/place_recognition.py`). Every keyframe gets a MixVPR descriptor. The most similar
  keyframes that are at least 15 s older are checked with LightGlue + MAGSAC++ on the stored DISK features, and
  the pose of the new keyframe is computed from the map points of the old one (PnP). What passes is a loop closure,
  written to `loop_closures.csv` with the drift it exposes.
  The map is not changed while it is built: AirSLAM itself closes loops after the run, in its map refinement, which
  needs a vocabulary of SuperPoint descriptors and cannot be used with DISK. Here `lamaria/pose_graph.py` does
  that step: a pose graph over the keyframes with the loop closures (Huber loss), and every frame moves with its
  keyframe. Both results are evaluated: `metrics.csv` (odometry) and `metrics_loop_closed.csv`.
- **Gyroscope rotation** (`keyframe.gyro_rotation`). A frame that lost tracking without a motion model, or that
  the speed limit stopped, kept the whole previous pose, rotation included, so a turn during a tracking gap was
  lost. It now keeps the previous position and takes its rotation from the gyroscope.
- Stereo depth (LightGlue matches and dense stereo) and the image preprocessing are those of version 2.

The MixVPR weights (44 MB) are downloaded from the authors' Google Drive link by `scripts/setup_pod.sh` or at the
first run, into `python/weights/`. Without access to it: download
[the file](https://drive.google.com/file/d/1vuz3PvnR7vxnDDLQrdHJaOA04SQrtk5L/view) by hand to
`python/weights/mixvpr_resnet50_4096.ckpt`, or run with `--set frontend.vpr=0`.

### What version 2 changes

- **Image preprocessing** (`core/src/image_preprocess.cc`), as in Basalt-VIO-Kosha version 2: CLAHE (clip limit 2,
  8 x 8 tiles), a bilateral filter whose strength follows the noise estimated after CLAHE (skipped on clean images),
  an unsharp mask (amount 0.5, sigma 1). DISK sees the result; the back end is unaffected.
- **Dense stereo** (`core/src/dense_stereo.cc`, a port of `kosha_vio/stereo.py`): the strip both cameras see is
  rectified and matched with OpenCV's semi-global block matching on every keyframe candidate. Keypoints that have
  no LightGlue stereo match take their depth from the disparity map. Version 1 had a few dozen stereo points per
  keyframe at best.
- **Local map optimization.** Upstream adds every keyframe that sees a point of the 10-keyframe window to the
  optimization with a fixed pose, without a limit, so the problem grows with the length of the tracks.
  `optimization.backend.max_fixed_frames: 20` keeps the 20 that share most points. Two more costs that grew with the
  number of keyframes are removed: the map messages for a publisher nobody listens to (they list every keyframe),
  and the IMU initialization, which went over all keyframes since the start for as long as it did not succeed (now
  at most 150).
- **Speed limit.** `keyframe.max_speed: 10` [m/s]: a frame pose that is farther from the previous frame than that
  is not used; the frame counts as lost and keeps the previous pose. This stops a wrong IMU prediction from carrying
  the estimate away, as in R_02_easy. It does not repair the cause; `speed_limit_frames` in `stage_times.txt` and
  the summary say how often it acted.
- **Fix:** the keyframes from before the IMU initialization are erased from the map in a loop that ran over the
  same container (undefined behaviour upstream); and they are now moved into the gravity-aligned world frame like
  the others, so the first seconds of `frame_trajectory.txt` are in the same frame as the rest.

The MixVPR part of Basalt-VIO-Kosha version 2 came with version 3 here (see above).

### Cost over a run

Every run writes `keyframe_times.csv` (one row per keyframe: duration of the keyframe insertion, of the local map
optimization and of its solver, and the number of window keyframes, fixed keyframes, map points and observations),
`timing_report.txt` (the mean of each quarter of the run, and the ratio of the last to the first quarter) and
`timing_plot.png`. A ratio near 1 means the cost does not grow with the number of frames.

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
`/workspace/prateeth/lamaria/airslam-out/version3`; the run name is the date and time unless `--run-name`
is given, so nothing is overwritten.

| File | Content |
|---|---|
| `metrics.csv` | all frames against the ground truth: ATE, APE rotation, RTE, RRE with rmse, mean, median, std, min, max |
| `metrics_keyframes.csv` | the same for the keyframes (their poses are the ones the bundle adjustment refined) |
| `trajectory_plot.png` | estimate and ground truth: x-z, y-z, x-y and 3D |
| `estimate.txt`, `estimate_keyframes.txt` | `timestamp[ns] tx ty tz qx qy qz qw`, world from IMU |
| `trajectory_v0.txt`, `frame_trajectory.txt` | what AirSLAM wrote: cam0 in the world, TUM format, keyframes and all frames |
| `stage_times.txt` | AirSLAM's time per stage and its counters (frames tracked / lost, LightGlue matches, MAGSAC++ inliers, stereo points) |
| `keyframe_times.csv`, `timing_report.txt`, `timing_plot.png` | cost of the local map optimization over the run |
| `loop_closures.csv` | verified loop closures: the two keyframes, MixVPR similarity, matches, PnP inliers, relative pose, drift |
| `estimate_loop_closed.txt`, `metrics_loop_closed.csv`, `trajectory_plot_loop_closed.png` | the trajectory after the pose graph with the loop closures |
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
- The IMU samples are used raw, with the noise model Basalt-VIO-Kosha calls `tuned` (`--imu-noise datasheet` for
  the values of the calibration file). Its `--imu-intrinsics` correction is not applied.
- Map refinement (loop closing) and relocalization use a vocabulary trained on SuperPoint descriptors; they are not
  meant to be used with DISK features.
- MixVPR is by Ali-bey, Chaib-draa and Giguère (WACV 2023, <https://github.com/amaralibey/MixVPR>); the network is
  re-implemented in `python/airslam_kornia/place_recognition.py` so that the published checkpoint loads. Their
  repository states no license: check with the authors before any use beyond research.
- The loop thresholds are those of Basalt-VIO-Kosha and are first values; MixVPR was trained on outdoor street
  images. The Aria images are not upright; `frontend.vpr_rotate_deg` turns them before MixVPR.
