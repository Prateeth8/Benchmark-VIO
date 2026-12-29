# MSCKF-VIO with a DISK + LightGlue + MAGSAC++ front end

The stereo MSCKF of this package, run without ROS on the LaMAria training
sequences (`R_01_easy`, `R_02_easy`, `R_03_easy`), with its front end replaced
by the first front end of
[Basalt-VIO-Kosha](https://github.com/Prateeth8/Basalt-VIO-Kosha):

```
cam0, cam1 ─> DISK keypoints ─> LightGlue ─> MAGSAC++ ─────────┐ features
              (kornia)          cam0(t-1) -> cam0(t)  essential │ id, (u0, v0), (u1, v1)
                                cam0(t)   -> cam1(t)  matrix,   │ normalized coordinates
                                                      stereo    ▼
IMU ──────────────────────────────────────────────> MSCKF (C++, src/msckf_core.cpp)
                                                      │
                                                      ▼
                                           pose of the IMU per stereo pair
```

`src/image_processor.cpp` (FAST, KLT, 2-point RANSAC) is not used. The filter
receives what that node publishes: per stereo pair the features with an id
that is stable over time and their normalized coordinates in both cameras.

## What was added to the package

| File | Purpose |
|---|---|
| `include/msckf_vio/msckf_core.h`, `src/msckf_core.cpp` | The filter of `src/msckf_vio.cpp` without ROS |
| `python/pymsckf.cpp`, `standalone/CMakeLists.txt` | Python module `pymsckf` of that filter (pybind11); needs Eigen, SuiteSparse and the Boost headers only |
| `include/msckf_vio/feature.hpp` | Changed: the cam1 measurement of an observation is optional |
| `benchmark/learned_frontend/` | DISK + LightGlue + MAGSAC++ for a stereo pair |
| `benchmark/lamaria.py`, `benchmark/dataset.py` | Calibration conversion and ASL reader, copied from Basalt-VIO-Kosha |
| `benchmark/run_msckf.py` | Front end and filter over one sequence |
| `benchmark/evaluate_gt.py` | Comparison with the ground truth, as in Basalt-VIO-Kosha |
| `benchmark/scripts/` | Pod setup and the staged benchmark |

The catkin build (`CMakeLists.txt`, the nodelets, the launch files) is as
upstream.

## The filter and how it differs from `msckf_vio.cpp`

The process model, state augmentation, measurement update, gating test and the
choice of camera states to prune are copied unchanged. The differences:

1. **No ROS.** Parameters come from a struct, data from function calls.
2. **Features seen by cam0 only.** The two SLAM cameras of the Aria glasses
   point 75 degrees apart and share only a strip of the image, so most cam0
   tracks have no cam1 match. `msckf_vio.cpp` requires both. Here such an
   observation carries `NaN` for cam1 and contributes the two cam0 rows of the
   measurement model instead of four. A track without any cam1 measurement
   gets its depth from motion and must pass the motion check
   (`mono_feature_translation_threshold`, 0.2 m) before it is triangulated.
   `--features stereo` gives the filter only tracks with a cam1 match, which
   is the upstream behaviour.
3. **Initialization.** `msckf_vio.cpp` averages the first 200 IMU messages.
   Here the IMU samples of the last second before a stereo pair are averaged
   (`init_window`); the first pair with a full window starts the filter. If
   the mean angular rate of that window exceeds 0.03 rad/s the device was
   turning and the gyro bias starts at zero. The initial orientation gets a
   variance of 1e-3 rad^2 (upstream: 0) because a head-worn device is not
   guaranteed to be at rest.

Settings are in `configs/lamaria.json`. The noise values are those of
`launch/msckf_vio_euroc.launch`: IMU noise 0.005 / 0.05 / 0.001 / 0.01 and a
feature noise of 0.035 in normalized coordinates (8.5 px at the focal length
of 241.6 px). `--imu-noise calibration` takes the IMU noise of the calibration
file instead; `--set KEY=VALUE` overrides one value.

## Calibration

`lamaria.py` is the conversion Basalt-VIO-Kosha uses: the pinhole calibration
of the sequence (`calibration.json`; `T_b_s` of a camera is `T_imu_cam`, the
body frame is the right IMU) becomes a Basalt calibration file, written to the
run folder as `calib.json`. The filter takes `T_cam_imu` of cam0 and the
cam0-to-cam1 transform from it, the front end the pinhole intrinsics.

## On the pod

```bash
cd /root
git clone -b msckf-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git
cd Benchmark-VIO/msckf_vio/benchmark
bash scripts/setup_runpod.sh             # venv, pip upgrade, requirements, C++ module

bash scripts/run_benchmark.sh smoke      # simple test: unit tests + 200 stereo pairs
bash scripts/run_benchmark.sh small      # first 1000 stereo pairs of R_01_easy vs ground truth
bash scripts/run_benchmark.sh full       # R_01_easy, R_02_easy, R_03_easy complete vs ground truth
```

Paths are set in `scripts/pod_env.sh`:

| Variable | Default |
|---|---|
| `DATA_ROOT` | `/workspace/prateeth/lamaria/data/training` with `<tag>/{cam0,cam1,imu0,calibration.json,gt/pose_gt.txt}` |
| `OUTPUT_ROOT` | `/workspace/prateeth/lamaria/benchmark-vio-out/msckf_vio` |
| `VENV` | `benchmark/.venv` |

`/root` is emptied when a pod restarts; setup takes a few minutes, most of it
the download of torch. Results are written to the volume.

The smoke stage first runs the unit tests. They include the filter on a
simulated sequence with a known trajectory (rig geometry of `R_01_easy`), with
cam1 measurements where both cameras see a point, with those points only, and
with no cam1 measurement at all.

## Output of a run

`$OUTPUT_ROOT/disk_lightglue/<tag>/<stage>_<date_time>/`

| File | Content |
|---|---|
| `run/trajectory.txt` | `timestamp[ns] tx ty tz qx qy qz qw`, pose of the IMU in the filter's world (z up) |
| `run/states.csv` | velocity, biases, standard deviations |
| `run/frame_stats.csv` | detections, matches, tracks, cam1 matches, stage times per pair |
| `run/run_info.json` | settings, versions, totals of the front end and the filter |
| `run/calib.json` | calibration used |
| `eval/metrics.csv`, `eval/eval.json` | ATE, APE rotation, RTE, RRE |
| `eval/trajectory_plot.png` | aligned estimate and ground truth |
| `run.log` | console output |

`$OUTPUT_ROOT/summary_<stage>_<date_time>.csv` has one row per sequence.

## Comparison with the ground truth

`evaluate_gt.py` follows `kosha_vio/evaluation.py`: the estimate is
interpolated at the ground-truth timestamps, aligned rigidly (SE3, no scale:
a visual-inertial estimate is metric) and scored with

- ATE: position error [m] after alignment,
- APE rotation: orientation error [deg] of the aligned poses,
- RTE / RRE: relative translation [m] / rotation [deg] error over 1 s.

The scale a similarity alignment would choose is reported next to it (1.0 =
correct). Whether the ground-truth poses refer to the IMU or to cam0 is
detected from the orientation error, as in `run_vio.py`.

## One sequence by hand

```bash
source .venv/bin/activate
python run_msckf.py /workspace/prateeth/lamaria/data/training/R_01_easy /tmp/r01 --max-frames 1000
python evaluate_gt.py /tmp/r01 --sequence /workspace/prateeth/lamaria/data/training/R_01_easy
```

Options of `run_msckf.py`: `--features all|stereo`, `--klt` (follow tracks
LightGlue loses with optical flow, version 3 of the Kosha front end),
`--set KEY=VALUE` (filter), `--frontend-set KEY=VALUE` (front end),
`--imu-noise msckf|calibration`, `--imu-intrinsics FILE`.
