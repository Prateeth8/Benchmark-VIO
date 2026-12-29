# ov_maplab with the Kosha front end (DISK + LightGlue + MAGSAC++)

[ov_maplab](https://github.com/rpng/ov_maplab) runs the OpenVINS MSCKF over a
dataset and exports the result as a maplab map. The trajectory comes from
OpenVINS; its feature tracks come from the KLT tracker of `ov_core`.

Here that tracker is replaced by the first front end of
[Basalt-VIO-Kosha](https://github.com/Prateeth8/Basalt-VIO-Kosha): DISK
keypoints and LightGlue matching (both from kornia) with MAGSAC++ outlier
rejection. Calibration handling and the comparison with ground truth are the
ones of Basalt-VIO-Kosha. The benchmark sequences are LaMAria `R_01_easy`,
`R_02_easy` and `R_03_easy`.

**Status: the code is written; it has not been built or run yet.** Nothing in
this folder was compiled or executed on the machine it was written on (no
compiler, no GPU). Expect the first `setup_pod.sh` and smoke test to need
fixes; the estimator settings are first guesses, not tuned values.

```
cam0, cam1 ──> DISK ──> LightGlue ──> MAGSAC++ ──> tracks.bin      (Python, GPU)
               keypoints  previous frame   essential     track id -> pixel,
                          cam0 <-> cam1    matrix        per camera and frame
                                                              │
IMU ──────────────────────────────────────────────────────────┤
                                                              ▼
                                OpenVINS MSCKF (C++, unchanged estimator)
                                TrackExternal in place of TrackKLT
                                                              │
                                                              ▼
                         estimate.txt ──> ATE, APE rotation, RTE, RRE vs ground truth
```

## Quick start (RunPod GPU pod)

```bash
git clone -b ovmaplab-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git /root/ov_maplab/Benchmark-VIO
bash /root/ov_maplab/Benchmark-VIO/ov_maplab/kosha/scripts/setup_pod.sh     # environment + build

source /root/ov_maplab/Benchmark-VIO/ov_maplab/.venv/bin/activate
cd /root/ov_maplab/Benchmark-VIO/ov_maplab/kosha
bash scripts/run_benchmark.sh smoke     # 300 frames, checks every stage
bash scripts/run_benchmark.sh small     # 1000 frames of R_01_easy vs ground truth
bash scripts/run_benchmark.sh full      # R_01_easy, R_02_easy, R_03_easy vs ground truth
```

The clone goes into `/root/ov_maplab/` because other modules of this repository
use their own clones on the same pod.

`setup_pod.sh` creates the Python environment `ov_maplab/.venv` (upgrades pip,
installs `requirements.txt`), installs the system packages, fetches OpenVINS at
the commit ov_maplab is tested with (`4534a2f`, v2.7) and builds the estimator.
Sources and build go to `/workspace/prateeth/benchmark-vio-build/ov_maplab`, so
they survive a pod restart; `/root` does not, so after a restart run the same
two commands again (the build is then reused). The log is `ov_maplab/setup.log`.
The DISK and LightGlue weights are downloaded by kornia on the first run.

Neither ROS nor maplab is installed on the pod. See
[The maplab part](#the-maplab-part) for what that leaves out.

## What was changed in ov_maplab

| File | Change |
|---|---|
| `src/kosha/ExternalTracks.h` | new: reader of the track file; `TrackExternal`, a tracker (`ov_core::TrackBase`) that feeds those tracks into the feature database; `VioManagerExternal`, the OpenVINS `VioManager` with its tracker replaced by it |
| `src/kosha_serial_msckf.cpp` | new: the serial runner without ROS (ASL data in, `estimate.txt` out) |
| `kosha/cpp/CMakeLists.txt` | new: builds OpenVINS (`ov_core`, `ov_init`, `ov_msckf`) and the runner without ROS, catkin or maplab |
| `src/ros1_serial_msckf.cpp`, `launch/serial.launch` | the ROS node takes a `kosha_tracks` argument; with it the MSCKF uses the same tracks. Without it nothing changes |
| `kosha/` | Python front end, calibration converter, evaluation, scripts |

OpenVINS itself is not copied or patched. `VioManagerExternal` derives from
`VioManager` and swaps the tracker in its constructor, the way OpenVINS does
for its simulation tracker; initialization, propagation, MSCKF and SLAM
updates, zero-velocity updates and online calibration are untouched.

## The front end

`kosha_ovmaplab/frontend.py`, per frame:

1. **DISK** detects up to 1024 keypoints with descriptors in cam0 and cam1.
2. **LightGlue** matches the tracks of the previous frame to the new
   detections, in each camera on its own.
3. **MAGSAC++** (`cv2.USAC_MAGSAC`) estimates an essential matrix on the
   calibrated coordinates of those matches; inliers (1.5 px) continue their
   track. With fewer than 12 matches all are kept and the filter's chi-square
   test decides.
4. **Stereo.** LightGlue matches the cam0 detections to the cam1 detections;
   a match is kept if it agrees with the known geometry of the rig
   (`|b0ᵀ E b1| < 0.005` on unit bearings, as in Basalt). The two detections
   then share one track id, so the filter triangulates the point across the
   baseline, which fixes the metric scale.
5. New tracks start on the best-scoring detection of every 40 px grid cell
   that holds no tracked point; verified stereo pairs win their cell.

Differences to the Basalt-VIO-Kosha version, and why:

- Both cameras are tracked over time. In Basalt-VIO-Kosha only cam0 is, and
  cam1 contributes stereo observations of cam0 tracks. The Aria cameras share
  only a strip of their fields of view, and OpenVINS uses the observations of
  all cameras in one update, so tracking cam1 as well roughly doubles the
  measurements.
- No image preprocessing, no optical-flow continuation, no dense stereo, no
  keyframe initializer: those came in later versions of Basalt-VIO-Kosha. This
  is its first front end.

The tracks are written to `tracks.bin` (format: `kosha_ovmaplab/tracks_io.py`)
and read by the C++ estimator. Running the two as separate stages keeps ROS,
OpenVINS and PyTorch out of each other's processes, and a track file can be
reused (`--reuse-tracks`) to try estimator settings without the GPU.

## Calibration

`kosha_ovmaplab/calibration.py` reads the LaMAria pinhole calibration
(`calibration.json` of the ASL folder; a Basalt calibration JSON works too)
and writes the three files OpenVINS loads into `<run>/openvins_config/`:

- `kalibr_imucam_chain.yaml`: per camera `T_imu_cam` (the file's `T_b_s`; the
  body frame is the right IMU), pinhole intrinsics, zero distortion (the ASL
  images are undistorted), resolution;
- `kalibr_imu_chain.yaml`: IMU noise. `--imu-noise tuned` (default) uses the
  noise model of Basalt-VIO-Kosha from its version 3 on; `--imu-noise
  datasheet` uses the densities of the calibration file, which that project
  found to overweight the IMU;
- `estimator_config.yaml`: the settings in `ESTIMATOR_DEFAULTS`. They start
  from OpenVINS' EuRoC file; the entries that differ carry a comment with the
  reason. Camera intrinsics and extrinsics are kept fixed, the camera-IMU time
  offset is estimated. Any entry can be changed with `--ov-set KEY=VALUE`.

The IMU samples of the LaMAria ASL folders are raw. `--imu-intrinsics FILE`
applies the `imu_intrinsics.json` written by `check_calibration.py` of
Basalt-VIO-Kosha (gyroscope matrix and both biases) before the samples reach
the filter.

## Run

```bash
python run_ovmaplab.py R_01_easy --max-frames 1000      # one sequence, first 1000 frames
python run_ovmaplab.py R_01_easy R_02_easy R_03_easy    # several
python run_ovmaplab.py --dataset-path <dir> --calib <json> --gt <poses> --output <dir>
```

Defaults: `--data-root /workspace/prateeth/lamaria/data/training`,
`--output-root /workspace/prateeth/lamaria/benchmark-vio-out/ov_maplab`; both
can also be set with `DATA_ROOT` / `OUTPUT_ROOT`. Data layout per sequence, as
in Basalt-VIO-Kosha:

```
<data-root>/<tag>/
  cam0/data.csv  cam0/data/*.png      timestamp [ns], filename
  cam1/data.csv  cam1/data/*.png
  imu0/data.csv                       timestamp [ns], gyro xyz [rad/s], accel xyz [m/s^2]
  calibration.json                    LaMAria pinhole calibration
  gt/pose_gt.txt                      timestamp [ns] tx ty tz qx qy qz qw   (optional)
```

| Option | Meaning |
|---|---|
| `--max-frames N` | process only the first N frames |
| `--run-name NAME` | output folder name (default: date and time) |
| `--device cuda:0` | device for the networks (default: auto) |
| `--max-detections`, `--grid-size`, `--magsac-px` | DISK keypoint budget, cell size for new tracks, MAGSAC++ threshold |
| `--no-stereo` | do not link cam0 and cam1 tracks |
| `--mono` | cam0 only |
| `--reuse-tracks FILE` | skip the front end, use the `tracks.bin` of an earlier run |
| `--skip-backend` | front end only |
| `--imu-noise tuned\|datasheet`, `--imu-noise-scale` | IMU noise model |
| `--imu-intrinsics FILE` | correct the raw IMU samples |
| `--ov-set KEY=VALUE` | override an `estimator_config.yaml` entry, e.g. `--ov-set try_zupt=false` |
| `--align se3\|sim3` | alignment used for the metrics |
| `--gt-sensor auto\|cam0\|imu` | sensor the ground-truth poses refer to |
| `--gt-max-gap-ms`, `--relative-interval-s` | evaluation settings |

The three stages of `scripts/run_benchmark.sh`:

| Stage | What it runs | What it checks or prints |
|---|---|---|
| `smoke` | 300 frames of `R_01_easy` | the environment, every output file, that tracks are continued in both cameras, track length, that the filter initialized and returned poses for at least half of the frames |
| `small` | 1000 frames of `R_01_easy` | metrics against ground truth |
| `full` | `R_01_easy`, `R_02_easy`, `R_03_easy`, complete | metrics table of the three sequences |

`all` runs the three in order and stops at the first failure. Other sequences:
`bash scripts/run_benchmark.sh full R_04_medium`. Options for
`run_ovmaplab.py` go after `--`.

## Outputs (`<output-root>/<tag>/<run-name>/`)

| File | Content |
|---|---|
| `metrics.csv` | ATE, APE rotation, RTE, RRE with rmse, mean, median, std, min, max |
| `trajectory_plot.png` | estimate vs ground truth: x-z, y-z, x-y and 3D |
| `estimate.txt` | `timestamp[ns] tx ty tz qx qy qz qw`, world from IMU |
| `trajectory_tum.txt` | same poses, timestamps in seconds |
| `states.csv` | pose, velocity, gyroscope and accelerometer bias, camera-IMU time offset, zero-velocity flag per frame |
| `tracks.bin` | the feature tracks of the front end |
| `frames.csv` | per frame and camera: keypoints, LightGlue matches, MAGSAC++ inliers, new tracks, track count, median track age; stereo matches; milliseconds |
| `frontend_summary.json` | medians of the above, track-length statistics, the estimator's summary |
| `openvins_config/` | the three YAML files OpenVINS was run with |
| `backend.log`, `backend_summary.txt` | output of the estimator; frames, poses, initialization frame, final calibration |
| `imu.csv` | the IMU samples given to the estimator |
| `run_config.json`, `run.log` | command and options; console output |

The evaluation is `kosha_ovmaplab/evaluation.py`, the same file as
`kosha_vio/evaluation.py` of Basalt-VIO-Kosha: the estimate is interpolated at
the ground-truth timestamps, aligned rigidly (`se3`) or with scale (`sim3`),
then compared. With `se3` the run also prints `scale check (sim3)`, the scale
a similarity alignment would choose (1 for a metric estimate). The sensor the
ground truth refers to (cam0 or IMU) is detected from the rotation error.

## Things to watch on the first runs

- **Initialization.** OpenVINS initializes either standing still or from
  motion (`init_dyn_use`). `backend.log` shows its `[init]` messages. If the
  smoke test reports that the estimator did not initialize, the entries to try
  are `init_max_disparity`, `init_imu_thresh`, `init_window_time` and
  `try_zupt` (see `ESTIMATOR_DEFAULTS`).
- **Track length.** A track ends when DISK does not detect its keypoint again
  or LightGlue does not match it. Basalt-VIO-Kosha measured about six frames
  per track with this front end and added optical-flow continuation in its
  version 3. An MSCKF triangulates each point from its own track, so short
  tracks cost accuracy. `frontend_summary.json` reports the lengths.
- **Stereo.** On Aria the cameras overlap in a strip of about 27 degrees. The
  number of stereo tracks per frame is in `frames.csv`; with very few, the
  metric scale rests on the IMU.
- **Measurement noise.** `up_msckf_sigma_px` and `up_slam_sigma_px` are 1 px
  as in OpenVINS. DISK keypoints sit on integer pixels, so this may be
  optimistic.

## The maplab part

ov_maplab does two things: it runs the OpenVINS filter, and it stores the
filter's poses with the images in a maplab map, on which maplab then does loop
closure and bundle adjustment. The benchmark above covers the first: the
trajectory compared with ground truth is the OpenVINS trajectory.

The second needs ROS 1 (Noetic, Ubuntu 20.04) and a maplab build, which
upstream provides as a Docker image. Docker is not available inside a RunPod
pod, so the pod setup leaves it out. The ROS node is prepared for it and **untested**:

```bash
# in the ov_maplab Docker container, workspace built as in ../ReadMe.md
python3 src/ov_maplab/kosha/scripts/asl_to_rosbag.py /datasets/lamaria/R_01_easy /datasets/lamaria/R_01_easy.bag
roslaunch ov_maplab serial.launch dataset:=R_01_easy \
    bag:=/datasets/lamaria/R_01_easy.bag mapfolder:=/datasets/lamaria/maplab/R_01_easy/ \
    config_path:=<run folder>/openvins_config/estimator_config.yaml \
    kosha_tracks:=<run folder>/tracks.bin dolivetraj:=false
```

`<run folder>` is the output of a `run_ovmaplab.py` run of the same sequence
(copied from the pod). The MSCKF then uses the DISK + LightGlue + MAGSAC++
tracks. The landmarks of the maplab map itself still come from maplab's own
BRISK tracker, as upstream: maplab's loop closure works on binary descriptors.

## License

ov_maplab and OpenVINS are GPL-3.0; the files added here are distributed under
the same license (`../LICENSE`). DISK and LightGlue are used through
[kornia](https://github.com/kornia/kornia); their pretrained weights are
downloaded at first use and carry their own licenses.
