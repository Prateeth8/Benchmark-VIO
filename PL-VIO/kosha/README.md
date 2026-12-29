# PL-VIO with the Kosha learned front end

[PL-VIO](https://github.com/HeYijia/PL-VIO) (He, Zhao, Guo, He, Yuan; Sensors
2018; upstream commit `ddec7f3`) is a monocular visual-inertial odometry that
optimizes point and line features together with IMU preintegration in a
sliding window. This folder replaces its point front end with the first front
end of [Basalt-VIO-Kosha](https://github.com/Prateeth8/Basalt-VIO-Kosha):
**DISK** keypoints and **LightGlue** matching (both through kornia) and
**MAGSAC++** outlier rejection (OpenCV). It runs on the LaMAria sequences
`R_01_easy`, `R_02_easy`, `R_03_easy` and compares the result with the ground
truth the way Basalt-VIO-Kosha does.

> **Status: not yet built or run on a pod.** It was written on a machine
> without a GPU or a C++ toolchain. What was checked there is listed under
> [What has been checked](#what-has-been-checked). The first `setup_pod.sh`
> and smoke test on the pod are the real test.

```
cam0 ──> DISK ──> LightGlue ──> MAGSAC++ essential matrix ──> point tracks ─┐
         (keypoints) (matches to     (outlier rejection)      (id, x, y)     │
                      previous image)                                        │ feature file
cam0 ──> LSD ──> LBD ──> matching to the previous image ────> line tracks ───┤
         (PL-VIO's own line features, same OpenCV classes)   (id, 2 points)  │
                                                                             ▼
imu0 ─────────────────────────────────────────────────────> plvio_offline (C++)
                                                             PL-VIO's estimator: IMU
                                                             preintegration, point and
                                                             line reprojection factors,
                                                             marginalization
                                                                             │
                                                                             ▼
                                                    poses ──> ATE, APE, RTE, RRE vs GT
```

## What was changed, and why it has this shape

PL-VIO is three ROS nodes: `feature_tracker` (points: Shi-Tomasi corners, KLT
optical flow, RANSAC fundamental matrix), `LineFeature_tracker` (lines: LSD +
LBD) and `plvio_estimator`. The two trackers publish feature messages; the
estimator never sees an image.

1. **The point tracker is replaced; the estimator is not touched.** The new
   front end (`kosha_plvio/frontend.py`) produces what `feature_tracker`
   publishes: per image a set of `track id -> point` in normalized image
   coordinates.
2. **Lines stay PL-VIO's own.** The front end of Basalt-VIO-Kosha has no line
   part. `kosha_plvio/lines.py` is a port of `linefeature_tracker.cpp` that
   calls the same OpenCV classes with the same thresholds. `--lines none` runs
   points only.
3. **No ROS.** PL-VIO targets ROS Kinetic; ROS 1 has no packages for Ubuntu
   22.04 or later, which the pod images use. `offline/plvio_offline.cpp` replaces
   `estimator_node.cpp`: it reads the feature file and the IMU samples and
   calls `Estimator::processIMU` / `Estimator::processImage` as the node does.
   The estimator sources compile unchanged against a few stand-in headers
   (`offline/ros_shim/`: logging macros, `ros::Time`, `std_msgs::Header`).
   Loop closure is not built (it is off in PL-VIO's configurations).
4. **One upstream constant is changed**: `NUM_OF_F` in
   `vins_estimator/src/parameters.h`, 1000 -> 4000. It is the size of the
   estimator's fixed feature arrays, which are filled without a bounds check.
   `plvio_offline` also stops passing new features before the arrays are full
   and reports it.

PL-VIO is **monocular**: only cam0 and the IMU are used. Its scale comes from
the IMU alone, and it needs enough motion to initialize (see
[Reading the results](#reading-the-results)).

### The point front end

Per cam0 image:

1. DISK (weights `depth`, up to 1024 keypoints).
2. LightGlue matches the active tracks of the previous image to the new
   detections.
3. MAGSAC++ essential matrix (1.5 px) keeps the inliers; they continue their
   tracks.
4. New tracks start in the 40 px grid cells that hold no tracked point (best
   DISK score per cell), up to 300 points per image.

It is `kosha_vio/frontend.py` of the commit "Add Kosha VIO" without the stereo
matching, with two differences:

- **MAGSAC++ gets pixel positions and the camera matrix**, not normalized
  coordinates with an identity camera matrix. In a synthetic test (200
  matches, 40 of them wrong) OpenCV's MAGSAC++ with normalized input kept 77 %
  of the correct matches and 17 % of the wrong ones; with pixel input 100 %
  and 0 % (OpenCV 5.1; `tests/test_kosha.py`). The images are pinhole, so both
  describe the same geometry.
- The bilateral prefilter and the sudden-motion rule of Basalt-VIO-Kosha's
  preprocessing are not included.

`--frontend klt` runs PL-VIO's own point tracker instead (a port of
`feature_tracker.cpp` with the same OpenCV calls and settings) for a baseline.

### Calibration

The calibration is the one Basalt-VIO-Kosha uses: `calibration.json` in the
sequence folder (the LaMAria pinhole calibration of the undistorted ASL
images), read with the same conventions (`T_b_s` = `T_imu_cam`, quaternion
order xyzw). `kosha_plvio/calibration.py` writes PL-VIO's YAML from it for
every run (`plvio_config.yaml` in the result folder): pinhole intrinsics
without distortion, `extrinsicRotation` / `extrinsicTranslation` =
`T_imu_cam0`, extrinsics fixed.

**IMU noise.** The calibration files hold continuous-time densities. PL-VIO
(like VINS-Mono) adds its noise parameters once per IMU sample, so they are
converted with the square root of the measured IMU rate. `--imu-noise`:

| Value | Meaning | At 1000 Hz: `acc_n`, `gyr_n`, `acc_w`, `gyr_w` |
|---|---|---|
| `kosha` (default) | the model Basalt-VIO-Kosha uses (`--imu-noise tuned`), converted | 0.506, 0.00892, 0.0316, 0.00316 |
| `datasheet` | the densities of the calibration file, converted | from the file |
| `plvio` | the values PL-VIO ships for EuRoC, unconverted | 0.08, 0.004, 0.00004, 0.000002 |

The default keeps the calibration of Basalt-VIO-Kosha. It is much looser on
the biases than what PL-VIO was tuned with, and which of the two suits this
estimator better on LaMAria is not known yet: `--imu-noise plvio` is the first
alternative to try. Gravity is 9.81 m/s².

Two constants of the estimator are left as upstream and worth knowing: the
virtual focal length 460 px (`FOCAL_LENGTH`) sets the weight of a reprojection
error (1.5 px at 460 px) and the keyframe parallax threshold (10 px at
460 px), whatever the real focal length is.

## Setup on the pod

```bash
mkdir -p /root/plvio
git clone -b plvio-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git /root/plvio/Benchmark-VIO
bash /root/plvio/Benchmark-VIO/PL-VIO/kosha/scripts/setup_pod.sh
```

The script installs the system packages (compiler, CMake, Eigen, OpenCV,
glog), creates the Python environment `/root/plvio/Benchmark-VIO/PL-VIO/.venv`
(upgrades pip, installs `requirements.txt`), provides Ceres Solver (the
system package if it is older than 2.2, otherwise Ceres 2.1.0 built from
source, because PL-VIO uses an interface that 2.2 removed) and builds
`plvio_offline` into `/workspace/prateeth/benchmark-vio-build/plvio/build`,
linked as `kosha/bin/plvio_offline`. Steps that are done are skipped on a
second call; the log is `PL-VIO/setup.log`.

The clone is in `/root/plvio/`, not `/root/Benchmark-VIO`: the other modules of
this repository are set up on the same pod from their own branches.

RunPod wipes `/root` when a pod restarts: clone and run the script again; the
builds in `/workspace` are reused.

## Running

```bash
source /root/plvio/Benchmark-VIO/PL-VIO/.venv/bin/activate
cd /root/plvio/Benchmark-VIO/PL-VIO/kosha

bash scripts/run_benchmark.sh smoke     # unit tests + 300 images of R_01_easy, checks every stage
bash scripts/run_benchmark.sh small     # 1000 images of R_01_easy, compared with GT
bash scripts/run_benchmark.sh full      # R_01_easy, R_02_easy, R_03_easy complete, compared with GT

BASELINE=1 bash scripts/run_benchmark.sh full           # also PL-VIO's own KLT tracker, same estimator
bash scripts/run_benchmark.sh small -- --lines none     # options for run_plvio.py after "--"
```

Input: `$DATA_ROOT/<tag>/{cam0,imu0,calibration.json,gt/pose_gt.txt}`, default
`/workspace/prateeth/lamaria/data/training`. Output:
`$OUTPUT_ROOT/<tag>/<run-name>/`, default
`/workspace/prateeth/lamaria/benchmark-vio-out/plvio`. `small` and `full` end
with a table (one row per sequence).

One sequence directly: `python run_plvio.py R_01_easy [options]`;
`python run_plvio.py --help` lists the options.

The feature file of a sequence is kept in
`$OUTPUT_ROOT/<tag>/_features_<front end>_<lines>_<settings hash>/` and reused
by later runs with the same front-end settings, so trying estimator settings
(`--imu-noise`, `--plvio-set max_num_iterations=15`) does not run the networks
again.

### Result folder

| File | Content |
|---|---|
| `estimate.txt` | `timestamp[ns] tx ty tz qx qy qz qw`, world from IMU: the evaluated trajectory |
| `estimate_all_segments.txt` | all poses with a segment number (see below) |
| `trajectory_tum.txt` | `estimate.txt` with timestamps in seconds |
| `metrics.csv` | ATE, APE rotation, RTE, RRE: rmse, mean, median, std, min, max |
| `trajectory_plot.png` | x-z, y-z, x-y and 3D: estimate vs ground truth |
| `run_summary.json` | counts, front-end statistics, metrics |
| `frontend_frames.csv` | per image: detections, matches, tracked, new, lines, times |
| `plvio_frames.csv` | per image: status, pose, velocity, biases, features, solve time |
| `plvio_config.yaml` | the configuration given to the estimator |
| `plvio.log`, `run.log` | estimator output; console output of the run |

## Reading the results

The evaluation is `kosha_vio/evaluation.py` of Basalt-VIO-Kosha, unchanged:
the estimate is interpolated at the ground-truth timestamps and aligned
rigidly (`--align se3`); ATE and APE rotation are absolute, RTE and RRE are
over 1 s. The sensor the ground truth refers to (cam0 or IMU) is detected as
in Basalt-VIO-Kosha. The run also prints the scale a similarity alignment
would choose (`scale check (sim3)`): 1 means the estimate is metric.

Three things are specific to PL-VIO:

- **Images without a pose.** PL-VIO gives no pose until it has initialized
  (ten images in the window, enough parallax and IMU excitation). The table
  column `cover` is the share of the images in the evaluated trajectory.
  The run prints how often each initialization check failed.
- **Restarts.** When PL-VIO's failure detection triggers (few tracked points,
  a jump in position, large biases) it clears its state and initializes
  again, in a new world frame. Segments with different world frames cannot be
  aligned to the ground truth together, so **only the longest segment is
  evaluated**; `restarts` and `cover` show how much that leaves out. A low
  ATE with a low `cover` is not a good result.
- **An assertion of the estimator ends the run** (as it would end the ROS
  node). The poses up to that image are evaluated and the run is reported as
  failed.

## Files

| File | Content |
|---|---|
| `run_plvio.py` | entry point: front end, `plvio_offline`, evaluation |
| `kosha_plvio/frontend.py` | DISK + LightGlue + MAGSAC++ point tracks |
| `kosha_plvio/tracks.py` | MAGSAC++ call and the rule that starts new tracks |
| `kosha_plvio/lines.py` | LSD + LBD line tracks (port of `linefeature_tracker.cpp`) |
| `kosha_plvio/klt.py` | KLT point tracks (port of `feature_tracker.cpp`), for the baseline |
| `kosha_plvio/extract.py` | runs the front end over a sequence, writes the feature file |
| `kosha_plvio/calibration.py` | LaMAria / Basalt calibration -> PL-VIO YAML, IMU noise |
| `kosha_plvio/dataset.py`, `evaluation.py`, `plotting.py` | from Basalt-VIO-Kosha (`kosha_vio/`), unchanged apart from the plot being cut out of `visualization.py` |
| `offline/plvio_offline.cpp`, `CMakeLists.txt` | the estimator as an offline program |
| `offline/ros_shim/` | stand-in headers for the ROS pieces the estimator sources use |
| `scripts/setup_pod.sh` | environment, dependencies, build |
| `scripts/run_benchmark.sh` | smoke test, 1000-image test, full run |
| `scripts/summarize.py` | results table of a run |
| `tests/test_kosha.py` | checks that need no GPU and no PL-VIO binary |

Feature file, one block per image (`#` starts a comment):

```
frame <index> <timestamp_ns> <num_points> <num_lines>
p <track_id> <x> <y>                 normalized image coordinates of cam0
l <line_id> <xs> <ys> <xe> <ye>      normalized end points
```

## What has been checked

On the development machine (no GPU, no GCC):

- `tests/test_kosha.py` passes: calibration conversion (the YAML is read back
  with OpenCV's `FileStorage`, as PL-VIO reads it), MAGSAC++ on synthetic
  matches, the track start rule, the line tracker and the KLT tracker on
  synthetic images, and `run_plvio.py` end to end (feature file, reuse,
  restarts, missing initialization, evaluation, plot, table) with a stand-in
  for `plvio_offline`.
- `plvio_offline.cpp` and the 14 estimator sources it is built from compile
  without errors (compile only, clang with C++14) against the headers of
  Eigen 3.4.0, Ceres 2.1.0 and OpenCV 4.5.4 together with `ros_shim/`, and
  the object files leave no symbol of the project unresolved.

Not checked there: the build with GCC and the pod's library versions,
linking, any run of the estimator, and `frontend.py` (DISK and LightGlue need
torch; it was only parsed). No accuracy number exists yet.
