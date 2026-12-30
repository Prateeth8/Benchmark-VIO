# PL-VIO with learned point front ends

[PL-VIO](https://github.com/HeYijia/PL-VIO) (He, Zhao, Guo, He, Yuan; Sensors
2018; upstream commit `ddec7f3`) is a monocular visual-inertial odometry that
optimizes point and line features together with IMU preintegration in a
sliding window. Here its point front end is replaced by one of three
algorithms; **everything after the front end is PL-VIO in all three**:

| | `--frontend` | Keypoints and matching | Outlier rejection |
|---|---|---|---|
| Algorithm 1 | `xfeat` (default) | XFeat + LighterGlue (the LightGlue trained for XFeat) | SupeRANSAC |
| Algorithm 2 | `aliked` | ALIKED + LightGlue | SupeRANSAC |
| Algorithm 3 | `eloftr` | Efficient LoFTR (detector-free) | SupeRANSAC |
| first version | `disk` | DISK + LightGlue | SupeRANSAC, or MAGSAC++ with `--ransac magsac` |
| baseline | `klt` | PL-VIO's own tracker: Shi-Tomasi + KLT | RANSAC fundamental matrix |

The target sequences are LaMAria `R_01_easy` and `R_02_easy`; the result is
compared with the ground truth the way
[Basalt-VIO-Kosha](https://github.com/Prateeth8/Basalt-VIO-Kosha) does.

> **Status: nothing here has been built or run.** The code was written on a
> machine without a GPU or a C++ toolchain; see
> [What has been checked](#what-has-been-checked). The first `setup_pod.sh`
> and smoke test on the pod are the real test.

```
cam0 ──> Algorithm 1, 2 or 3: matches to the previous image ──> SupeRANSAC ──> point tracks ─┐
                                                                (essential     (id, x, y)    │
                                                                 matrix)                     │ feature file
cam0 ──> LSD ──> LBD ──> matching to the previous image ────────────────────> line tracks ───┤
         (PL-VIO's own line features, same OpenCV classes)                   (id, 2 points)  │
                                                                                             ▼
imu0 ──> (IMU intrinsics, if a file is found) ──────────────────────────> plvio_offline (C++)
                                                             PL-VIO's estimator: IMU preintegration,
                                                             point and line reprojection factors,
                                                             marginalization; 30 solver iterations
                                                                                             │
                                                                                             ▼
                                                                    poses ──> ATE, APE, RTE, RRE vs GT
```

## What was changed, and why it has this shape

PL-VIO is three ROS nodes: `feature_tracker` (points: Shi-Tomasi corners, KLT
optical flow, RANSAC fundamental matrix), `LineFeature_tracker` (lines: LSD +
LBD) and `plvio_estimator`. The two trackers publish feature messages; the
estimator never sees an image.

1. **The point tracker is replaced; the estimator's method is not touched.**
   Each front end produces what `feature_tracker` publishes: per image a set
   of `track id -> point` in normalized image coordinates.
2. **Lines stay PL-VIO's own.** `kosha_plvio/lines.py` is a port of `linefeature_tracker.cpp` that
   calls the same OpenCV classes with the same thresholds. `--lines none` runs
   points only.
3. **No ROS.** PL-VIO targets ROS Kinetic; ROS 1 has no packages for Ubuntu
   22.04 or later, which the pod images use. `offline/plvio_offline.cpp` replaces
   `estimator_node.cpp`: it reads the feature file and the IMU samples and
   calls `Estimator::processIMU` / `Estimator::processImage` as the node does.
   The estimator sources compile unchanged against a few stand-in headers
   (`offline/ros_shim/`: logging macros, `ros::Time`, `std_msgs::Header`).
   Loop closure is not built (it is off in PL-VIO's configurations).
4. **Two upstream constants are changed.** `NUM_OF_F` in
   `vins_estimator/src/parameters.h`, 1000 -> 4000: the size of the
   estimator's fixed feature arrays, which are filled without a bounds check
   (`plvio_offline` also stops passing new features before they are full and
   reports it). And the time limit of the initialization's bundle adjustment
   in `initial/initial_sfm.cpp` (see [More optimization](#more-optimization)).

PL-VIO is **monocular**: only cam0 and the IMU are used. Its scale comes from
the IMU alone, and it needs enough motion to initialize (see
[Reading the results](#reading-the-results)).

### The point front ends

All three give the estimator the same thing: per cam0 image a set of
`track id -> point`. They differ in how the matches to the previous image are
found.

**Algorithms 1 and 2** (`kosha_plvio/frontend.py`, detectors in `backends.py`):

1. Keypoints and descriptors of the image (up to 1024): XFeat, or ALIKED
   (`aliked-n16`, at the image's own resolution).
2. LighterGlue / LightGlue matches the active tracks of the previous image to
   the new keypoints.
3. SupeRANSAC essential matrix (1.5 px) keeps the inliers; they continue
   their tracks.
4. New tracks start in the 40 px grid cells that hold no tracked point (best
   detector score per cell), up to 300 points per image.

**Algorithm 3** (`kosha_plvio/frontend_eloftr.py`): Efficient LoFTR matches
image pairs and has no keypoints that persist, so the tracks are kept by the
front end.

1. Efficient LoFTR matches the previous image to the current one
   (`eloftr.py`, the wrapper of Basalt-VIO-Kosha with its start-up self test).
   That self test found the positions of the transformers port exact only on
   the coarse grid of 8 px; in that case the current position of every match
   is refined with optical flow started from the match.
2. SupeRANSAC essential matrix keeps the inliers.
3. Every active track takes the motion of the nearest inlier match (within
   6 px of its previous position) as the start of an optical-flow refinement
   of its own position; it continues if the result stays within 4 px of that
   start, and ends if no match is near.
4. New tracks start at inlier matches in empty grid cells (highest match
   confidence per cell).

**SupeRANSAC** (`kosha_plvio/ransac.py`) is called as in its essential-matrix
example: PROSAC sampling in the order of the match confidence, MAGSAC scoring,
nested RANSAC as local optimization, least squares at the end; pixel positions,
the camera matrix and a threshold in pixels (`--ransac-px`). `--ransac magsac`
uses MAGSAC++ of OpenCV instead and needs no extra build.

Sources: XFeat and LighterGlue from `verlab/accelerated_features` (torch.hub),
ALIKED and LightGlue from `cvg/LightGlue`, Efficient LoFTR from Hugging Face
transformers (`zju-community/efficientloftr`), SupeRANSAC from
`danini/superansac` (built by `setup_pod.sh`).

The bilateral prefilter and the sudden-motion rule of Basalt-VIO-Kosha's
preprocessing are not included.

### More optimization

PL-VIO's configurations stop the sliding-window solver after 8 iterations
(`max_num_iterations`) to stay real time. Offline there is no such limit:

- `--iterations` (default **30**) sets the solver iterations per image, for the
  joint point + line + IMU optimization and for the line-only pass before it.
- The bundle adjustment of the initialization (`initial_sfm.cpp`) was cut off
  after 0.2 s; it now gets 5 s and up to 200 iterations.

`bash scripts/run_benchmark.sh small -- --iterations 60` tries more. The run
time of the estimator grows roughly with the number of iterations.

### Calibration

The calibration is the one Basalt-VIO-Kosha uses: `calibration.json` in the
sequence folder (the LaMAria pinhole calibration of the undistorted ASL
images), read with the same conventions (`T_b_s` = `T_imu_cam`, quaternion
order xyzw). `kosha_plvio/calibration.py` writes PL-VIO's YAML from it for
every run (`plvio_config.yaml` in the result folder).

Three things address a calibration that is not exact:

- **Camera-IMU extrinsics are refined online** (`--estimate-extrinsic 1`,
  default; PL-VIO's own mechanism): the estimator optimizes `T_imu_cam0`
  around the calibrated value. Each run prints how far the estimate moved
  from the calibration (rotation in degrees, translation in mm) and writes
  both to `plvio_extrinsics.txt`. A change of more than a few tenths of a
  degree that repeats across sequences points at the calibration;
  `--estimate-extrinsic 0` keeps the calibration fixed.
- **Raw IMU samples.** Basalt-VIO-Kosha found that the LaMAria ASL folders
  hold IMU samples without the factory rectification, and its
  `check_calibration.py` writes `imu_intrinsics.json` (gyroscope matrix, both
  biases). `--imu-intrinsics auto` (default) applies such a file when it finds
  one for the sequence: `<sequence folder>/imu_intrinsics.json`,
  `<output-root>/<tag>/imu_intrinsics.json`, or the newest
  `basalt-vio-out/*/<tag>/*/imu_intrinsics.json`. A path selects a file
  (intrinsics of one sequence can be applied to the others: they share the
  device calibration); `none` uses the raw samples. The run prints which was
  used. **That file is estimated against the ground truth of a sequence**, so
  a result obtained with it is not a blind result for that sequence.
- **Camera-IMU time offset**: `--imu-time-shift-ms` is added to the IMU
  timestamps. PL-VIO does not estimate it. Default 0.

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
glog, Boost), creates the Python environment
`/root/plvio/Benchmark-VIO/PL-VIO/.venv` (upgrades pip, installs
`requirements.txt`), installs LightGlue (for ALIKED) and builds SupeRANSAC
from their repositories, fetches the network weights once, provides Ceres
Solver (the
system package if it is older than 2.2, otherwise Ceres 2.1.0 built from
source, because PL-VIO uses an interface that 2.2 removed) and builds
`plvio_offline` into `<clone folder>/../benchmark-vio-build/plvio/build` (local disk: `/workspace` refuses chmod, which breaks CMake),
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

bash scripts/run_benchmark.sh smoke     # unit tests + 300 images of R_01_easy with each algorithm
bash scripts/run_benchmark.sh small     # 1000 images of R_01_easy with each algorithm, compared with GT
bash scripts/run_benchmark.sh full      # R_01_easy and R_02_easy complete with each algorithm, compared with GT

ALGOS=xfeat bash scripts/run_benchmark.sh small          # one algorithm (xfeat, aliked, eloftr, disk, klt)
BASELINE=1 bash scripts/run_benchmark.sh full            # also PL-VIO's own KLT tracker, same estimator
bash scripts/run_benchmark.sh small -- --iterations 60   # options for run_plvio.py after "--"
```

Input: `$DATA_ROOT/<tag>/{cam0,imu0,calibration.json,gt/pose_gt.txt}`, default
`/workspace/prateeth/lamaria/data/training`. Output:
`$OUTPUT_ROOT/<tag>/<run-name>_<algorithm>/`, default
`/workspace/prateeth/lamaria/benchmark-vio-out/plvio`. `small` and `full` end
with one table per algorithm (one row per sequence).

One sequence directly: `python run_plvio.py R_01_easy [options]`;
`python run_plvio.py --help` lists the options.

The feature file of a sequence is kept in
`$OUTPUT_ROOT/<tag>/_features_<front end>_<lines>_<settings hash>/` and reused
by later runs with the same front-end settings, so trying estimator settings
(`--iterations`, `--imu-noise`, `--estimate-extrinsic`) does not run the
networks again.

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
| `plvio_extrinsics.txt` | calibrated and last estimated `T_imu_cam0` |
| `imu_corrected.csv` | the IMU samples given to the estimator, if they were corrected or shifted |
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
| `kosha_plvio/frontend.py` | Algorithms 1 and 2 (and DISK): tracks from keypoints, LightGlue and the essential matrix |
| `kosha_plvio/backends.py` | XFeat + LighterGlue, ALIKED + LightGlue, DISK + LightGlue behind one interface |
| `kosha_plvio/frontend_eloftr.py` | Algorithm 3: tracks from Efficient LoFTR matches |
| `kosha_plvio/eloftr.py` | Efficient LoFTR wrapper with its self test, from Basalt-VIO-Kosha |
| `kosha_plvio/ransac.py` | SupeRANSAC (and MAGSAC++) essential matrix |
| `kosha_plvio/tracks.py` | MAGSAC++ call and the rule that starts new tracks |
| `kosha_plvio/lines.py` | LSD + LBD line tracks (port of `linefeature_tracker.cpp`) |
| `kosha_plvio/klt.py` | KLT point tracks (port of `feature_tracker.cpp`), for the baseline |
| `kosha_plvio/extract.py` | runs the front end over a sequence, writes the feature file |
| `kosha_plvio/calibration.py` | LaMAria / Basalt calibration -> PL-VIO YAML, IMU noise |
| `kosha_plvio/dataset.py`, `evaluation.py`, `plotting.py` | from Basalt-VIO-Kosha (`kosha_vio/`), unchanged apart from the plot being cut out of `visualization.py` |
| `offline/plvio_offline.cpp`, `CMakeLists.txt` | the estimator as an offline program |
| `offline/ros_shim/` | stand-in headers for the ROS pieces the estimator sources use |
| `scripts/setup_pod.sh` | environment, dependencies, build |
| `scripts/run_benchmark.sh` | smoke test, 1000-image test, full run, per algorithm |
| `scripts/summarize.py` | results table of a run |
| `tests/test_kosha.py` | checks that need no GPU and no PL-VIO binary |

Feature file, one block per image (`#` starts a comment):

```
frame <index> <timestamp_ns> <num_points> <num_lines>
p <track_id> <x> <y>                 normalized image coordinates of cam0
l <line_id> <xs> <ys> <xe> <ye>      normalized end points
```

## What has been checked

Nothing in this folder has been built or run on a pod, and no accuracy number
exists.

**First version (DISK front end, runner, evaluation)**, on the development
machine:

- `tests/test_kosha.py` passed (6 tests at that time): calibration conversion
  (the YAML read back with OpenCV's `FileStorage`), MAGSAC++ on synthetic
  matches, the track start rule, the line tracker and the KLT tracker on
  synthetic images, and `run_plvio.py` end to end with a stand-in for
  `plvio_offline`.
- `plvio_offline.cpp` and the 14 estimator sources compiled without errors
  (compile only, clang, C++14) against the headers of Eigen 3.4.0, Ceres 2.1.0
  and OpenCV 4.5.4 together with `ros_shim/`.

**This version (three algorithms, SupeRANSAC, more iterations, calibration
options) was not executed anywhere**, by request: not the Python, not the
tests, not a compiler. It was checked by reading:

- every Python file parses, both shell scripts pass `bash -n`;
- the calls into XFeat, LighterGlue, ALIKED / LightGlue (cvg) and SupeRANSAC
  were written against the source files of those projects as of
  2026-12-30 (function names, argument order, returned keys). One finding
  from that reading is built in: SupeRANSAC's `estimateEssentialMatrix`
  divides the threshold inside the settings object it is given, so a new
  settings object is made for every call;
- the C++ additions (extrinsics output, one log line, the SfM limits) are a
  few lines and were not compiled.

So expect first-run errors in this order of likelihood: the SupeRANSAC build
in `setup_pod.sh`, the three front ends at their first image, the C++ build.
`setup_pod.sh` imports every package and loads every network, and the smoke
test runs `tests/test_kosha.py` (including SupeRANSAC on synthetic matches)
before any sequence, so these show up in the first minutes.
