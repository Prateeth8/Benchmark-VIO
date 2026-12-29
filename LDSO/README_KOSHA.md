# LDSO-Kosha

Stereo visual-inertial odometry with loop closure for the LaMAria sequences
(`R_01_easy`, `R_02_easy`, `R_03_easy`), built in the LDSO folder of
Benchmark-VIO:

- **front end**: DISK keypoints + LightGlue matching (both from kornia) +
  MAGSAC++ (OpenCV), the front end of Basalt-VIO-Kosha versions 1-3;
- **IMU**: preintegration between keyframes, calibration and noise model read
  as in Basalt-VIO-Kosha;
- **back end**: a GTSAM factor graph over poses, velocities, biases and
  landmarks, with landmarks triangulated from the stereo head;
- **loop closure**: LightGlue + MAGSAC++ + PnP between keyframes, in a GTSAM
  pose graph.

```
cam0, cam1 ─> DISK ─> LightGlue ─> MAGSAC++ ─> tracks: id -> pixel, per camera
                                                  │
IMU ─> preintegration ────────────────────────────┤
                                                  ▼
                    keyframe? ── no ──> pose predicted by the IMU from the last keyframe
                        │ yes
                        ▼
       GTSAM fixed-lag smoother (window of 12 keyframes)
         previous state (X, V, B) ── IMU factor ── current state (X, V, B)
         pose X ── projection factor (cam0 / cam1) ── landmark L
         new landmarks: triangulated from the stereo pair, or from several keyframes
                        │ keyframe poses, landmarks
                        ▼
       loop closure: older keyframes nearby ─> LightGlue + MAGSAC++ ─> PnP RANSAC
                        │ relative pose between two keyframes
                        ▼
       GTSAM pose graph: odometry + gravity direction + loop factors
                        │
                        ▼
       trajectory of every frame (estimate.txt), compared with the ground truth
```

## Status

Everything except the networks is tested on the CPU with synthetic stereo +
IMU data that has the Aria rig geometry (`tests/`, 6 tests): the smoother
(4.6 mm ATE over a 20 m walk, both IMU biases recovered), its recovery from a
failed optimization, loop detection and PnP, the pose graph (drift removed, a
wrong loop rejected) and `run_ldso.py` from the data folder to `metrics.csv`.
The tests pass with GTSAM 4.2 and 4.3, NumPy 1.26 and 2.4, OpenCV 4.11 and 5.1.

**It has not been run on a GPU or on LaMAria data yet.** The front end is the
code that ran in Basalt-VIO-Kosha, with the dense-stereo branch removed and
loop matching added; that edit has only been syntax-checked. All thresholds
are first guesses. Run `scripts/smoke_test.sh` first.

## What is left of LDSO

LDSO is a monocular, direct method: it aligns image intensities to track the
camera and optimizes a photometric error in its window. The requested front
end produces feature tracks and the requested back end is a GTSAM
visual-inertial graph, so both of LDSO's core parts are replaced and **the
LDSO C++ sources in this folder are not compiled or called**. They are the
upstream snapshot (tum-vision/LDSO, commit `9b0c48c`), kept as the reference.
What carries over is LDSO's structure:

| LDSO | Here |
|---|---|
| `FullSystem`: tracking, keyframe decision, window optimization | `kosha_ldso/estimator.py`, `backend.py` |
| `FeatureDetector` (corners + ORB descriptors on keyframes) | DISK keypoints and descriptors (`frontend.py`) |
| `CoarseTracker` (direct image alignment) | LightGlue matches verified by MAGSAC++; pose from the smoother |
| `EnergyFunctional` (photometric window with marginalization) | GTSAM fixed-lag smoother: IMU and reprojection factors, marginalization |
| `ImmaturePoint` depth filter, monocular | triangulation from the stereo head (or several keyframes) |
| `LoopClosing`: DBoW3 candidates, ORB matching, PnP RANSAC | candidates by position, LightGlue + MAGSAC++, PnP RANSAC (`loop_closure.py`) |
| Sim3 pose graph (g2o) | SE3 pose graph (GTSAM); scale is observable with stereo + IMU (`pose_graph.py`) |

## The factor graph

Variables per keyframe `k`: pose `X(k)` (world from IMU), velocity `V(k)`,
biases `B(k)`. Per landmark: a 3D point `L(track id)`.

- `CombinedImuFactor` between the **previous state** `(X, V, B)(k-1)` and the
  **current state** `(X, V, B)(k)`: preintegrated IMU samples and the bias
  random walk.
- `GenericProjectionFactor` (pinhole, Huber loss, 1 px) between a **pose** and
  a **landmark**, one per camera that sees it. A cam1 factor carries the cam1
  extrinsics, so a stereo pair fixes the depth through the 13.8 cm baseline.
- Priors on the first state: position and heading fixed, attitude from the
  accelerometer, velocity zero with 1 m/s sigma, biases zero with 0.2 m/s² and
  0.02 rad/s sigma.
- **Landmarks** start by triangulation: from the stereo pair as soon as both
  cameras see the track (at least 0.4° between the rays, about 20 m), or from
  two or more optimized keyframes with at least 2° parallax. On Aria the two
  cameras point 75° apart and overlap only in a strip, so most landmarks come
  from motion; the stereo ones fix the scale.
- The window keeps 12 keyframes. Older states are marginalized into a linear
  prior. A landmark is marginalized one keyframe after its last observation
  (if landmarks stayed as long as the states, removing a state would tie all
  its landmarks into one dense prior; that measured two to three times
  slower).
- **Loop closures** cannot enter a window that has marginalized the old
  keyframe, so they go into a pose graph over all keyframes, as in LDSO:
  between-factors from the smoother, one between-factor per loop, and an
  attitude factor per keyframe so that the pose graph only moves position and
  heading (roll and pitch are observable from gravity). After each
  optimization a loop whose residual stays above 6 sigma is dropped.

Two smoothers are available: `--smoother incremental` (iSAM2, default, about
40 ms per keyframe on the synthetic data on a laptop CPU) and
`--smoother batch` (Levenberg-Marquardt, about 100 ms).

Keyframes: at least 2 and at most 6 frames apart; in between, a frame becomes
a keyframe when the tracks shared with the last keyframe moved by 15 px
(median) or fewer than 60 % of them are left. Frames that are not keyframes
get their pose from the IMU, predicted from the last keyframe.

## Calibration

`kosha_ldso/calibration.py` reads the LaMAria pinhole calibration
(`calibration.json` of each sequence) the way Basalt-VIO-Kosha does: pinhole
intrinsics of the undistorted ASL images, `T_b_s` of each camera as
`T_imu_cam` (the body frame is the right IMU), quaternions in `xyzw` order. A
Basalt calibration JSON (`basalt_calib.json` of a Basalt-VIO-Kosha run) is
accepted too.

IMU noise: `--imu-noise tuned` (default) is the model Basalt-VIO-Kosha settled
on in version 3 (accelerometer 1.6e-2, gyroscope 2.82e-4, bias random walks
1e-3 and 1e-4, continuous time); `--imu-noise file` takes the datasheet
densities of the calibration file. The ASL folders hold raw IMU samples;
`--imu-intrinsics imu_intrinsics.json` applies the correction estimated by
Basalt-VIO-Kosha's `check_calibration.py`. Without it the back end estimates
the biases from wide priors.

## Setup on the pod

```bash
mkdir -p /root/ldso && cd /root/ldso
git clone -b ldso-disk-lightglue-gtsam https://github.com/Prateeth8/Benchmark-VIO.git
bash Benchmark-VIO/LDSO/scripts/setup_pod.sh
```

The clone goes into `/root/ldso/` because other modules of this repository
are cloned to `/root` on the same pod, each on its own branch. The script
creates the Python environment `/root/ldso/Benchmark-VIO/.venv`,
upgrades pip, installs `requirements.txt`, checks the imports, the GPU and the
DISK / LightGlue weights, and runs the CPU tests. Nothing is compiled. `/root`
is wiped when a RunPod pod restarts: run the three lines again then. Data and
results stay under `/workspace`.

## Tests and runs

```bash
cd /root/ldso/Benchmark-VIO/LDSO
bash scripts/smoke_test.sh                               # simple test: CPU tests + 200 frames
bash scripts/run_lamaria.sh R_01_easy --max-frames 1000  # 1000-frame test
bash scripts/run_lamaria.sh                              # R_01_easy, R_02_easy, R_03_easy, complete
```

Each prints the metrics against the ground truth; `run_lamaria.sh` ends with a
table of all sequences, also written to
`<output-root>/comparison_<run-name>.md`. To put the Basalt-VIO-Kosha results
next to it:

```bash
BASALT_ROOT=/workspace/prateeth/lamaria/basalt-vio-out/version3 bash scripts/run_lamaria.sh
```

Defaults: data in `/workspace/prateeth/lamaria/data/training/<tag>/`
(`cam0`, `cam1`, `imu0`, `calibration.json`, `gt/pose_gt.txt`), results in
`/workspace/prateeth/lamaria/benchmark-vio-out/ldso/version1/<tag>/<run-name>/`
(`DATA_ROOT`, `OUTPUT_ROOT`, `RUN_NAME` change them). Directly:

```bash
../.venv/bin/python run_ldso.py R_01_easy --max-frames 1000
../.venv/bin/python run_ldso.py --dataset-path <dir> --calib <json> --gt <poses> --output <dir>
../.venv/bin/python run_ldso.py -h
```

| Option | Meaning |
|---|---|
| `--max-frames N` | first N frames only |
| `--klt` | follow tracks LightGlue does not match with optical flow (Basalt-VIO-Kosha v3; longer tracks) |
| `--max-detections`, `--grid-size`, `--magsac-px` | DISK budget, cell size for new tracks, MAGSAC++ threshold |
| `--no-stereo` | cam0 only (landmarks from motion; the scale then comes from the IMU alone) |
| `--no-mono-landmarks` | landmarks from the stereo head only |
| `--smoother incremental\|batch`, `--lag` | fixed-lag smoother and its window |
| `--kf-min-gap`, `--kf-max-gap`, `--kf-parallax-px` | keyframe selection |
| `--imu-noise tuned\|file`, `--imu-noise-scale`, `--imu-intrinsics` | IMU model |
| `--no-loop`, `--loop-radius-m`, `--loop-drift-ratio`, `--loop-min-time-gap-s`, `--loop-min-kf-gap`, `--loop-min-verified`, `--loop-min-inliers` | loop closure |
| `--align se3\|sim3`, `--gt-sensor auto\|cam0\|imu` | evaluation |

## Outputs

| File | Content |
|---|---|
| `estimate.txt` | `timestamp[ns] tx ty tz qx qy qz qw`, world from IMU, every frame, with loop closure |
| `estimate_vio.txt` | the same from the smoother alone (no loop closure) |
| `trajectory_tum.txt` | `estimate.txt` with timestamps in seconds |
| `metrics.csv`, `metrics_vio.csv` | ATE, APE rotation, RTE, RRE (rmse, mean, median, std, min, max) of the two |
| `trajectory_plot.png` | estimate against ground truth: x-z, y-z, x-y, 3D |
| `summary.json` | the numbers of the comparison table |
| `states.csv` | per keyframe: pose, velocity, gyroscope and accelerometer bias |
| `loops.csv` | every loop candidate that was matched: LightGlue matches, MAGSAC++ inliers, PnP inliers, gravity check, accepted, correction, residual |
| `frame_stats.csv` | per frame: detections, tracks, stereo matches, landmarks, factors, gated and outlier observations, back-end time |
| `reconstruction.ply` | landmarks, in the smoother's world frame (not loop-corrected) |
| `run_config.json`, `run.log` | options and console output |

The evaluation is the one of Basalt-VIO-Kosha (`kosha_ldso/evaluation.py` is
its `evaluation.py`): the estimate is interpolated at the ground-truth
timestamps, aligned rigidly (`--align sim3` adds scale), and the ground-truth
sensor (cam0 or IMU) is detected from the constant rotation error.

## Known limits

- Loop candidates are found by position in the estimate (3 m plus 3 % of the
  path walked since), not by appearance. A revisit is missed if the drift is
  larger than that. LDSO uses a bag of words; Basalt-VIO-Kosha has MixVPR,
  which could supply the candidates here.
- With little drift a loop can make the result slightly worse: on the
  synthetic 16 s test the smoother alone has 0.9 cm ATE and the loop-closed
  trajectory 1.6 cm, because a PnP pose from a 758 x 572 image is less exact
  than that. `metrics.csv` and `metrics_vio.csv` show both.
- Without `--klt`, a track ends when DISK does not detect the point again or
  LightGlue does not match it (Basalt-VIO-Kosha measured a median track life
  of about six frames). Short tracks give few landmarks from motion.
- The first state assumes the device is roughly at rest (attitude from the
  accelerometer, zero velocity with 1 m/s sigma).
- Processing is sequential, not real time: front end and back end run one
  after the other in Python.

## Layout

```
run_ldso.py              command-line entry point
kosha_ldso/
  calibration.py         LaMAria / Basalt calibration -> rig, IMU noise
  dataset.py             ASL folder reader (from Basalt-VIO-Kosha)
  frontend.py            DISK + LightGlue + MAGSAC++, stereo and loop matching
  klt.py                 optional optical-flow track continuation
  imu.py                 IMU slicing, initial attitude
  backend.py             GTSAM visual-inertial fixed-lag smoother
  loop_closure.py        loop candidates, verification, PnP
  pose_graph.py          GTSAM pose graph
  estimator.py           keyframes; ties back end, loop closure, pose graph
  pipeline.py            front end + estimator
  evaluation.py          ATE, APE rotation, RTE, RRE (from Basalt-VIO-Kosha)
  plotting.py            trajectory plot, PLY
  gtsam_compat.py        GTSAM 4.2 / 4.3 differences
scripts/                 setup_pod.sh, smoke_test.sh, run_lamaria.sh, compare_runs.py
tests/                   CPU-only tests on synthetic data
```

## License

The new code (`kosha_ldso/`, `run_ldso.py`, `scripts/`, `tests/`) is under the
license of this repository (`LICENSE` at the top, Apache 2.0); `dataset.py`,
`evaluation.py`, `klt.py`, most of `frontend.py` and the plot come from
Basalt-VIO-Kosha (MIT, same author). LDSO is GPLv3 (`LICENSE.txt` in this
folder); its sources are included unmodified and are neither compiled nor
linked. DISK and LightGlue are used through
[kornia](https://github.com/kornia/kornia); check the licenses of their
pretrained weights before commercial use.
