# DSO with a learned front end, the IMU and a GTSAM back end

[DSO](https://github.com/JakobEngel/dso) (Direct Sparse Odometry, commit
`7b0c99f`) with the DISK + LightGlue + MAGSAC++ front end of
[Basalt-VIO-Kosha](https://github.com/Prateeth8/Basalt-VIO-Kosha) (its
versions 1-3), the IMU, and a visual-inertial back end on GTSAM factor graphs
with loop closures. Built for the LaMAria training sequences `R_01_easy`,
`R_02_easy`, `R_03_easy`, with the calibration handling of Basalt-VIO-Kosha.

The upstream README is [README.md](README.md). Everything below describes
what was added.

```
cam0, cam1 ─> preprocessing ─> DISK ─> LightGlue ─> MAGSAC++ ──┐ tracks (id -> pixel),
   │          (CLAHE, bilateral,  │    (temporal, stereo;     │ stereo matches
   │           unsharp mask)      │     SGBM dense stereo)    │
   │                              │ keypoints,                │
   │  raw cam0                    ▼ motion since last frame   │
   ├──────────────────────────> DSO ── relative poses of ──┐  │
   │   photometric tracking and bundle      its keyframes  │  │
   │   adjustment; points on the keypoints  (no scale)     ▼  ▼
IMU ───────────────────────────────────────────────> GTSAM back end
   │                                                 states: pose, velocity, biases
   └─> MixVPR ─> keyframe initializer ─> loop         3D landmarks, stereo triangulation
                 candidates ─> PnP ─────────────────> sliding window + pose graph
                                relative poses
```

## Status

**Not run yet.** The code was written on a machine without a GPU, without
the build dependencies and without the data; only its syntax was checked
there. The first run on the pod (`scripts/setup_pod.sh`, then the tests below)
is the first time it is compiled and executed, so expect fixes. Results will
be added here once they exist.

## What DSO takes from the front end

DSO is a direct method. It has no keypoints and no matcher: it aligns every
image to the last keyframe by minimizing brightness differences, and refines
the last 5-7 keyframes and the depths of about 2000 points in a photometric
bundle adjustment. A feature front end therefore cannot replace "its matcher".
It is connected in the two places where DSO makes a choice that features can
make better:

| DSO step | original | here |
|---|---|---|
| Which pixels become points of a new keyframe (`FullSystem::makeNewTraces`) | gradient-based pixel selector | the DISK keypoints of that image (`--dso-points disk`). `hybrid` adds selector points in between, `dso` is the original. With fewer than 300 keypoints the selector fills up. |
| Where the image alignment starts (`FullSystem::trackNewCoarse`) | constant velocity, then 26 small rotations around it | first the rotation between the two images from the MAGSAC++ essential matrix (or from the gyroscope, if the two disagree by more than 1.5 degrees or the matrix has fewer than 30 inliers) with the constant-velocity translation; then the original guess; then rotation and translation direction of the essential matrix. `--no-dso-prior` is the original. |

DSO's initializer, photometric bundle adjustment, marginalization and keyframe
decisions are unchanged. The run prints how many points lay on DISK keypoints
and on how many frames the front-end start gave the alignment result.

DSO sees the **raw** cam0 image (CLAHE would break the brightness constancy it
relies on), cropped to a size divisible by 16 for its image pyramid (758 x 572
becomes 752 x 560; a crop only moves the principal point). There is no
photometric calibration for the Aria cameras, so DSO estimates an affine
brightness change per frame, as in its `mode=1`.

## The GTSAM back end (`kosha_dso/backend.py`)

DSO uses one camera: its trajectory has no metric scale, drifts in scale and
knows nothing about gravity. The back end is where the IMU, the second camera
and the loop closures come in.

Variables per keyframe `k` and landmark `j`: pose `X(k)`, velocity `V(k)`,
IMU biases `B(k)`, 3D landmark `L(j)`.

| Factor | Connects | From |
|---|---|---|
| `CombinedImuFactor` | previous state `(X, V, B)(k-1)` and current state `(X, V, B)(k)` | IMU samples between the two keyframes, preintegrated (1000 Hz, right IMU = body frame) |
| `GenericProjectionFactorCal3_S2` | `X(k)`, `L(j)` | pixel of track `j` in cam0 or cam1 of keyframe `k`, Huber loss |
| `BetweenFactorPose3` | `X(a)`, `X(b)` | relative pose of two DSO keyframes |
| `PriorFactor` | first keyframe; held keyframes | gravity-aligned start; see below |

**Landmarks** start from a triangulation. A track seen in cam0 and cam1 of the
same keyframe is triangulated from the stereo camera head (metric at once;
needs 0.5 degrees between the two rays, about 15 m with the 13 cm baseline).
The two Aria cameras share only a strip of the view, so most tracks are seen
by cam0 alone: those are triangulated from two or more keyframes once the
rays are 2 degrees apart. `--stereo-only-landmarks` restricts the map to the
stereo head.

**DSO relative poses.** When a keyframe leaves DSO's window its pose is final;
its relative pose to the next keyframe goes to the back end. The translation
is in DSO's unit. The back end keeps a running median, over the last 40 such
pairs, of the ratio between its own estimate of the distance and DSO's; that
is the unit. Until five pairs have voted only the rotation of a DSO pose is
used. If DSO loses track it starts again (as its own dataset runner does) and
the unit is estimated anew.

**Two graphs.**

1. *Sliding window*, every keyframe: the last 12 keyframes are optimized with
   Levenberg-Marquardt together with their landmarks. The 10 before them stay
   in the graph with their poses held, so the landmarks keep those
   observations. This is a conditioning on the old states, not a
   marginalization.
2. *Pose graph*, at the end: one pose per keyframe, the sliding-window result
   between consecutive keyframes, and the loop closures. A loop that still
   disagrees by more than 6 sigma after the optimization is removed and the
   graph is solved again.

**Loop closures.** MixVPR retrieves older keyframes, LightGlue matches the
tracks of the older keyframe to the keypoints of the current one, MAGSAC++
checks them with an essential matrix (all as in Basalt-VIO-Kosha). New here:
the matched tracks have 3D landmarks, so PnP with RANSAC gives the metric
relative pose that the pose graph needs.

So every run has two trajectories, and a third for reference:

| File | What |
|---|---|
| `estimate.txt` | final: sliding window + pose graph with loop closures |
| `estimate_online.txt` | what was known when each frame arrived |
| `dso_trajectory.txt` | DSO alone (compared with a similarity alignment) |

**Keyframes** of the back end are DSO's keyframes, the keyframes of the place
recognition, and at least every 8th frame (so the back end also runs while
DSO initializes or is lost).

## Calibration

`kosha_dso/calibration.py` reads the LaMAria pinhole calibration
(`calibration.json` of a sequence: `cam0`, `cam1` with `T_b_s`, `imu0`) or the
Basalt JSON that Basalt-VIO-Kosha writes from it. The ASL folders hold images
already undistorted to the pinhole model, which is what DSO needs.

The IMU noise model is the one Basalt-VIO-Kosha arrived at (`--imu-noise
tuned`: accelerometer 1.6e-2, gyroscope 2.82e-4, random walks 1e-3 / 1e-4);
`datasheet` uses the densities of the file. The LaMAria IMU samples are raw,
so the back end starts with wide bias priors (0.3 m/s^2, 0.03 rad/s);
`--imu-intrinsics` applies the `imu_intrinsics.json` of Basalt-VIO-Kosha's
`check_calibration.py`.

## Setup on the pod

```bash
cd /root
git clone -b dso-disk-lightglue-gtsam https://github.com/Prateeth8/Benchmark-VIO.git
bash Benchmark-VIO/dso/scripts/setup_pod.sh
```

It installs Eigen, SuiteSparse and Boost, creates the Python environment
`/root/Benchmark-VIO/.venv` (pip upgraded; the image's CUDA build of torch
stays visible), installs `requirements.txt`, builds the `pydso` module and
checks the imports. DSO is built without OpenCV and Pangolin: images come
from Python.

## Tests and runs

```bash
cd /root/Benchmark-VIO/dso
source ../.venv/bin/activate

python tests/test_backend_synthetic.py            # 1. back end on simulated data
bash scripts/smoke_test.sh                        # 2. simple test: 300 frames, every stage
bash scripts/run_lamaria.sh R_01_easy --max-frames 1000   # 3. 1000 frames
bash scripts/run_lamaria.sh                       # 4. R_01, R_02, R_03 complete
```

1. needs no data, GPU or DSO: a simulated rig with the LaMAria extrinsics
   walks a loop; checks gravity, preintegration, stereo triangulation, the
   conversion of DSO's unit and the pose graph.
2. checks that every stage produced something and every output file exists.
3. and 4. write per sequence `<output-root>/<tag>/<run-name>/` and a table of
   all sequences (`comparison_<run-name>.md`). With
   `BASALT_ROOT=/workspace/prateeth/lamaria/basalt-vio-out/version4` the
   newest Basalt-VIO-Kosha run of each sequence is put next to it.

Data is read from `/workspace/prateeth/lamaria/data/training/<tag>/`, results
go to `/workspace/prateeth/lamaria/benchmark-vio-out/dso/version1/`
(`DATA_ROOT`, `OUTPUT_ROOT`).

The evaluation is the one of Basalt-VIO-Kosha (`kosha_dso/evaluation.py`,
`diagnose.py`, unchanged): the estimate is interpolated at the ground-truth
timestamps, aligned rigidly (`--align sim3` adds scale), then ATE, rotation
error and relative errors over 1 s; the sensor the ground truth refers to is
detected; `failure_report.txt` says where a run goes wrong.

Ablations: `--no-dso` (front end + GTSAM only), `--no-dso-factors` (DSO runs
but does not reach the graph), `--dso-points dso --no-dso-prior` (original
DSO), `--no-loops`, `--stereo-only-landmarks`.

## Files

```
run_dso.py                 command-line entry point
kosha_dso/
  frontend.py              DISK + LightGlue + MAGSAC++ (from Basalt-VIO-Kosha; added:
                           all keypoints, motion from the essential matrix,
                           track features for loop closures)
  dso.py                   DSO wrapper: crop, motion prior, keyframe pairs
  backend.py               GTSAM: sliding window and pose graph
  loop.py                  relative pose of a loop closure (PnP)
  pipeline.py              the stages in order
  calibration.py           LaMAria / Basalt calibration -> camera rig, IMU noise
  klt.py stereo.py preprocess.py keyframes.py place_recognition.py
  evaluation.py diagnose.py visualization.py dataset.py lamaria.py
                           from Basalt-VIO-Kosha, unchanged apart from names
python/pydso.cpp           pybind11 module around dso::FullSystem
scripts/                   setup_pod.sh, smoke_test.sh, run_lamaria.sh, compare_runs.py
tests/                     test_backend_synthetic.py
```

Changes to DSO's own sources: `src/FullSystem/FullSystem.{h,cpp}`
(`setExternalKeypoints`, `setMotionPrior`, their use in `makeNewTraces` and
`trackNewCoarse`), `src/FullSystem/HessianBlocks.h` (keypoints of a frame),
`src/util/settings.{h,cpp}` (three settings), `CMakeLists.txt` (option
`BUILD_PYDSO`). With `setting_extPointMode = 0` and no motion prior DSO
behaves as before.

## Limits

- The sliding window holds old states instead of marginalizing them, and the
  loop closures act in a pose graph at the end. They do not correct the
  online trajectory, the landmarks, velocities or biases.
- The pose graph has six degrees of freedom per pose; roll and pitch, which
  the IMU observes, are not protected from a wrong loop closure beyond the
  robust loss and the 6-sigma check.
- DSO runs without photometric calibration (vignetting, response), which it
  is known to depend on, on wide-angle images.
- Only one `DsoSystem` per process: DSO keeps its calibration in globals.

## License

DSO is GPLv3 (see `LICENSE`); the code added here is linked with it and is
under the same license. The modules taken from Basalt-VIO-Kosha are MIT
(Copyright (c) 2026 Prateeth Rao) and are used here under GPLv3-compatible
terms.
