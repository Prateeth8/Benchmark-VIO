# BAD SLAM with the Kosha learned front end

[BAD SLAM](https://github.com/ETH3D/badslam) (Schöps, Sattler, Pollefeys,
CVPR 2019; upstream commit `c66bdc8`) with the first front end of
[Basalt-VIO-Kosha](https://github.com/Prateeth8/Basalt-VIO-Kosha) added to it:
**DISK** keypoints and **LightGlue** matching (both through kornia) and
**MAGSAC++** geometry (OpenCV), run on the LaMAria benchmark sequences
`R_01_easy`, `R_02_easy`, `R_03_easy`.

> **Status: written without a GPU machine; not yet built or run.** The Python
> files pass a syntax check only, the C++ changes have not been compiled.
> The first `setup_pod.sh` and smoke test on the pod are the real test.

```
cam0, cam1 ──> stereo depth (rectification + SGBM) ──> depth image of cam0 ─┐
                                                                             │ RGB-D frames
cam0 ──> DISK ──> LightGlue ──> MAGSAC++ essential matrix ──┐                ▼
         (keypoints) (matches to     (outliers, rotation,   │      BAD SLAM (C++ / CUDA)
                      previous frame) translation direction) │      direct frame-to-keyframe
                                         scale from the      ├────> alignment, started from
                                         matches with depth ─┘      the front-end pose;
                                                                    direct surfel bundle
                                         previous_T_frame           adjustment
                                         per frame                        │
                                                                          ▼
                                                             poses ──> ATE, APE, RTE, RRE vs GT
```

## What was changed, and why it has this shape

BAD SLAM is a *direct RGB-D* method. It has no feature front end to swap: every
frame is aligned photometrically and geometrically to the last keyframe,
starting from a constant-motion prediction, and the keyframes are refined by
direct bundle adjustment of a surfel map. Two consequences for LaMAria:

1. **It needs depth images, and LaMAria has none.** The depth of cam0 is
   computed from the two SLAM cameras with the dense stereo matcher of
   Basalt-VIO-Kosha (`kosha_badslam/stereo.py`, unchanged) and mapped to cam0's
   pixel grid (`depth.py`). The Aria cameras point about 75 degrees apart, so
   only the strip both see (roughly the outer 30 % of cam0) gets depth. BAD
   SLAM was designed for dense, clean depth of a depth camera up to a few
   meters; a narrow strip of stereo depth with a 14 cm baseline is far from
   that. Expect this, more than the front end, to limit the accuracy. The run
   prints how much depth each frame has.
2. **The learned front end replaces the motion prediction.** Direct alignment
   only converges from a nearby start, and a constant-motion guess is poor for
   a head-worn camera at 10-20 fps. `frontend.py` estimates the relative pose
   of every frame to the frame before it; BAD SLAM starts its alignment there.

BAD SLAM does not use the IMU. This is a visual (stereo-depth) result, not a
visual-inertial one; the IMU calibration is only used to express the estimate
in the IMU frame for the comparison with the ground truth.

### C++ (`applications/badslam/src/badslam/`)

| File | Change |
|---|---|
| `bad_slam_config.h` | `frontend_poses_path`, `frontend_mode` |
| `main.cc` | options `--frontend_poses FILE`, `--frontend_mode prior\|replace`; stops if the file cannot be read |
| `bad_slam.h`, `bad_slam.cc` | `LoadFrontendPoses`, `GetFrontendPose`, `LogFrontendStatistics`; `RunOdometry` uses the pose |

`--frontend_mode prior` (default): the front-end pose is the first start value
of `TrackFramePairwise`, the constant motion model the second; the alignment
continues from the one with the lower cost, so a wrong front-end pose can
still lose. `replace`: frames with a metric front-end pose skip the direct
alignment (the keyframes are still bundle adjusted). At the end BAD SLAM logs
on how many frames the pose was used and how far the front end and the motion
model each were from the aligned pose (`Front end: ...` in `badslam.log`).
Without `--frontend_poses` the program behaves as upstream.

File format, one line per frame (`#` starts a comment):

```
frame_index status tx ty tz qx qy qz qw inliers      pose = previous_frame_T_frame
```

status 2: metric; 1: rotation and direction from the essential matrix, length
carried over from the last metric pose; 0: no pose (motion model is used).

### Python (`kosha/`)

| File | Content |
|---|---|
| `run_badslam.py` | entry point: prepare, run `badslam`, evaluate |
| `kosha_badslam/frontend.py` | DISK + LightGlue + MAGSAC++ relative pose, scale from stereo depth |
| `kosha_badslam/depth.py` | depth image of cam0 from the SGBM disparity |
| `kosha_badslam/convert.py` | ASL folder -> BAD SLAM dataset (`rgb/`, `depth/`, `associated.txt`, `calibration.txt`, `frontend_poses.txt`); incremental |
| `kosha_badslam/calibration.py` | LaMAria pinhole calibration (or a Basalt calibration JSON) -> pinhole stereo rig |
| `kosha_badslam/stereo.py`, `dataset.py`, `evaluation.py`, `plotting.py` | from Basalt-VIO-Kosha (`kosha_vio/`), unchanged apart from the plot being cut out of `visualization.py` |
| `scripts/setup_pod.sh` | environment, dependencies, build |
| `scripts/run_benchmark.sh` | smoke test, 1000-frame test, full run |
| `scripts/summarize.py` | metrics table of a run |

The front end per pair of consecutive cam0 images:

1. DISK (weights `depth`, up to 2048 keypoints), LightGlue matches.
2. MAGSAC++ essential matrix on calibrated coordinates (1.5 px): inliers,
   rotation, translation direction.
3. Every inlier with a stereo depth in either image gives one value for the
   length of the translation; the median is accepted if at least 6 points and
   half of them reproject within 3 px.

The calibration is the one Basalt-VIO-Kosha uses: `calibration.json` in the
sequence folder (the LaMAria pinhole calibration of the undistorted ASL
images), read with the same conventions (`T_b_s` = `T_imu_cam`, quaternion
order xyzw).

## Setup on the pod

```bash
git clone -b badslam-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git /root/Benchmark-VIO
bash /root/Benchmark-VIO/badslam/kosha/scripts/setup_pod.sh
```

The script creates the Python environment `/root/Benchmark-VIO/badslam/.venv`
(upgrades pip, installs `requirements.txt`), installs the system packages,
builds OpenCV 3.4, DLib, OpenGV and g2o (the versions of BAD SLAM's
Dockerfile) into `/workspace/prateeth/benchmark-vio-build/badslam`, and builds
`badslam/build/applications/badslam/badslam`. It needs the CUDA toolkit
(`nvcc`). Steps that are done are skipped on a second call; the log is
`badslam/setup.log`.

RunPod wipes `/root` on a pod restart: clone and run the script again (the
C++ dependencies under `/workspace` are reused, BAD SLAM itself is rebuilt).

## Run

```bash
source /root/Benchmark-VIO/badslam/.venv/bin/activate
cd /root/Benchmark-VIO/badslam/kosha

bash scripts/run_benchmark.sh smoke      # 200 frames of R_01_easy, checks every stage
bash scripts/run_benchmark.sh small      # 1000 frames of R_01_easy, compared with GT
bash scripts/run_benchmark.sh full       # R_01_easy R_02_easy R_03_easy, complete, compared with GT
bash scripts/run_benchmark.sh all        # the three in a row, stops at the first failure

BASELINE=1 bash scripts/run_benchmark.sh small    # also BAD SLAM without the front end
python run_badslam.py R_01_easy --max-frames 400  # one run by hand
python run_badslam.py -h                          # all options
```

Defaults: `--data-root /workspace/prateeth/lamaria/data/training` (the folders
Basalt-VIO-Kosha reads: `<tag>/{cam0,cam1,calibration.json,gt/pose_gt.txt}`),
`--output-root /workspace/prateeth/lamaria/benchmark-vio-out/badslam`.

| Option | Meaning |
|---|---|
| `--max-frames N` | first N frames |
| `--frontend disk\|none` | learned front end, or BAD SLAM's constant motion model only |
| `--frontend-mode prior\|replace` | see above |
| `--max-depth`, `--depth-scaling` | stereo depth kept (15 m) and its 16-bit encoding (1000 per meter) |
| `--ba sequential\|parallel` | offline and repeatable (default), or real time at the sequence's frame rate |
| `--keyframe-interval N` | BAD SLAM keyframe every N frames (10) |
| `--loop-detection` | BAD SLAM's loop closing; needs the DLoopDetector resource files next to the executable (BAD SLAM README, "Initial setup"). Off by default |
| `--badslam-args="..."` | further `badslam` options, e.g. `--badslam-args="--final_ba_iterations 10"` |
| `--align se3\|sim3`, `--gt-sensor auto\|cam0\|imu` | evaluation, as in Basalt-VIO-Kosha |
| `--prepare-only` | stop after the depth images and front-end poses |

## Outputs (`<output-root>/<tag>/<run-name>/`)

| File | Content |
|---|---|
| `metrics.csv` | ATE, APE rotation, RTE, RRE with rmse, mean, median, std, min, max (same file as Basalt-VIO-Kosha) |
| `trajectory_plot.png` | estimate vs ground truth: x-z, y-z, x-y and 3D |
| `estimate.txt` | `timestamp[ns] tx ty tz qx qy qz qw`, world from IMU |
| `trajectory_tum.txt` | same poses, timestamps in seconds |
| `badslam_poses.txt` | poses as BAD SLAM wrote them (world from cam0) |
| `reconstruction.ply` | surfel map |
| `frames.csv`, `frontend_summary.json` | per frame: fraction of pixels with depth, median depth, front-end status, matches, inliers, points used for the scale |
| `badslam.log`, `badslam_timings.txt`, `run.log`, `run_config.json` | logs and the options of the run |

The converted dataset is kept in `<output-root>/<tag>/_dataset_<frontend>/`
and extended by later runs with more frames.

The evaluation is the code of Basalt-VIO-Kosha (`evaluation.py`): the estimate
is interpolated at the ground-truth timestamps, aligned rigidly (`se3`, no
scale) and compared; the ground-truth sensor (IMU or cam0) is detected from
the rotation error. With `se3` the run also prints the scale a similarity
alignment would choose: 1.0 means the stereo depth gives the right scale.

## Notes

- The sequential mode runs bundle adjustment over all keyframes after every
  keyframe, so the time per keyframe grows with the sequence. If a full
  sequence is too slow, use `--ba parallel` or a larger `--keyframe-interval`.
- The thresholds of the front end and the depth range are first guesses.
- BAD SLAM keeps all keyframes on the GPU and merges keyframes when memory
  runs low (`--min_free_gpu_memory_mb`).

## License

BAD SLAM and libvis are BSD 3-Clause (see `../LICENSE` and the third-party
licenses in the tree). The files in `kosha/` are MIT, as Basalt-VIO-Kosha.
DISK and LightGlue are used through kornia; their weights are downloaded at
first use and carry their own licenses.
