# OKVIS with the Kosha front end (DISK + LightGlue + MAGSAC++)

[OKVIS](https://github.com/ethz-asl/okvis) (upstream `f0c9ba4`) keeps its
keyframe-based visual-inertial optimisation. Its BRISK detection and
descriptor matching are replaced by the first front end of
[Basalt-VIO-Kosha](https://github.com/Prateeth8/Basalt-VIO-Kosha): DISK
keypoints, LightGlue matching (both from kornia) and MAGSAC++ verification.

**Status: written on a machine without a compiler or GPU. Nothing here has
been built or run yet.** The Python parts that need neither (calibration to
OKVIS configuration, tracks file, evaluation, the runner's flow) were checked
with a stand-in for the OKVIS program. Expect the first `setup_pod.sh` run to
need fixes; `okvis/setup.log` has what is needed to make them.

```
cam0, cam1 ─> DISK ─> LightGlue ─> MAGSAC++ ─> tracks.bin ──┐   stage 1, Python, GPU
              (keypoints) (matches)  (essential   track id   │   kosha_okvis/frontend.py
                                      matrix)     -> pixel   │
                                                             ▼
IMU ───────────────────────────────────────────> okvis_app_kosha   stage 2, C++, CPU
                                                 association by track id,
                                                 triangulation, 3D-2D RANSAC,
                                                 keyframe window optimisation
                                                             │
                                          states.csv ────────▼
                                          evaluation vs ground truth   stage 3, Python
```

## Run on the pod

```bash
git clone -b okvis-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git /root/Benchmark-VIO
bash /root/Benchmark-VIO/okvis/kosha/scripts/setup_pod.sh
```

`setup_pod.sh` installs the system packages, creates the Python environment
`okvis/.venv` (pip upgraded, `requirements.txt` installed), and builds OKVIS.
The build tree goes to `/workspace/prateeth/benchmark-vio-build/okvis` so that
it survives a pod restart; the program is copied to
`okvis/build/okvis_app_kosha`. If `/root/Benchmark-VIO` already holds another
branch, use `git -C /root/Benchmark-VIO fetch origin && git -C
/root/Benchmark-VIO checkout okvis-disk-lightglue` instead of the clone.

```bash
source /root/Benchmark-VIO/okvis/.venv/bin/activate
cd /root/Benchmark-VIO/okvis/kosha
bash scripts/run_benchmark.sh smoke     # simple test: 200 frames of R_01_easy, checks every stage
bash scripts/run_benchmark.sh small     # 1000 frames of R_01_easy, compared with GT
bash scripts/run_benchmark.sh full      # R_01_easy, R_02_easy, R_03_easy complete, compared with GT
```

Input is read from `/workspace/prateeth/lamaria/data/training/<tag>/`
(`cam0`, `cam1`, `imu0`, `calibration.json`, `gt/pose_gt.txt`), the layout
Basalt-VIO-Kosha uses. Results go to
`/workspace/prateeth/lamaria/benchmark-vio-out/okvis/<tag>/<run-name>/`.
`DATA_ROOT`, `OUTPUT_ROOT` and `RUN_NAME` change that. One sequence by hand:

```bash
python run_okvis.py R_01_easy --max-frames 1000
python run_okvis.py R_01_easy --imu-noise okvis --num-keyframes 7
```

The tracks of stage 1 are stored in `<output-root>/<tag>/_tracks/` and reused
by every later run with the same front-end options, so trying OKVIS settings
does not repeat the GPU stage.

### Outputs of a run

| File | Content |
|---|---|
| `estimate.txt` | `timestamp[ns] tx ty tz qx qy qz qw`, IMU in the world frame (LaMAria format) |
| `trajectory_tum.txt` | the same poses, timestamps in seconds |
| `states.csv` | pose, velocity, gyroscope and accelerometer biases per frame |
| `metrics.csv` | ATE, APE rotation, RTE, RRE with rmse / mean / median / std / min / max |
| `trajectory_plot.png` | x-z, y-z, x-y and 3D views, estimate against ground truth |
| `frames.csv`, `frontend_summary.json` | front-end counts per frame and their medians |
| `okvis_config.yaml`, `okvis.log`, `run_config.json`, `run.log` | what ran and what it printed |

The evaluation is the code of Basalt-VIO-Kosha (`kosha_okvis/evaluation.py`):
the estimate is interpolated at the ground-truth timestamps and aligned
rigidly (`--align se3`; a `sim3` alignment is printed as a scale check). The
sensor the ground truth refers to (IMU or cam0) is detected from the
orientation error.

## How the tracks enter OKVIS

The front end gives every landmark one track id over cameras and frames.
`okvis_app_kosha` passes the tracks of a frame to OKVIS as keypoints whose
`cv::KeyPoint::class_id` is the track id. No image is read in C++.

| File | Change |
|---|---|
| `okvis_frontend/src/Frontend.cpp`, `Frontend.hpp` | `detectAndDescribe()` accepts delivered keypoints. Every call to the descriptor matcher goes through `Frontend::match()`, which associates by track id when the keypoints were delivered. |
| `okvis_frontend/.../VioKeyframeWindowMatchingAlgorithm.*` | `matchByTrackId()`: pairs the keypoints of two frames that carry the same id and hands each pair to the existing `setBestMatch()`. |
| `okvis_multisensor_processing/src/ThreadedKFVio.cpp` | passes delivered keypoints on to the front end |
| `okvis_apps/src/okvis_app_kosha.cpp` | new program: tracks + IMU in, one state per frame out; no display |
| `CMakeLists.txt` | `OKVIS_USE_BRISK=OFF` builds without BRISK; OpenCV 4 include path; same Eigen for ceres and OpenGV; `okvis_app_kosha` |
| `VioVisualizer.*`, `okvis_app_synchronous.cpp` | OpenCV 4 header and constant names |

What stays as in upstream OKVIS, now fed by track pairs: matching against the
most recent keyframes, the last frame and between the two cameras;
triangulation and landmark initialisation (`ProbabilisticStereoTriangulator`);
the 3D-2D RANSAC (OpenGV) that removes outliers; the 2D-2D RANSAC that decides
initialisation; the keyframe decision by overlap; the optimisation and
marginalisation.

Decisions made for the track input:

- **MAGSAC++ runs in the front end**, on the matches between consecutive cam0
  images (essential matrix, 1.5 px). OKVIS's own 3D-2D RANSAC stays in
  addition, because it tests against the landmarks, which the front end does
  not know.
- **No projection gate on a known track.** Upstream accepts a 3D-2D match only
  if the keypoint lies near the projection predicted from the IMU. A track's
  identity is known, so that gate is skipped; `--gate` turns it back on.
- **A keypoint that RANSAC rejects stays rejected for that frame.** Without
  this a later matching step of the same frame would add it again.
- **Keyframes before initialisation.** Upstream adds no keyframe until the
  2D-2D RANSAC has found translation. A track that ended cannot be matched
  again, so a new keyframe is made when fewer than 30 tracks are shared with
  the keyframes.
- **Keypoint noise.** OKVIS reads the measurement noise from the keypoint
  size. The tracks file sets it to 1 px (`--keypoint-sigma`), the value
  Basalt-VIO-Kosha uses for learned keypoints.
- Upstream's 2D-2D RANSAC resets the keypoint at the index of the
  correspondence instead of the keypoint of the correspondence. External
  tracks use the right index; the BRISK path is left as it is.

## Front end

`kosha_okvis/frontend.py` is `kosha_vio/frontend.py` of Basalt-VIO-Kosha
(`--frontend disk`) without dense stereo and loop candidates:

1. DISK detects up to 1024 keypoints per image.
2. LightGlue matches the active tracks of the previous cam0 image to the
   current detections.
3. Tracks LightGlue does not match are followed with optical flow for up to
   10 frames (`--no-klt` turns this off; it is what Basalt-VIO-Kosha added in
   its version 3, because a track otherwise lives for about six frames).
4. MAGSAC++ fits an essential matrix to matches and flow tracks together and
   keeps the inliers.
5. New tracks start on the best detection of every 40 px cell without a track.
6. LightGlue matches the cam0 tracks to cam1; a match must satisfy the
   epipolar geometry of the rig. The cam1 keypoint carries the cam0 track id.

Not taken over: image preprocessing (CLAHE, bilateral filter, unsharp mask),
dense stereo (SGBM), MixVPR keyframes and loop candidates.

## Calibration

`kosha_okvis/calibration.py` reads the LaMAria pinhole calibration (or a
Basalt calibration JSON) exactly as Basalt-VIO-Kosha does and writes
`okvis_config.yaml`:

- cameras: `T_SC` = `T_imu_cam`, pinhole, zero radial-tangential distortion
  (the ASL images are undistorted); cam0 758 x 572, cam1 757 x 569;
- IMU noise `--imu-noise tuned` (default): the model Basalt-VIO-Kosha runs
  with. `okvis` uses the values of OKVIS's own configuration files,
  `datasheet` the densities of the calibration file;
- IMU saturation 8.7 rad/s and 39 m/s^2. This is an assumption about the
  1 kHz Aria IMU (500 deg/s, 4 g); OKVIS only down-weights samples beyond it;
- window: 5 keyframes + 3 most recent frames, 10 iterations per frame, every
  frame processed completely (OKVIS's blocking mode).

## Limits

- No BRISK baseline in this build. A comparison with unmodified OKVIS needs
  `OKVIS_USE_BRISK=ON`, an image-reading program without display, and BRISK
  2.0.5 built against the pod's OpenCV.
- OKVIS has no loop closure; the result is odometry.
- The two Aria cameras point about 75 degrees apart, so only tracks in the
  shared strip get a cam1 observation.
