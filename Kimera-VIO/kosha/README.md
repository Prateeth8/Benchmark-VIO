# Kimera-VIO with the Kosha front end

[Kimera-VIO](https://github.com/MIT-SPARK/Kimera-VIO) (upstream `ce8c59b7`)
with the first front end of
[Basalt-VIO-Kosha](https://github.com/Prateeth8/Basalt-VIO-Kosha):
**DISK** keypoints and **LightGlue** matching (both through kornia) and
**MAGSAC++** for the geometric estimation, run on the LaMAria sequences
`R_01_easy`, `R_02_easy`, `R_03_easy` and compared with the ground truth.

**Status: written on a machine without a GPU and without a compiler. Nothing
here has been built or run yet.** `scripts/run_benchmark.sh smoke` is the
first real test; it starts with a self test of the geometry and file formats
that needs neither the GPU nor Kimera.

```
cam0, cam1 ─> DISK ─> LightGlue ─────────> MAGSAC++ ──> tracks/<t>.bin      Python, GPU
              keypoints  cam0(t-1) - cam0(t)  essential    id, camera, x, y
                         cam0(t)  - cam1(t)   matrix            │
                                                                ▼
IMU ───────────────────────────────────────────────> Kimera-VIO (C++, unchanged back end)
                                                     reads the tracks instead of
                                                     goodFeaturesToTrack + Lucas-Kanade
                                                     + template stereo matching;
                                                     MAGSAC++ between keyframes;
                                                     IMU preintegration, smart factors,
                                                     fixed-lag smoother (GTSAM)
```

## What replaces what

| Kimera-VIO (stereo front end) | Here |
|---|---|
| `FeatureDetector` (goodFeaturesToTrack + non-maximum suppression) at keyframes | DISK keypoints on every frame; a new track starts in every 40 px cell without one |
| `Tracker::featureTracking` (Lucas-Kanade from the previous frame, IMU rotation as the start) | LightGlue matches the tracks of the previous cam0 image to the DISK keypoints of the current one |
| nothing between frames | MAGSAC++ essential matrix (OpenCV `USAC_MAGSAC`, 1.5 px) on every frame pair removes the wrong matches |
| `StereoMatcher::sparseStereoReconstruction` (template matching along the row of the rectified images) | LightGlue matches the cam0 tracks to the DISK keypoints of cam1; a match is kept if it fits the epipolar geometry of the rig and lies on the same row of the rectified pair |
| `Tracker::geometricOutlierRejection2d2d` between keyframes: OpenGV 5-point / 2-point RANSAC | MAGSAC++ essential matrix (`--mono_ransac_magsac`); Kimera's tracking status, low-disparity test and outlier removal are unchanged |
| stereo 3D-3D check between keyframes (1-point RANSAC with the IMU rotation) | unchanged |
| IMU front end, keyframe selection, back end | unchanged |

The front end runs first, over the whole sequence, and writes one small file
per frame. Kimera then runs on the CPU and reads them. The track ids keep the
association over time, so Kimera needs no image at all (it still loads them).

## Changes to Kimera's source

| File | Change |
|---|---|
| `include/kimera-vio/frontend/ExternalTracks.h`, `src/frontend/ExternalTracks.cpp` (new) | Reads the track file of a frame and fills the frame as detector, tracker and stereo matcher would: keypoints, landmark ids, ages, versors, rectified left/right keypoints, depths, 3D points. Flag `--external_tracks_dir`. |
| `src/frontend/StereoVisionImuFrontend.cpp`, `.h` | Uses `ExternalTracks` in place of those three calls when the flag is set. Without the flag Kimera behaves as before. |
| `src/frontend/Tracker.cpp` | `--mono_ransac_magsac`: relative pose between keyframes from `cv::findEssentialMat(USAC_MAGSAC)` + `cv::recoverPose` on the bearing vectors. Needs OpenCV >= 4.5 (Ubuntu 22.04 has 4.5.4). |
| `src/frontend/CMakeLists.txt`, `include/kimera-vio/frontend/CMakeLists.txt` | the new files |

Two details of `ExternalTracks` follow Kimera's own rules: a landmark is used
for at most `maxFeatureAge` keyframes (the point then continues under a new
landmark id), and a point that the keyframe verification rejects is left out
of that keyframe and continues as a new landmark.

Track file `tracks/<timestamp ns>.bin`: little-endian records of `int32 id,
int32 camera, float32 x, float32 y` (16 bytes). Camera 0 is the left image; a
camera 1 record with the same id is the stereo match.

## The calibration: a virtual rectified pair

The calibration is read as in Basalt-VIO-Kosha: the LaMAria pinhole
`calibration.json` of the sequence (or a Basalt `basalt_calib.json`), with the
IMU as the body frame.

Kimera works on a rectified stereo pair: both cameras look the same way and a
stereo measurement is `(uL, uR, v)`. The two Aria cameras point **75 degrees
apart** and share a strip of about 24 x 100 degrees. Rectifying their images
the way Kimera does for EuRoC would keep almost nothing of them.

So no image is rectified. The front end works on the original images, and only
its keypoints are moved: a pixel of a pinhole camera is a ray, and a rotation
of the camera maps it to a pixel of the rotated camera without knowing the
depth. `kosha_kimera/virtual_rig.py` defines two virtual pinhole cameras with
the optical centres of cam0 and cam1, a common orientation (x along the
baseline, z the mean viewing direction made perpendicular to it) and the same
intrinsics, and writes them as Kimera's `LeftCameraParams.yaml` /
`RightCameraParams.yaml`. That pair is already rectified, so Kimera's stereo
geometry holds exactly. Every cam0 keypoint is a monocular measurement; the
ones cam1 also sees are stereo measurements.

Consequences you should know before reading the results:

- The virtual axis is 38 degrees away from the axis of cam0. Towards 90
  degrees from the virtual axis one cam0 pixel becomes many virtual pixels
  (by 1 / cos^2 of the angle; 4.5 at 62 degrees), while Kimera weights all
  pixels alike. Keypoints further than `--max-angle-deg` (62) are therefore
  not used: about the outer 30 % of the cam0 image on the side away from cam1.
  The run prints the exact share (`virtual rig (stereo): ...`).
- Stereo matches exist only in the shared strip. With a 14 cm baseline and a
  focal length of 242 px, a depth of 10 m is a disparity of 3.3 px; matches
  beyond `maxPointDist` (10 m) are used as monocular measurements.
- `--rig mono` is the alternative: cam0 as it is, the whole image, no stereo
  matches. Kimera then runs as a monocular-inertial system (its stereo code
  path, with no right measurement on any landmark).

Which of the two is better on LaMAria is an open question; `small` runs of
both answer it:

```bash
bash scripts/run_benchmark.sh small
bash scripts/run_benchmark.sh small -- --rig mono
```

## Setup (RunPod GPU pod, as root)

```bash
git clone -b kimera-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git /root/Benchmark-VIO
bash /root/Benchmark-VIO/Kimera-VIO/kosha/scripts/setup_pod.sh
```

The script installs the system packages, creates the Python environment
`/root/Benchmark-VIO/Kimera-VIO/.venv` (pip upgraded, `requirements.txt`
installed), builds GTSAM 4.2, OpenGV, DBoW2 and Kimera-RPGO with the options
of Kimera's own Dockerfile, and builds `Kimera-VIO/build/stereoVIOEuroc`. It
ends with `Kimera-VIO OK`. The dependencies go to
`/workspace/prateeth/benchmark-vio-build/kimera` so that they survive a pod
restart (`/root` and the system packages do not: run the script again then).
The full log is `Kimera-VIO/setup.log`; a second run continues after the last
finished step. The build needs no GPU and takes a while (GTSAM and OpenGV).

## Run

```bash
source /root/Benchmark-VIO/Kimera-VIO/.venv/bin/activate
cd /root/Benchmark-VIO/Kimera-VIO/kosha

bash scripts/run_benchmark.sh smoke     # self test, then 200 frames of R_01_easy, checks every stage
bash scripts/run_benchmark.sh small     # 1000 frames of R_01_easy, compared with GT
bash scripts/run_benchmark.sh full      # R_01_easy, R_02_easy, R_03_easy, compared with GT
bash scripts/run_benchmark.sh all       # the three in a row, stops at the first failure
```

Defaults: `DATA_ROOT=/workspace/prateeth/lamaria/data/training`,
`OUTPUT_ROOT=/workspace/prateeth/lamaria/benchmark-vio-out/kimera`. Options
after `--` go to `run_kimera.py`:

```bash
python scripts/self_test.py                                   # no GPU, no Kimera
python run_kimera.py R_01_easy --max-frames 1000
python run_kimera.py R_01_easy R_02_easy R_03_easy
python run_kimera.py R_01_easy --reuse-tracks <earlier run folder> --backend-set smartNoiseSigma=2.0
python run_kimera.py --dataset-path <dir> --calib <json> --gt <poses> --output <dir>
```

| Option | Meaning |
|---|---|
| `--max-frames N` | only the first N frames |
| `--rig stereo\|mono`, `--max-angle-deg`, `--stereo-row-px` | the virtual pair (above) |
| `--max-detections`, `--grid-size`, `--magsac-px` | DISK keypoints per image, cell size for new tracks, MAGSAC++ threshold |
| `--klt`, `--klt-max-age` | follow tracks LightGlue does not match with optical flow (version 3 of Basalt-VIO-Kosha); off by default |
| `--imu-noise tuned\|datasheet` | IMU noise model: the one of Basalt-VIO-Kosha version 3 (default), or the densities of the calibration file |
| `--imu-intrinsics FILE` | `imu_intrinsics.json` from `check_calibration.py` of Basalt-VIO-Kosha; corrects the raw IMU samples |
| `--init imu\|gt` | first state from the accelerometer (default, assumes a start at rest), or from the ground truth |
| `--kimera-ransac magsac\|opengv\|off` | keyframe verification inside Kimera |
| `--frontend-set`, `--backend-set`, `--imu-set KEY=VALUE` | override an entry of Kimera's YAML files |
| `--backend-type 0\|1`, `--parallel`, `--kimera-args "..."` | Kimera back end, threads, further flags |
| `--reuse-tracks RUN_DIR` | skip the front end, use the tracks of an earlier run |
| `--align se3\|sim3`, `--gt-sensor`, `--gt-max-gap-ms`, `--relative-interval-s` | evaluation |

Kimera's parameters start from its EuRoC set (`params/Euroc`). Changed:
cameras and IMU (from the calibration), `autoInitialize: 1`, `minPointDist:
0.3`, `maxPointDist: 10`, `nominalBaseline`, `parallel_run: 0` (sequential, so
that a run is repeatable). Loop closing, mesher and visualization are off.
Everything else, including the back-end noise values, is the EuRoC setting and
is **not tuned** for LaMAria. The run prints the changed entries and stores
the parameter folder it used.

## Outputs (`<output-root>/<tag>/<run-name>/`)

| File | Content |
|---|---|
| `metrics.csv` | ATE, APE rotation, RTE, RRE with rmse, mean, median, std, min, max |
| `trajectory_plot.png` | estimate vs ground truth: x-z, y-z, x-y and 3D |
| `estimate.txt` | `timestamp[ns] tx ty tz qx qy qz qw`, world from IMU, one row per Kimera keyframe |
| `trajectory_tum.txt` | same poses, timestamps in seconds |
| `states.csv` | pose, velocity, gyroscope and accelerometer bias per keyframe |
| `frames.csv` | per frame: keypoints, LightGlue matches, continued / new tracks, track age, stereo matches (LightGlue, after the epipolar check, used), median stereo depth, milliseconds |
| `frontend_summary.json` | medians of the above, timings, number of keyframes |
| `tracks/` | the track files Kimera read |
| `params/` | Kimera's parameter folder of this run |
| `kimera.log`, `kimera_logs/` | Kimera's console output and its own CSV logs (`traj_vio.csv`, ...) |
| `run_config.json`, `run.log` | command, options, virtual rig; console output |

The evaluation is the one of Basalt-VIO-Kosha (`kosha_vio/evaluation.py`,
copied): the estimate is aligned to the ground truth (SE(3) by default) and
interpolated at the ground-truth timestamps. Two differences in the numbers
to keep in mind when comparing with the Basalt runs: Kimera gives a pose per
keyframe (about every 0.2 s), not per frame, so `--gt-max-gap-ms` defaults to
1000 instead of 200; and the run also prints the scale of a Sim(3) alignment
(`scale check (sim3)`), which shows whether the metric scale is right.

## Not included

- A baseline with Kimera's own front end on LaMAria. Its corner tracker would
  need rectified images, which the Aria pair cannot give (see above).
- Image preprocessing, MixVPR keyframes and dense stereo (SGBM) of the later
  Basalt-VIO-Kosha versions.

## License and attribution

Kimera-VIO is BSD 2-Clause (`../LICENSE.BSD`), Copyright 2017 Massachusetts
Institute of Technology; the files changed or added here carry the same
license. DISK and LightGlue are used through
[kornia](https://github.com/kornia/kornia); their pretrained weights are
downloaded at first use and carry their own licenses. MAGSAC++ is OpenCV's
`USAC_MAGSAC`.
