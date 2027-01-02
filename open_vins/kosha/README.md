# OpenVINS baseline

[OpenVINS](https://github.com/rpng/open_vins) (upstream `6948812`), unmodified, as the baseline of the
benchmark: its own KLT tracker, initializer and MSCKF. No file of `ov_core`, `ov_init` or `ov_msckf` is changed.
What is added is in this folder: a ROS-free build with a serial runner that reads image files instead of a ROS
bag, the configuration written from the sequence's calibration, and the outputs of the benchmark.

**Status: written on a machine without a compiler. Nothing here has been built or run; the Python and shell
files were parse-checked, the C++ was only read.** The smoke test is the first real test.

## Commands on the pod

```bash
mkdir -p /root/openvins
git clone -b openvins-baseline https://github.com/Prateeth8/Benchmark-VIO.git /root/openvins/Benchmark-VIO
bash /root/openvins/Benchmark-VIO/open_vins/kosha/scripts/setup_pod.sh   # packages, python3 venv, pip, build

source /root/openvins/venv/bin/activate
cd /root/openvins/Benchmark-VIO/open_vins/kosha
bash scripts/run_benchmark.sh smoke                          # 400 frames of LaMAria R_01_easy
RUN_NAME=baseline1 bash scripts/run_benchmark.sh lamaria     # R_01_easy and R_03_easy, complete
```

One sequence by hand: `python run_openvins.py R_01_easy --max-frames 1000`. If something fails, send
`open_vins/setup.log`, or `<result folder>/logs/lamaria_baseline.log` and
`<result folder>/lamaria/<sequence>/baseline/openvins.log`.

## Outputs

`/workspace/prateeth/benchmark-vio-out/openvins/<run-name>/` holds `summary.md`, `summary.csv`, `logs/` and per
sequence `lamaria/<sequence>/baseline/`, with the files of `openvio/kosha`:

| File | Content |
|---|---|
| `metrics.csv` | ATE [m], APE rotation [deg], RTE [m], RRE [deg]: rmse, mean, median, std, min, max. The evaluation of Basalt-VIO-Kosha (`evaluation.py`, unchanged). |
| `imu_report.csv`, `imu_bias_plot.png` | Gyroscope and accelerometer bias over the run, and what OpenVINS corrected online: camera-IMU time offset, rotation and translation of the camera-IMU extrinsics of cam0. |
| `trajectory_plot.png` | Estimate against ground truth in x-z, y-z, x-y and 3D. |
| `reconstruction.ply` | The features OpenVINS triangulated for its active tracks, and its SLAM features, each at its last estimate, with the cam0 image intensity as color. |
| `latency.csv` | Milliseconds per frame and share of image loading and of OpenVINS's own stage times (tracking, propagation, MSCKF update, SLAM update, SLAM delayed initialization, re-triangulation and marginalization), and the CPU cores in use. |

Also `config/` (the OpenVINS configuration of the run), `openvins.log`, `frames.csv` (state per image),
`timing.txt` (OpenVINS's timing file), `estimate.txt`, `trajectory_tum.txt`, `run_info.json`.

## How OpenVINS is run

- **Build.** `cpp/CMakeLists.txt` compiles the OpenVINS sources with the file lists its own
  `ov_msckf/cmake/ROS1.cmake` uses when ROS is not found, without the aruco tracker.
- **Runner.** `cpp/kosha_serial_msckf.cpp` does what `ros1_serial_msckf.cpp` does through `ROS1Visualizer`: images
  wait in a queue and are processed once an IMU sample is newer than the image time; an image that comes sooner
  than `1 / track_frequency` after the last one is dropped; both cameras of a time go in as one measurement.
- **Configuration.** `kosha_openvins/config.py` takes OpenVINS's `config/tum_vi/estimator_config.yaml` (its
  hand-held configuration with a consumer IMU and 20 Hz images) and changes three entries, each for a property of
  the data and listed at the end of the written file:

  | Key | Value | Why |
  |---|---|---|
  | `use_stereo` | `false` | The two Aria cameras point 75 degrees apart and their images differ in size (758 x 572 and 757 x 569), so there is no stereo KLT between them. Both cameras are still used, each tracked on its own. |
  | `use_mask` | `false` | The template's masks are for the TUM-VI fisheye images. |
  | `gravity_mag` | `9.81` | The template has the value of the TUM-VI site. |

- **Start of the filter.** By default (`--init openvins`) OpenVINS's own initializer starts the filter, with its
  dynamic method switched on (`init_dyn_use: true`, `init_window_time: 2.0`); on R_01_easy it succeeds at image 35.
  `--init standstill` is for a recording on which it does not succeed: the runner starts the filter 0.5 s after the
  first image with zero velocity, zero biases and the attitude from the mean accelerometer reading of that half
  second, through OpenVINS's `VioManager::initialize_with_gt`, and sets `init_max_features` to `num_pts` (only
  OpenVINS's own initializer raises the tracker's feature count after the start).

  The Kalibr files are written from `calibration.json`: undistorted pinhole cameras, `T_imu_cam` from `T_b_s`
  (the body frame is the right IMU). The IMU noise is the one OpenVINS ships with that configuration
  (`--imu-noise`). Nothing was tuned on LaMAria. `--ov-set KEY=VALUE` changes any estimator key; `--cameras 1`
  runs monocular.

`ov_data` of upstream (377 MB of ground-truth and simulation trajectories of other datasets) is not in this
repository; the estimator does not read it.

## EuRoC machine hall

```bash
bash scripts/run_benchmark.sh euroc                             # MH_01_easy ... MH_05_difficult
SEQUENCES="MH_01_easy" bash scripts/run_benchmark.sh euroc      # one sequence
```

A sequence is unpacked from `$EUROC_ZIPS/machine_hall.zip` (default `/workspace/prateeth/Euroc-Mav-Hall`) when a
run needs it, into `$DATA_CACHE/euroc/<sequence>` (default `/root/openvins/data`, the pod's local disk), and reused
afterwards. It runs with the configuration OpenVINS ships for EuRoC (`config/euroc_mav`: stereo KLT, its static
initializer, its calibration), unchanged except for the timing file of the run. The ground truth is
`mav0/state_groundtruth_estimate0/data.csv` (pose of the IMU frame). The outputs are the same files, under
`<run-name>/euroc/<sequence>/baseline/`.

## TUM-VI (corridor and room sequences)

```bash
bash scripts/run_benchmark.sh tumvi                             # every corridor<i> / room<i> bag that is there
SEQUENCES="corridor1" bash scripts/run_benchmark.sh tumvi       # one sequence
```

`$TUMVI_BAGS/dataset-<sequence>_512_16.bag` (default `/workspace/prateeth/tum-vi-v1-data`) is read with the
`rosbags` package (no ROS) when a run needs it, into `$DATA_CACHE/tumvi/<sequence>`, and reused afterwards. It runs
with the configuration OpenVINS ships for TUM-VI (`config/tum_vi`: fisheye cameras, stereo KLT, masks, its static
initializer), unchanged except for the timing file of the run. The ground truth is the motion-capture topic of the
bag; a room sequence has it throughout, but it exists only at the start and the end of a corridor sequence, where the device is in the motion-capture
room, so the errors are over those parts (after one alignment of the whole trajectory). Its poses are those of the
motion-capture marker, which is rotated against the IMU by a fixed rotation (about 84 degrees): that rotation is
estimated from the data and removed before the rotation errors are computed (`--gt-sensor marker`, the default
for TUM-VI). The lever arm between marker and IMU is not removed.

## DISK + LightGlue front end (`--frontend disk`)

```bash
FRONTEND=disk bash scripts/run_benchmark.sh smoke                        # 400 frames of R_01_easy
FRONTEND=disk RUN_NAME=disk1 bash scripts/run_benchmark.sh lamaria       # R_01_easy and R_03_easy
FRONTEND=disk_magsac RUN_NAME=custom2 bash scripts/run_benchmark.sh lamaria   # + MAGSAC++ (custom2)
```

`FRONTEND=disk_magsac` (custom2) is the same front end with the MAGSAC++ check of Basalt-VIO-Kosha switched on: in
every frame an essential matrix is fitted to the LightGlue matches and the optical-flow tracks of that camera
together (OpenCV `USAC_MAGSAC`, 1.5 px, relaxed on sudden motion) and the tracks that do not fit it end. Results go
to `<sequence>/disk_magsac/`.

`FRONTEND=disk_ransac` (custom3) is that check with plain RANSAC (OpenCV `cv2.RANSAC`) in place of MAGSAC++: the same
essential-matrix model, threshold, confidence and iteration limit. Results go to `<sequence>/disk_ransac/`.

`FRONTEND=eloftr` replaces DISK + LightGlue by Efficient LoFTR from Hugging Face transformers
(`zju-community/efficientloftr`; `kosha_openvins/eloftr_hf.py`, `frontend_loftr.py`, as in Basalt-VIO-Kosha). It is
detector-free: the matches between the previous and the current image move every track (median displacement of the
matches around it), optical flow started from that position gives the sub-pixel position, tracks without matches
around them are followed by plain optical flow for up to 10 frames, and new tracks start on the strongest corner of
every empty 40 px cell. No outlier rejection. At start-up the matcher is checked on a shifted copy of the first
image (`matcher: ...` in the log). Results go to `<sequence>/eloftr/`.

```bash```

The tracker is the only part that changes. The front end of Basalt-VIO-Kosha (`kosha_openvins/frontend.py`: DISK
keypoints and LightGlue matching from kornia, new tracks on a 40 px grid, tracks LightGlue does not match
followed by KLT optical flow; its MAGSAC++ outlier rejection is off, `EXTRA="--magsac"` switches it on) first finds the tracks of every image on the GPU and writes them to
`tracks/<image>.bin` (on the pod's local disk, `$TRACKS_SCRATCH`, default `/root/openvins/scratch`: one file per
image is slow on the network volume of the results). `kosha_serial_msckf` then gives those points to OpenVINS as the feature observations of each
image: a small tracker class in the runner (`TrackExternal`) takes the place of `VioManager`'s KLT tracker and writes
into the same feature database, so the initializer, the MSCKF and SLAM updates and the configuration are the ones
of the baseline. No OpenVINS source file is changed. As in the baseline, each camera is tracked on its own.

On EuRoC (`FRONTEND=disk bash scripts/run_benchmark.sh euroc`) the cameras are read from OpenVINS's
`config/euroc_mav/kalibr_imucam_chain.yaml` (pinhole + radtan) and, as that configuration has `use_stereo: true`,
the front end runs in stereo: cam0 is tracked and its tracks are matched into cam1 with LightGlue and checked
against the epipolar geometry of the rig, so a matched track is observed in both cameras under one id, which is
what OpenVINS's stereo KLT produces.

On TUM-VI (`FRONTEND=disk bash scripts/run_benchmark.sh tumvi`) it is the same stereo mode with the fisheye
(equidistant) cameras of `config/tum_vi/kalibr_imucam_chain.yaml`. That configuration has `use_mask: true`; as in
the KLT tracker, a point on the masked part of an image (outside the fisheye circle) is not used.

Speed: the two cameras of a stereo rig go through DISK in one pass and LightGlue runs in half precision on the GPU
(`EXTRA="--fp32-matcher"`: single precision, as the LaMAria and EuRoC runs before this change). The progress line
prints the time per frame of every stage. `JOBS=4` runs four sequences at a time, each with its own log
(`logs/<dataset>_disk_<sequence>.log`); the latency and utilization numbers of such a run are of a shared machine.

## Kosha recordings (`--dataset kosha`, branch `kosha-version-c1`)

```bash
FRONTEND=disk RUN_NAME=kosha_disk_test EXTRA="--max-frames 600" bash scripts/run_benchmark.sh kosha   # 20 s
FRONTEND=disk RUN_NAME=kosha_disk1 bash scripts/run_benchmark.sh kosha                               # segment seg0
FRONTEND=klt  RUN_NAME=kosha_klt1  bash scripts/run_benchmark.sh kosha                               # OpenVINS's KLT
SEQUENCES="seg1 seg2" FRONTEND=disk RUN_NAME=kosha_disk1 bash scripts/run_benchmark.sh kosha         # other segments
```

A session is `$KOSHA_ROOT/<session>/{video,spans,vio}` (default `/workspace/prateeth/kosha-v1-data`, the first
session there, or `KOSHA_SESSION=<id>`). `kosha_openvins/kosha.py` reads it directly: `video/left.mp4` and
`right.mp4` are the rectified stereo pair (1920 x 1200, 30 fps), decoded with ffmpeg to grayscale images of
`KOSHA_WIDTH` (default 720 x 450, the size the existing VIO ran at) with the timestamps of `frame_ts.json`; the IMU
is `imu.json.gz` (gyroscope converted from deg/s). The cameras are pinhole without distortion (`calib.json` left/right
`K`, `P`, scaled), the IMU noise is the one of `calib.json`, the camera-IMU transform is `rectify_source.T_cam0_imu`
turned by the rectification `left.R`, and the time offset starts at `imu_sync.json` `imu_time_offset_ms`; OpenVINS
refines extrinsics and time offset online, as in every run here.

A sequence is one segment of the existing VIO (`seg0`, ... from `spans/covered.json`), starting `KOSHA_LEAD_S`
(default 5) seconds before it so the filter can initialize. The configuration is `config/tum_vi` with
`use_stereo: true`, no mask, `track_frequency: 31` (all 30 Hz images). With `FRONTEND=disk` the front end runs in
stereo as on EuRoC and TUM-VI.

The metrics and the trajectory plot compare with `/vio/pose` of `vio/0000.mcap`, the trajectory of the existing VIO
(OpenVINS with KLT) in that segment. That is another estimate, not a ground truth: the numbers say how far the two
runs are apart, not which one is right. Besides the usual files, `performance.csv` has frames per second, CPU cores
in use and GPU utilization of the front end and of OpenVINS.

Results go to `<run-name>/<dataset>/<sequence>/disk/`, with the same files plus `tracks.json` and
`frame_stats.csv`; `latency.csv` has the front-end stages (with GPU utilization) and OpenVINS's stages.

## Monado SLAM datasets (`--dataset monado`)

Valve Index sequences of `collabora/monado-slam-datasets` (Hugging Face), downloaded to
`/workspace/prateeth/monado-slam-datasets` (`MONADO_ROOT`): fisheye stereo 960 x 960 at 54 Hz, IMU at 1000 Hz,
ground truth from the lighthouse tracking (pose of the IMU, on the IMU clock).

```bash
FRONTEND=disk SEQUENCES="MIO08" RUN_NAME=monado_disk_test bash scripts/run_benchmark.sh monado   # one sequence, 28 s
FRONTEND=disk RUN_NAME=monado_disk1 bash scripts/run_benchmark.sh monado                         # MIO08, MIO07, MIO02
FRONTEND=disk SEQUENCES="MIO01 MIO02 MIO05" RUN_NAME=monado_disk2 bash scripts/run_benchmark.sh monado
RUN_NAME=monado_base1 bash scripts/run_benchmark.sh monado                                       # OpenVINS's KLT tracker
```

* A sequence is the stem of its zip or the code in front (`MIO09`). It is unpacked once to
  `$DATA_CACHE/monado/<sequence>/mav0` (default `/root/openvins/data`; a long sequence is several GB).
* Calibration: `extras/calibration.json` of the dataset (two kb4 cameras) written as a Kalibr file with the
  equidistant model; estimator settings of `config/tum_vi` with `use_stereo true`, `use_mask false`,
  `gravity_mag 9.81`, `track_frequency 55`, `init_dyn_mle_max_time 1.0`, `init_dyn_mle_max_iter 200` (`kosha_openvins/monado.py`). IMU noise: `--imu-noise openvins`
  (default) or `datasheet` (the values of the calibration file).
* Not run: the calibration recordings (`MIC*`) and `MIPB08`, which is an archive split into parts.
