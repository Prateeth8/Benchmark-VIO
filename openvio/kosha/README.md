# OpenVIO with six front ends

[OpenVIO](https://github.com/93won/openvio) (upstream `997de9b`) run with its
own feature tracker and with five learned front ends in its place, on LaMAria,
TUM-VI, EuRoC MAV and Ego4D.

**Status: written on a machine without a compiler or a GPU. Nothing here has
been built or run, neither locally nor on the pod. The Python and shell files
were parse-checked; the C++ was only read.** The smoke test below is the first
real test and reports per front end what fails.

| | `--frontend` | Front end | Networks from |
|---|---|---|---|
| a | `klt` | OpenVIO's own optical-flow tracker (original baseline) | - |
| b | `disk` | DISK keypoints + LightGlue matching, no outlier rejection | kornia |
| c | `eloftr` | Efficient LoFTR matches, no outlier rejection | Hugging Face `zju-community/efficientloftr`, as in Basalt-VIO-Kosha (optional: [zju3dv/EfficientLoFTR](https://github.com/zju3dv/EfficientLoFTR)) |
| d | `disk_magsac` | DISK + LightGlue + MAGSAC++ | kornia, OpenCV |
| e | `eloftr_oanet` | Efficient LoFTR + OANet | as c, [zjhthu/OANet](https://github.com/zjhthu/OANet) |
| f | `disk_raft` | DISK keypoints tracked by RAFT optical flow | kornia, [princeton-vl/RAFT](https://github.com/princeton-vl/RAFT) |

| `--dataset` | Sequences | Source on the pod | Calibration | Ground truth |
|---|---|---|---|---|
| `lamaria` | `R_01_easy`, `R_03_easy` | `/workspace/prateeth/lamaria/data/training/<tag>` | `calibration.json` of the sequence | `gt/pose_gt.txt` |
| `tumvi` | `corridor1` ... `corridor6` | `/workspace/prateeth/tum-vi-v1-data/dataset-corridor<i>_512_16.bag` | OpenVIO's `config/tum_vi_stereo.yaml` | motion capture topic of the bag (start and end of a corridor sequence only) |
| `euroc` | `MH_01_easy` ... `MH_05_difficult` | `/workspace/prateeth/Euroc-Mav-Hall/machine_hall.zip` | OpenVIO's `config/euroc_stereo.yaml` | `state_groundtruth_estimate0` |
| `euroc_calib` | the calibration sequences that have IMU data | `/workspace/prateeth/Euroc-Mav-Hall/calibration_datasets.zip` | `config/euroc_stereo.yaml` | none |
| `ego4d` | every prepared clip | video + IMU csv you name | `openvio.yaml` you write per clip | none |

## Commands on the pod

```bash
# 1. clone (its own folder: other modules use /root/Benchmark-VIO)
mkdir -p /root/openvio
git clone -b openvio-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git /root/openvio/Benchmark-VIO

# 2. system packages, python3 environment /root/openvio/venv (pip upgraded, requirements installed),
#    OpenVIO build, repositories + weights of Efficient LoFTR / OANet / RAFT, Kalibr sources
bash /root/openvio/Benchmark-VIO/openvio/kosha/scripts/setup_pod.sh

# the same by hand, if you prefer:
#   python3 -m venv /root/openvio/venv && source /root/openvio/venv/bin/activate
#   python -m pip install --upgrade pip
#   python -m pip install -r /root/openvio/Benchmark-VIO/openvio/kosha/requirements.txt
#   (setup_pod.sh then skips the environment and does the packages, the build and the weights)

source /root/openvio/venv/bin/activate
cd /root/openvio/Benchmark-VIO/openvio/kosha

# 3. first test: 400 frames of LaMAria R_01_easy with each of the six front ends
bash scripts/run_benchmark.sh smoke

# 4. the benchmark: every front end on every sequence. There is no data preparation step: a run reads its
#    sequence from the bag / zip the first time (images cached on the local disk) and the other front ends reuse it.
bash scripts/run_benchmark.sh lamaria        # R_01_easy, R_03_easy
bash scripts/run_benchmark.sh tumvi          # corridor1 ... corridor6, from the bags
bash scripts/run_benchmark.sh euroc          # MH_01 ... MH_05, from machine_hall.zip
bash scripts/run_benchmark.sh euroc_calib    # from calibration_datasets.zip (no ground truth)
bash scripts/run_benchmark.sh ego4d          # after the Ego4D steps below
# or all five, one after the other, into one result folder:
RUN_NAME=benchmark1 bash scripts/run_benchmark.sh all
```

One run by hand, and the options of the matrix script:

```bash
python run_openvio.py --dataset tumvi corridor1 --frontend eloftr_oanet
python run_openvio.py --dataset euroc MH_01_easy --frontend disk_raft --max-frames 1000
FRONTENDS="klt disk_magsac" SEQUENCES="corridor1 corridor2" bash scripts/run_benchmark.sh tumvi
EXTRA="--stereo none" bash scripts/run_benchmark.sh euroc
python scripts/summarize.py /workspace/prateeth/benchmark-vio-out/openvio/benchmark1    # tables again
```

If the smoke test or the setup fails, send `openvio/setup.log` or
`<result folder>/logs/lamaria_<frontend>.log`.

## Outputs

Results go to `/workspace/prateeth/benchmark-vio-out/openvio/<run-name>/`
(`OUTPUT_ROOT`): `summary.md` and `summary.csv` for all runs, `logs/`, and per
run `<dataset>/<sequence>/<frontend>/`:

| Asked for | File | Content |
|---|---|---|
| a) errors | `metrics.csv` | ATE [m], APE rotation [deg], RTE [m], RRE [deg]: rmse, mean, median, std, min, max. The evaluation of Basalt-VIO-Kosha (`evaluation.py`, unchanged): estimate interpolated at the ground-truth times, SE(3) alignment, relative errors over 1 s. |
| b) IMU | `imu_report.csv`, `imu_bias_plot.png` | Gyroscope and accelerometer bias OpenVIO estimates (first, last, mean, std, min, max, change), and its online corrections: camera-IMU time offset, rotation and translation of the camera-IMU extrinsics away from the calibration. |
| c) plots | `trajectory_plot.png` | Estimate against ground truth in x-z, y-z, x-y and 3D. Without ground truth: the estimate alone. |
| d) map | `reconstruction.ply` | Last position of every track the estimator triangulated and used, and of its landmarks, with the image intensity at the point as red = green = blue (the cameras are monochrome). World frame of the estimate. |
| e) latency | `latency.csv` | Milliseconds per frame and share of every module: image loading, preprocessing, the stages of the front end, and in OpenVIO tracking, landmark search, initialization, stereo, estimator, other. Per phase: CPU cores in use (mean, max, of those available) and GPU utilization and memory, sampled once a second. |

Also `openvio_config.yaml`, `frames.csv` (estimator state per image),
`frame_stats.csv` (front end per frame), `tracks/`, `openvio.log`,
`trajectory_tum.txt`, `estimate.txt`, `run_info.json`. Every run prints which
part of the sequence the estimate covers: a run that stops early has a small
ATE over a short piece.

## How the front ends feed OpenVIO

```
cam0, cam1 ─> preprocessing ─> front end b-f (Python, GPU) ─> tracks/<image>.bin   id, camera, x, y
IMU, cam0 image ─────────────> vio odometry --tracks_path tracks --map_path ... (OpenVIO estimator, C++)
                                        └─> trajectory, frames.csv, reconstruction.ply ─> evaluation, reports
```

`vio` takes four new flags; without them OpenVIO runs as before (front end a).

| Flag | Meaning |
|---|---|
| `--tracks_path DIR` | The features of every image come from `DIR/<image name>.bin` (little-endian `int32 track id, int32 camera, float32 x, float32 y`; camera 1 is the pixel of the same point in the second camera) instead of the optical flow. |
| `--max_images N` | Process the first N images. |
| `--frames_path FILE` | One CSV line per image with a state. |
| `--map_path FILE` | The PLY map. |

C++ changes: `feature_tracker.{h,cc}` (`SetExternalFeatures`,
`CheckExternalStereo`; `TrackFeatures` and `MatchStereo` untouched),
`visual_inertial_odometry.{h,cc}` (optional tracks, stage times),
`odometry_pipeline.{h,cc}` (track files, map, CSV, summary lines), `vio.cc`
(flags). The frame is filled as the feature tracker fills it, so OpenVIO's
landmark search, initializer and estimator run unchanged on the learned
tracks.

All learned front ends share: preprocessing (CLAHE, bilateral filter, unsharp
mask; `--no-preprocess`), a new track on the best point of every 40 px cell
without one (`--grid-size`), and stereo pixels from rectification + SGBM (b
and d also from LightGlue). They read the camera rig from the run's
`openvio_config.yaml` (`cameras.py`: pinhole with radial-tangential distortion,
equidistant fisheye), so the front end and the estimator use one calibration.

- **b, d** `frontend.py`: the `--frontend disk` of Basalt-VIO-Kosha. Tracks
  LightGlue does not match are followed by optical flow for up to 10 frames
  (`--no-klt`). d fits an essential matrix with MAGSAC++ (1.5 px,
  `--magsac-px`) and drops the outliers; b keeps everything. b and d differ in
  nothing else.
- **c, e** `frontend_loftr.py`: version 4 of Basalt-VIO-Kosha. A track moves by
  the median displacement of the Efficient LoFTR matches around it and is
  refined by optical flow. e lets OANet propose the inliers, fits the
  essential matrix to them and decides with a threshold in pixels (MAGSAC++
  on frames where OANet keeps under half); c keeps everything. Efficient
  LoFTR is used as in Basalt-VIO-Kosha: the Hugging Face port
  (`eloftr_hf.py`, its `eloftr.py` unchanged), whose match positions are
  measured at start-up on a shifted copy of the first frame. `--eloftr-backend
  repo` loads the authors' repository and checkpoint instead
  (`eloftr_repo.py`); that path needed shims for current kornia and for the
  PyTorch Lightning checkpoint and has not run yet.
  `oanet.py` is `core/oan.py` of the OANet repository with two changes it
  needs on current PyTorch (`torch.linalg.eigh` for the removed
  `torch.symeig`, no hard-coded `.cuda()`); it loads the authors' checkpoint.
- **f** `frontend_raft.py` (new): RAFT gives the dense flow in both
  directions; a track moves by the forward flow at its position and is kept
  when the backward flow returns it to within 1 px. New tracks start on DISK
  keypoints. No geometric outlier rejection. RAFT is loaded from the authors'
  repository as its `demo.py` does.

## Datasets

The paths are in `kosha_openvio/datasets.py` (`LAMARIA_ROOT`, `TUMVI_BAGS`,
`EUROC_ZIPS`). TUM-VI and EuRoC sequences are read from the bag / zip by the
run that needs them (`kosha_openvio/prepare.py`). `vio` is C++ and reads PNG
files, so the images are written once per sequence into a cache on the pod's
local disk (`DATA_CACHE`, default `/root/openvio/data`, about 1-2 GB per
sequence) and reused by the other front ends; a run with `--max-frames`
extracts only that many frames. `--refresh-data` extracts again. A conversion
made earlier under `/workspace/prateeth/benchmark-vio-data` is used when it is
complete. The cache is lost with `/root` on a pod restart and is then made
again; `DATA_CACHE=/workspace/...` keeps it, at the write speed of the
network volume.

- **TUM-VI.** The bags are read with the `rosbags` package, no ROS:
  `/cam0/image_raw` and `/cam1/image_raw` become cam0 and cam1 (16-bit images
  are stored as 8-bit, the high byte; PNG files are written by eight threads),
  `/imu0` becomes `imu0`, `/vrpn_client/raw_transform` becomes
  `gt/pose_gt.txt`. The calibrated TUM-VI bags have the motion capture
  in the IMU frame on the IMU clock. If yours are the raw bags, the
  conversion says so (the times do not overlap) and there are no error
  metrics; run again with `TUMVI_MOCAP_OFFSET_NS=<offset from the TUM-VI
  page>` and `--refresh-data`, or use the calibrated bags.
- **EuRoC.** The archives hold one zip per sequence (5 in `machine_hall.zip`,
  3 in `calibration_datasets.zip`); of a sequence only cam0, cam1, imu0 and
  the ground truth are unpacked. `euroc_calib` runs every calibration sequence
  that has `imu0/data.csv` and skips the camera-only ones. They have no ground truth, so those runs give trajectory,
  map, latency and the IMU / online-calibration report, not errors.
- **LaMAria.** Used in place, as before (`calibration.py`,
  `configs/lamaria.yaml`).

### Ego4D

Not runnable yet, for three reasons that code cannot fix:

1. No path was given. `prepare_data.py ego4d --video <uid>.mp4 --imu
   <uid>.csv --name <clip> [--max-seconds 120] [--scale 0.5]` writes
   `$PREPARED_ROOT/ego4d/<clip>/` (grayscale frames with the video's time
   stamps; IMU from the columns `canonical_timestamp_ms, gyro_x..z,
   accl_x..z` of the Ego4D csv). The IMU units are not documented by Ego4D;
   the script assumes rad/s and m/s^2 and warns when the median accelerometer
   norm is not near 9.8.
2. Ego4D has no camera intrinsics, no camera-IMU extrinsics, and states that
   its IMU is uncalibrated. Copy `configs/ego4d_template.yaml` to
   `<clip>/openvio.yaml` and fill in the three marked entries for the camera
   that recorded the clip. With the placeholder values `vio` starts but the
   trajectory means nothing.
3. Ego4D has no ground-truth trajectory, so there are no ATE / RTE / RRE /
   APE-R values for it; the other outputs are written.

### Camera-IMU calibration

`scripts/get_weights.sh` clones [Kalibr](https://github.com/ethz-asl/kalibr)
into `third_party/kalibr`. Kalibr needs ROS (Noetic, Ubuntu 20.04) or its
Docker image, neither of which the pod has, so it is pulled but not built. On
a machine with it, the EuRoC calibration bags give the camera chain and the
camera-IMU extrinsics:

```bash
rosrun kalibr kalibr_calibrate_cameras --bag cam_april.bag --topics /cam0/image_raw /cam1/image_raw \
    --models pinhole-radtan pinhole-radtan --target april_6x6.yaml
rosrun kalibr kalibr_calibrate_imu_camera --bag imu_april.bag --cam camchain.yaml \
    --imu imu_adis16448.yaml --target april_6x6.yaml
```

What does run on the pod: OpenVIO estimates the camera-IMU time offset and
extrinsics online, starting from the configuration, and `imu_report.csv`
lists how far it moved them. On the `euroc_calib` sequences that is a check
of the EuRoC calibration against the calibration data.

## Settings that are guesses until the first runs

- `estimator.pixel_sigma` and `initializer.pixel_sigma` are 1.5 px for the
  learned front ends (`--pixel-sigma`); OpenVIO uses 1.0 for its tracker.
- EuRoC and TUM-VI use OpenVIO's own method settings unchanged. One of them
  matters for the learned front ends: `landmark_tracker.loss_reasons` is 42 for
  EuRoC, which does not search a landmark again after the front end ends its
  track, and 43 for TUM-VI and LaMAria, which does.
- `configs/lamaria.yaml` (TUM-VI values rescaled) was not tuned on LaMAria.
- RAFT runs 12 iterations (`--raft-iters`).

## Layout

```
run_openvio.py             one or more sequences: tracks -> vio -> evaluation and reports
prepare_data.py            Ego4D video + IMU csv -> a clip folder (optional for TUM-VI / EuRoC: fills the cache)
kosha_openvio/
  frontend.py klt.py stereo.py preprocess.py       b, d (from Basalt-VIO-Kosha; MAGSAC++ switch added)
  frontend_loftr.py semidense.py oanet.py          c, e (from Basalt-VIO-Kosha; verifier "none" added)
  eloftr.py eloftr_hf.py eloftr_repo.py            Efficient LoFTR: Hugging Face port (default), authors' repository
  frontend_raft.py                                 f
  cameras.py calibration.py datasets.py            rig of an OpenVIO config, LaMAria calibration, datasets
  prepare.py                                       a sequence from its bag / zip, on demand
  dataset.py evaluation.py plotting.py             reader, metrics, plot (from Basalt-VIO-Kosha)
  reports.py tracks_io.py                          IMU report, latency and utilization; track files
configs/lamaria.yaml  configs/ego4d_template.yaml
scripts/setup_pod.sh       packages, python3 environment, build, weights
scripts/get_weights.sh     repositories and weights (Efficient LoFTR, OANet, RAFT), Kalibr sources
scripts/run_benchmark.sh   smoke / small / <dataset> / all
scripts/summarize.py       summary.md, summary.csv
requirements.txt
```
