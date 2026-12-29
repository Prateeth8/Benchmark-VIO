# LARVIO with a DISK + LightGlue + MAGSAC++ front end

This folder is [LARVIO](https://github.com/PetWorm/LARVIO) (commit `6de2330`)
with a second visual front end. The filter (hybrid MSCKF, initializers, ZUPT,
online calibration) is unchanged. LARVIO's own README follows below.

```
cam0 ─> bilateral filter ─> DISK ─> LightGlue ─> MAGSAC++ ─> tracks.bin ─┐
        (noise adaptive)    (kornia)  (kornia)    (OpenCV)   id -> pixel  │
                                                                         ▼
IMU ───────────────────────────────────────────────> larvio_tracks: LARVIO filter
                                                                         │
                             estimate.txt (world_from_imu) ─> comparison with GT
```

| LARVIO's own front end (`src/image_processor.cpp`) | Here |
|---|---|
| Shi-Tomasi corners, at most 200, 20 px apart | DISK keypoints; a new track only in a 40 px grid cell without one |
| pyramidal optical flow, forward and backward | LightGlue matches between consecutive images |
| ORB descriptor distance, fundamental-matrix RANSAC | essential matrix with MAGSAC++ on calibrated coordinates (1.5 px) |
| feature message at `pub_frequency` | the same message, built from the tracks (`include/larvio/track_feed.h`) |

The front end is the first one of
[Basalt-VIO-Kosha](https://github.com/Prateeth8/Basalt-VIO-Kosha)
(`kosha_vio/frontend.py`) without its stereo part, since LARVIO is monocular.
The calibration handling and the evaluation are taken from there as well.

## What was added or changed

| File | What |
|---|---|
| `learned_frontend/disk_lightglue.py`, `preprocess.py` | the front end |
| `learned_frontend/tracks_io.py` | track file: per image `track id, x, y` in pixels |
| `include/larvio/track_feed.h` | reads the track file; builds LARVIO's feature message (position, velocity, first observation of a new feature) with the publishing rule of `ImageProcessor` |
| `app/larvioTracks.cpp` | `larvio_tracks`: the estimator fed from a track file, no window, writes `estimate.txt` and `states.csv` |
| `learned_frontend/lamaria.py`, `config/lamaria_base.yaml` | LARVIO configuration of a run from the sequence's `calibration.json`; filter parameters as in `config/euroc.yaml` |
| `learned_frontend/evaluation.py`, `plotting.py`, `dataset.py` | from Basalt-VIO-Kosha: ATE, rotation error, RTE, RRE, trajectory plot, ASL reader |
| `run_larvio.py`, `scripts/` | front end, estimator and evaluation in one command; pod setup; the three benchmark runs |
| `include/larvio/larvio.h` | four getters (state time, biases, time offset) |
| `src/initial_sfm.cpp` | builds with Ceres 2.1 and later (`Manifold`) as well |
| `CMakeLists.txt` | C++17, the Pangolin viewer is optional, targets `larvio_tracks` and `test_track_feed` |

## LaMAria calibration

Every LaMAria sequence has its own `calibration.json` (pinhole images, so no
distortion). `run_larvio.py` writes `<output>/larvio_config.yaml` from it:

- intrinsics and resolution of cam0;
- `T_cam_imu` = inverse of `cam0.T_b_s` (LARVIO wants IMU frame -> camera
  frame; `tests/test_frontend_io.py` checks the direction against
  `config/euroc.yaml`);
- `imu_rate` from the file, `img_rate` from the image timestamps;
- the IMU noise model stays LARVIO's (`--imu-noise datasheet` takes the
  densities of the calibration file instead).

The filter parameters have not been tuned for LaMAria. `--set KEY=VALUE`
changes one for a run; `noise_feature`, `pub_frequency`, `if_ZUPT_valid` and
the four `noise_*` IMU values are the first to try. DISK keypoints sit on
whole pixels, which matters for the two places where LARVIO compares feature
positions between messages (`zupt_max_feature_dis`, the static initializer).

## Setup on a RunPod pod

```bash
cd /root
git clone -b larvio-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git
cd Benchmark-VIO/LARVIO
bash scripts/setup_runpod.sh
```

The script installs the system packages (Eigen, Boost, SuiteSparse, Ceres,
OpenCV), makes the Python environment `.venv`, upgrades pip, installs
`requirements.txt`, builds `build/larvio_tracks` and runs the tests that need
no data. `/root` and the system packages do not survive a pod restart: clone
and run the script again (a few minutes). Results go to `/workspace`.

## Runs

Data: `/workspace/prateeth/lamaria/data/training/<sequence>/{cam0,imu0,calibration.json,gt/pose_gt.txt}`
(`DATA_ROOT`). Results:
`/workspace/prateeth/lamaria/benchmark-vio-out/larvio/<sequence>/<run name>/`
(`OUTPUT_ROOT`).

```bash
bash scripts/run_benchmark.sh smoke   # simple test: 300 frames of R_01_easy, every stage checked
bash scripts/run_benchmark.sh 1000    # first 1000 frames of R_01_easy, R_02_easy, R_03_easy
bash scripts/run_benchmark.sh full    # the complete sequences
bash scripts/run_benchmark.sh         # all three, one after the other
```

Each of the last two prints a table (and writes `summary_<run name>.csv`) with,
per sequence: ATE, rotation error, RTE and RRE after a rigid alignment, the ATE
and the scale after an alignment with scale, and the share of the ground-truth
poses that have an estimate.

One sequence, with options:

```bash
source .venv/bin/activate
python run_larvio.py R_01_easy --max-frames 1000
python run_larvio.py R_01_easy --set pub_frequency=20 --run-name pub20
# the estimator again on the tracks of an earlier run (no GPU needed)
python run_larvio.py R_01_easy --tracks <earlier run>/tracks.bin --set noise_feature=0.012
```

Outputs of a run: `tracks.bin`, `frame_stats.csv`, `larvio_config.yaml`,
`estimate.txt`, `trajectory_tum.txt`, `states.csv`, `backend.log`,
`metrics.csv`, `metrics_sim3.csv`, `trajectory_plot.png`, `summary.json`.

The evaluation is the one of Basalt-VIO-Kosha: the estimate is interpolated at
the ground-truth timestamps, aligned (rigid by default), and compared (ATE,
rotation part of the APE, RTE and RRE over 1 s). The ground-truth frame (cam0
or IMU) is detected from the orientation error.

---

# LARVIO (upstream README)
LARVIO is short for Lightweight, Accurate and Robust monocular Visual Inertial Odometry, which is based on hybrid EKF VIO. It is featured by augmenting features with long track length into the filter state of MSCKF by 1D IDP to provide accurate positioning results.

The core algorithm of LARVIO depends on `Eigen`, `Boost`, `Suitesparse`, `Ceres` and `OpenCV`, making the algorithm of good portability. 

A single-thread toyish example as well as a ROS nodelet package for LARVIO is provided in this repo.

Notice that Hamilton quaternion is utilized in LARVIO, which is a little bit different from the JPL quaternion used in traditional MSCKF community. The filter formulation is thus derivated from scratch. Please check our [CJA2020](https://www.sciencedirect.com/science/article/pii/S1000936120301722) and [Senors2019](https://www.mdpi.com/1424-8220/19/8/1941/htm) papers for details.


## Results
#### 1) Demo on EuRoC
![LARVIO on EuRoC](https://github.com/PetWorm/LARVIO/blob/master/results/euroc_x8.gif)

#### 2) Trajectories RMSEs
This is the results of an earlier version of LARVIO. Due to the changes, the current repo might not reproduce the exact results as below. 

RMSE on EuRoC dataset are listed. 

Evaluations below are done using [PetWorm/sim3_evaluate_tool](https://github.com/PetWorm/sim3_evaluate_tool).

In the newest update, online imu-cam extrinsic and timestamp error calibration in VINS-MONO are turned on to explore its extreme ability. While in this setup, the V102 sequence would somehow fail. The result of VINS-MONO in V102 below is of setup without online calibration.

Results of our algorithm are repeatible in every run of every computer I tested so far.

![comparison](https://github.com/PetWorm/LARVIO/blob/master/results/comparison.jpg)

#### 3) TUM-VI Dataset
<img src="https://github.com/PetWorm/LARVIO/blob/master/results/tumvi_c_1.jpg" width="50%">

#### 4) UZH-FPV Dataset
<img src="https://github.com/PetWorm/LARVIO/blob/master/results/uzhfpv_o_f_3.jpg" width="50%">


## Cross Platform Performance
This package has been successfully deployed on ARM (Jetson Nano and Jetson TX2, realtime without GPU refinement). The performances are comparable to the results on PCs.

Below is the exper1ment result in our office. A TX2-based multi-thread CPU-only implementation without ROS was developed here. We used [MYNT-EYE-D](https://github.com/slightech/MYNT-EYE-D-SDK) camera SDK to collect monocular images and IMU data, and estimate the camera poses in realtime. We walk around out the office to the corridor or the neighbor room, and return to the start point (in white circle) for a couple of times.

![TX2 implementation](https://github.com/PetWorm/LARVIO/blob/master/results/TX2_result.png)


## Acknowledgement
This repo is for academic use only.

LARVIO is originally developed based on [MSCKF_VIO](https://github.com/KumarRobotics/msckf_vio). Tremendous changes has been made, including the interface, visualization, visual front-end and filter details. 

LARVIO also benefits from [VINS-MONO](https://github.com/HKUST-Aerial-Robotics/VINS-Mono) and [ORB_SLAM2](https://github.com/raulmur/ORB_SLAM2).

We would like to thank the authors of repos above for their great contribution. We kept the copyright announcement of these repos.


## Introduction
LARVIO is an EKF-based monocular VIO. Loop closure was not applied in our algorithm. 
#### 1) Hybrid EKF with 1D IDP
A hybrid EKF architecture is utilized, which is based on the work of [Mingyang Li](http://roboticsproceedings.org/rss08/p31.pdf). It augments features with long track length into the filter state. In LARVIO, One-Dimensional Inverse Depth Parametrization is utilized to parametrize the augmented feature state, which is different from the original 3d solution by Li. This novelty improves the computational efficiency compare to the 3d solution. The positioning precision is also improved thanks to the utilization of complete constraints of features with long track length.
#### 2) Online calibration
It is capable of online imu-cam extrinsic calibration, online timestamp error calibration and online imu intrinsic calibration. 
#### 3) Automatic initialization
LARVIO can be automatically initialized in either static or dynamic scenerios.
#### 4) Robust visual front-end
We applied a ORB-descriptor assisted optical flow tracking visual front-end to improve the feature tracking performances.
#### 5) Closed-form ZUPT
A closed-form ZUPT measurement update is proposed to cope with the static scene.


## Feasibility
LARVIO is a feasible software. 

Users can change the settings in config file to set the VIO as MSCKF-only, 3d hybrid or 1d hybrid solutions. And all the online calibration functions can be turned on or off in each solution by the config file.


## Dependencies
LARVIO depends on `Eigen`, `Boost`, `Suitesparse`, `Ceres` and `OpenCV` for the core algorithm.
#### Toyish example
The toyish example depends on `OpenCV` (4.1.2 on OSX and 3.4.6 on Ubuntu 16.04/18.04), `Pangolin` is needed for visualization. Notice that extra `gcc 7` installation is needed for Ubuntu 16.04.
#### ROS nodelet
The ROS nodelet package has been tested on `Kinetic` and `Melodic` for Ubuntu 16.04/18.04. Following ROS packages are needed: `tf`, `cv_bridge`, `message_filters` and `image_transport`.


## Usage
This part show how to play LARVIO with [EuRoC dataset](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets).
#### Toyish example
The toyish LARVIO example is a `CMake` based software. After install the dependencies, try commands below to compile the software:
```
cd LARVIO
mkdir build
cd build
cmake -D CMAKE_BUILD_TYPE=Release ..
make
```
An example is given in `LARVIO/run.sh` to show how to run the example.
#### ROS nodelet
A ROS nodelet package is provided in `LARVIO/ros_wrapper`. It has been tested on `Kinetic` and `Melodic`. Use commands below to compile the nodelet: 
```
cd YOUR_PATH/LARVIO/ros_wrapper
catkin_make
```
After building it, launch the LARVIO by:
```
. YOUR_PATH/LARVIO/ros_wrapper/devel/setup.bash
roslaunch larvio larvio_euroc.launch
```
Open a new terminal, and launch the `rviz` for visualization by (optional): 
```
. YOUR_PATH/LARVIO/ros_wrapper/devel/setup.bash
roslaunch larvio larvio_rviz.launch
```
Open a new terminal to play the dataset:
```
rosbag play MH_01_easy.bag
```


## Docker
A `Dockerfile` is provided in `LARVIO/docker`. After building it, you need to load dateset and modify the `run.sh` in container to run toyish example, or use 'roslaunch' to run the ROS package. Also, GUI is needed in the host to display the Pangolin and rviz view.

There is another VNC docker image which is convinent for monitoring the rviz view. Click [petworm/vnc-larvio-playground](https://hub.docker.com/r/petworm/vnc-larvio-playground) to directly pull this image, or build it from source with [PetWorm/docker-larvio-playground](https://github.com/PetWorm/docker-larvio-playground).


## Related Works
Please cite our CJA paper if you use LARVIO in your research:
```txt
@article{qiu2020lightweight,
  title={Lightweight hybrid Visual-Inertial Odometry with Closed-Form Zero Velocity Update},
  author={Qiu, Xiaochen and Zhang, Hai and Fu, Wenxing},
  journal={Chinese Journal of Aeronautics},
  year={2020},
  publisher={Elsevier}
}
```

Another earlier work illustrating some parts of LARVIO is as below:
```txt
@article{qiu2019monocular,
  title={Monocular Visual-Inertial Odometry with an Unbiased Linear System Model and Robust Feature Tracking Front-End},
  author={Qiu, Xiaochen and Zhang, Hai and Fu, Wenxing and Zhao, Chenxu and Jin, Yanqiong},
  journal={Sensors},
  volume={19},
  number={8},
  pages={1941},
  year={2019},
  publisher={Multidisciplinary Digital Publishing Institute}
}
```