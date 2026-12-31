# Benchmark-VIO

VIO / SLAM systems and custom (learned) front ends for them, benchmarked on LaMAria and other datasets.

| System | What is here | Status | Details |
|---|---|---|---|
| [OpenVINS](open_vins) (upstream `6948812`) | the unmodified estimator as the baseline: ROS-free build, serial runner on image files, LaMAria configuration, benchmark outputs (errors, IMU report, plots, map, latency) | code written, not yet built or run on the pod | [open_vins/kosha/README.md](open_vins/kosha/README.md) |

Each system keeps its upstream source tree in its own folder, with the additions in a `kosha/` subfolder, and has
its own branch. The evaluation against ground truth (ATE, APE rotation, RTE, RRE) follows
[Basalt-VIO-Kosha](https://github.com/Prateeth8/Basalt-VIO-Kosha).

## Quick start (RunPod pod)

```bash
mkdir -p /root/openvins
git clone -b openvins-baseline https://github.com/Prateeth8/Benchmark-VIO.git /root/openvins/Benchmark-VIO
bash /root/openvins/Benchmark-VIO/open_vins/kosha/scripts/setup_pod.sh

source /root/openvins/venv/bin/activate
cd /root/openvins/Benchmark-VIO/open_vins/kosha
bash scripts/run_benchmark.sh smoke                          # 400 frames of LaMAria R_01_easy
RUN_NAME=baseline1 bash scripts/run_benchmark.sh lamaria     # R_01_easy and R_03_easy
```
