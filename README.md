# Benchmark-VIO

Custom (learned) front ends added to existing VIO / SLAM systems, benchmarked
on the LaMAria sequences `R_01_easy`, `R_02_easy` and `R_03_easy`.

| System | Front end added | Status | Details |
|---|---|---|---|
| [BAD SLAM](badslam) (ETH3D, upstream `c66bdc8`) | DISK + LightGlue (kornia) + MAGSAC++; stereo depth for the RGB-D input | code written, not yet built or run on the pod | [badslam/kosha/README.md](badslam/kosha/README.md) |

Each system keeps its upstream source tree in its own folder, with the
additions in a `kosha/` subfolder. Calibration handling and the evaluation
against ground truth (ATE, APE rotation, RTE, RRE) follow
[Basalt-VIO-Kosha](https://github.com/Prateeth8/Basalt-VIO-Kosha).

## Quick start (RunPod GPU pod)

```bash
git clone -b badslam-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git /root/Benchmark-VIO
bash /root/Benchmark-VIO/badslam/kosha/scripts/setup_pod.sh     # environment + build

source /root/Benchmark-VIO/badslam/.venv/bin/activate
cd /root/Benchmark-VIO/badslam/kosha
bash scripts/run_benchmark.sh smoke     # 200 frames, checks every stage
bash scripts/run_benchmark.sh small     # 1000 frames of R_01_easy
bash scripts/run_benchmark.sh full      # R_01_easy, R_02_easy, R_03_easy vs ground truth
```
