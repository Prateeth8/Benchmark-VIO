# Benchmark-VIO

Custom (learned) front ends added to existing VIO / SLAM systems, benchmarked
on the LaMAria sequences `R_01_easy`, `R_02_easy` and `R_03_easy`.

| System | Front end added | Status | Details |
|---|---|---|---|
| [R-VIO](R-VIO) (rpng, upstream `48757e5`) | DISK + LightGlue (kornia) + MAGSAC++ on cam0; R-VIO's filter run without ROS | code written, not yet built or run on the pod | [R-VIO/kosha/README.md](R-VIO/kosha/README.md) |

Each system keeps its upstream source tree in its own folder, with the
additions in a `kosha/` subfolder. Calibration handling and the evaluation
against ground truth (ATE, APE rotation, RTE, RRE) follow
[Basalt-VIO-Kosha](https://github.com/Prateeth8/Basalt-VIO-Kosha).

## Quick start (RunPod GPU pod)

```bash
git clone -b rvio-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git /root/Benchmark-VIO
bash /root/Benchmark-VIO/R-VIO/kosha/scripts/setup_pod.sh     # .venv, pip, requirements, build

cd /root/Benchmark-VIO/R-VIO/kosha
bash scripts/run_benchmark.sh smoke     # 300 images, checks every stage
bash scripts/run_benchmark.sh small     # first 1000 images of R_01_easy vs ground truth
bash scripts/run_benchmark.sh full      # R_01_easy, R_02_easy, R_03_easy vs ground truth
```
