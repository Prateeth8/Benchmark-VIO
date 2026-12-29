# Benchmark-VIO

Custom (learned) front ends added to existing VIO / SLAM systems, benchmarked
on the LaMAria sequences `R_01_easy`, `R_02_easy` and `R_03_easy`.

| System | Front end added | Status | Details |
|---|---|---|---|
| [Kimera-VIO](Kimera-VIO) (MIT-SPARK, upstream `ce8c59b7`) | DISK + LightGlue (kornia) + MAGSAC++, in place of corner detection, Lucas-Kanade tracking and template stereo matching | code written, not yet built or run on the pod | [Kimera-VIO/kosha/README.md](Kimera-VIO/kosha/README.md) |

Each system keeps its upstream source tree in its own folder, with the
additions in a `kosha/` subfolder. Calibration handling and the evaluation
against ground truth (ATE, APE rotation, RTE, RRE) follow
[Basalt-VIO-Kosha](https://github.com/Prateeth8/Basalt-VIO-Kosha).

## Quick start (RunPod GPU pod)

```bash
git clone -b kimera-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git /root/Benchmark-VIO
bash /root/Benchmark-VIO/Kimera-VIO/kosha/scripts/setup_pod.sh     # environment + build

source /root/Benchmark-VIO/Kimera-VIO/.venv/bin/activate
cd /root/Benchmark-VIO/Kimera-VIO/kosha
bash scripts/run_benchmark.sh smoke     # self test + 200 frames, checks every stage
bash scripts/run_benchmark.sh small     # 1000 frames of R_01_easy
bash scripts/run_benchmark.sh full      # R_01_easy, R_02_easy, R_03_easy vs ground truth
```
