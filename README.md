# Benchmark-VIO

Custom (learned) front ends added to existing VIO / SLAM systems, benchmarked
on the LaMAria sequences `R_01_easy`, `R_02_easy` and `R_03_easy`.

| System | Front end added | Status | Details |
|---|---|---|---|
| [ov_maplab](ov_maplab) (OpenVINS + maplab, upstream `988a476`; OpenVINS `4534a2f`) | DISK + LightGlue (kornia) + MAGSAC++ in place of the KLT tracker of OpenVINS | code written, not yet built or run on the pod | [ov_maplab/kosha/README.md](ov_maplab/kosha/README.md) |

Each system keeps its upstream source tree in its own folder, with the
additions in a `kosha/` subfolder. Calibration handling and the evaluation
against ground truth (ATE, APE rotation, RTE, RRE) follow
[Basalt-VIO-Kosha](https://github.com/Prateeth8/Basalt-VIO-Kosha).

## Quick start (RunPod GPU pod)

```bash
git clone -b ovmaplab-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git /root/ov_maplab/Benchmark-VIO
bash /root/ov_maplab/Benchmark-VIO/ov_maplab/kosha/scripts/setup_pod.sh     # environment + build

source /root/ov_maplab/Benchmark-VIO/ov_maplab/.venv/bin/activate
cd /root/ov_maplab/Benchmark-VIO/ov_maplab/kosha
bash scripts/run_benchmark.sh smoke     # 300 frames, checks every stage
bash scripts/run_benchmark.sh small     # 1000 frames of R_01_easy
bash scripts/run_benchmark.sh full      # R_01_easy, R_02_easy, R_03_easy vs ground truth
```
