# Benchmark-VIO

Custom (learned) front ends added to existing VIO / SLAM systems, benchmarked
on the LaMAria sequences `R_01_easy` and `R_02_easy`.

| System | Front ends added | Status | Details |
|---|---|---|---|
| [PL-VIO](PL-VIO) (HeYijia, upstream `ddec7f3`) | points: XFeat + LighterGlue, ALIKED + LightGlue, or Efficient LoFTR, each followed by SupeRANSAC; lines: PL-VIO's own LSD + LBD | code written, not yet built or run on the pod | [PL-VIO/kosha/README.md](PL-VIO/kosha/README.md) |

Each system keeps its upstream source tree in its own folder, with the
additions in a `kosha/` subfolder. Calibration handling and the evaluation
against ground truth (ATE, APE rotation, RTE, RRE) follow
[Basalt-VIO-Kosha](https://github.com/Prateeth8/Basalt-VIO-Kosha).

## Quick start (RunPod GPU pod)

```bash
mkdir -p /root/plvio
git clone -b plvio-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git /root/plvio/Benchmark-VIO
bash /root/plvio/Benchmark-VIO/PL-VIO/kosha/scripts/setup_pod.sh     # environment + build

source /root/plvio/Benchmark-VIO/PL-VIO/.venv/bin/activate
cd /root/plvio/Benchmark-VIO/PL-VIO/kosha
bash scripts/run_benchmark.sh smoke     # unit tests + 300 images with each of the three algorithms
bash scripts/run_benchmark.sh small     # 1000 images of R_01_easy per algorithm vs ground truth
bash scripts/run_benchmark.sh full      # R_01_easy and R_02_easy per algorithm vs ground truth
```
