# Benchmark-VIO

Custom (learned) front ends added to existing VIO / SLAM systems, benchmarked
on the LaMAria sequences `R_01_easy`, `R_02_easy` and `R_03_easy`.

| System | Front end added | Status | Details |
|---|---|---|---|
| [OKVIS](okvis) (ETH ASL, upstream `f0c9ba4`) | DISK + LightGlue (kornia) + MAGSAC++ tracks in place of BRISK detection and descriptor matching | code written, not yet built or run on the pod | [okvis/kosha/README.md](okvis/kosha/README.md) |

Each system keeps its upstream source tree in its own folder, with the
additions in a `kosha/` subfolder, and lives on its own branch (this one:
`okvis-disk-lightglue`). Calibration handling and the evaluation against
ground truth (ATE, APE rotation, RTE, RRE) follow
[Basalt-VIO-Kosha](https://github.com/Prateeth8/Basalt-VIO-Kosha).

## Quick start (RunPod GPU pod)

```bash
git clone -b okvis-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git /root/Benchmark-VIO
bash /root/Benchmark-VIO/okvis/kosha/scripts/setup_pod.sh     # environment + build

source /root/Benchmark-VIO/okvis/.venv/bin/activate
cd /root/Benchmark-VIO/okvis/kosha
bash scripts/run_benchmark.sh smoke     # 200 frames, checks every stage
bash scripts/run_benchmark.sh small     # 1000 frames of R_01_easy
bash scripts/run_benchmark.sh full      # R_01_easy, R_02_easy, R_03_easy vs ground truth
```
