# Benchmark-VIO

Custom (learned) front ends added to existing VIO / SLAM systems, benchmarked
on the LaMAria sequences `R_01_easy`, `R_02_easy` and `R_03_easy`.

| System | Front end added | Status | Details |
|---|---|---|---|
| [OpenVIO](openvio) (upstream `997de9b`) | DISK + LightGlue (kornia) + MAGSAC++ tracks in place of the optical-flow feature tracker, with stereo pixels from LightGlue and SGBM | code written, not yet built or run on the pod | [openvio/kosha/README.md](openvio/kosha/README.md) |

Each system keeps its upstream source tree in its own folder, with the
additions in a `kosha/` subfolder, and has its own branch. Calibration handling
and the evaluation against ground truth (ATE, APE rotation, RTE, RRE) follow
[Basalt-VIO-Kosha](https://github.com/Prateeth8/Basalt-VIO-Kosha).

## Quick start (RunPod GPU pod)

```bash
git clone -b openvio-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git /root/Benchmark-VIO
bash /root/Benchmark-VIO/openvio/kosha/scripts/setup_pod.sh     # packages, Python environment, build

source /root/Benchmark-VIO/openvio/.venv/bin/activate
cd /root/Benchmark-VIO/openvio/kosha
bash scripts/run_benchmark.sh smoke     # 400 frames, checks every stage
bash scripts/run_benchmark.sh small     # 1000 frames of R_01_easy
bash scripts/run_benchmark.sh full      # R_01_easy, R_02_easy, R_03_easy vs ground truth
```
