# Benchmark-VIO

Custom (learned) front ends added to existing VIO / SLAM systems, benchmarked
on LaMAria (and, for OpenVIO, TUM-VI, EuRoC MAV and Ego4D).

| System | Front end added | Status | Details |
|---|---|---|---|
| [OpenVIO](openvio) (upstream `997de9b`) | six front ends: its own tracker (baseline), DISK + LightGlue, Efficient LoFTR, DISK + LightGlue + MAGSAC++, Efficient LoFTR + OANet, DISK + RAFT; on LaMAria, TUM-VI, EuRoC MAV and Ego4D | code written, not yet built or run on the pod | [openvio/kosha/README.md](openvio/kosha/README.md) |

Each system keeps its upstream source tree in its own folder, with the
additions in a `kosha/` subfolder, and has its own branch. Calibration handling
and the evaluation against ground truth (ATE, APE rotation, RTE, RRE) follow
[Basalt-VIO-Kosha](https://github.com/Prateeth8/Basalt-VIO-Kosha).

## Quick start (RunPod GPU pod)

```bash
mkdir -p /root/openvio
git clone -b openvio-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git /root/openvio/Benchmark-VIO
bash /root/openvio/Benchmark-VIO/openvio/kosha/scripts/setup_pod.sh   # packages, python3 environment, build, weights

source /root/openvio/venv/bin/activate
cd /root/openvio/Benchmark-VIO/openvio/kosha
python prepare_data.py all                  # TUM-VI bags, EuRoC zips -> ASL folders
bash scripts/run_benchmark.sh smoke         # 400 frames of LaMAria R_01_easy, every front end
bash scripts/run_benchmark.sh all           # every front end on every dataset
```
