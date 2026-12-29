# Benchmark-VIO
Adding custom front end to all the VIO modules and benchmarking on available datasets

| Module | Custom front end | Benchmark | Notes |
|---|---|---|---|
| [AirSLAM](AirSLAM) | DISK + LightGlue (kornia) + MAGSAC++ | LaMAria `R_01_easy`, `R_02_easy`, `R_03_easy` | [AirSLAM/README_LAMARIA.md](AirSLAM/README_LAMARIA.md) |

On a GPU pod:

```bash
cd /root
git clone -b airslam-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git
bash Benchmark-VIO/AirSLAM/scripts/setup_pod.sh          # Python environment, packages, build
source Benchmark-VIO/.venv/bin/activate
cd Benchmark-VIO/AirSLAM
bash scripts/run_lamaria_tests.sh smoke                  # simple test
bash scripts/run_lamaria_tests.sh small                  # 1000 frames, compared with the ground truth
bash scripts/run_lamaria_tests.sh full                   # complete sequences, compared with the ground truth
```
