#!/usr/bin/env bash
# One-time setup of the OpenVINS baseline on a RunPod pod (Ubuntu 22.04 or newer, root):
#
#   mkdir -p /root/openvins
#   git clone -b openvins-baseline https://github.com/Prateeth8/Benchmark-VIO.git /root/openvins/Benchmark-VIO
#   bash /root/openvins/Benchmark-VIO/open_vins/kosha/scripts/setup_pod.sh
#
#   1. system packages (compiler, CMake, Eigen, OpenCV, Boost, Ceres),
#   2. Python environment /root/openvins/venv: created with python3, pip upgraded, requirements installed,
#   3. OpenVINS without ROS -> <repo>/open_vins/build_kosha/kosha_serial_msckf.
#
# Every step is skipped when its result exists. The full log is <repo>/open_vins/setup.log.
#
# Environment variables:
#   VENV       Python environment   (default /root/openvins/venv)
#   BUILD_DIR  build folder         (default <repo>/open_vins/build_kosha, where run_openvins.py looks)
#   JOBS       parallel compile jobs (default: number of usable CPUs, at most 16)
#   REBUILD=1  configure and build again
#
# RunPod wipes /root when a pod restarts: clone, environment and build are then made again (a few minutes).
set -euo pipefail

KOSHA="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OPENVINS="$(cd "$KOSHA/.." && pwd)"
VENV="${VENV:-/root/openvins/venv}"
BUILD_DIR="${BUILD_DIR:-$OPENVINS/build_kosha}"
CPUS="$(nproc)"
JOBS="${JOBS:-$(( CPUS > 16 ? 16 : CPUS ))}"

exec > >(tee "$OPENVINS/setup.log") 2>&1
echo "open_vins:   $OPENVINS"
echo "environment: $VENV"
echo "build:       $BUILD_DIR"
echo "jobs:        $JOBS"

SUDO=""
[ "$(id -u)" -eq 0 ] || SUDO="sudo"

echo "==> 1/3 system packages"
export DEBIAN_FRONTEND=noninteractive
$SUDO apt-get update
$SUDO apt-get install -y --no-install-recommends \
  ca-certificates git build-essential cmake pkg-config ffmpeg \
  python3 python3-venv python3-dev python3-pip \
  libeigen3-dev libopencv-dev libceres-dev \
  libboost-system-dev libboost-filesystem-dev libboost-thread-dev libboost-date-time-dev
echo "Eigen $(pkg-config --modversion eigen3 2>/dev/null || echo '?'), OpenCV $(pkg-config --modversion opencv4 2>/dev/null || echo '?'), $(cmake --version | head -n 1)"

echo "==> 2/3 Python environment"
if [ ! -x "$VENV/bin/python" ]; then
  mkdir -p "$(dirname "$VENV")"
  python3 -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r "$KOSHA/requirements.txt"
python -c "import torch, kornia; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available(), '| kornia', kornia.__version__)"
python -c "import cv2, numpy, scipy, matplotlib, psutil; print('numpy', numpy.__version__, '| scipy', scipy.__version__, '| opencv', cv2.__version__)"

echo "==> 3/3 OpenVINS (without ROS)"
# always: after a git pull only the changed files are compiled again
cmake -S "$KOSHA/cpp" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" -j "$JOBS"
[ -x "$BUILD_DIR/kosha_serial_msckf" ] || { echo "the build did not produce $BUILD_DIR/kosha_serial_msckf" >&2; exit 1; }
echo "runner: $BUILD_DIR/kosha_serial_msckf"

cat <<EOT

Setup finished. Next:
  source $VENV/bin/activate
  cd $KOSHA
  bash scripts/run_benchmark.sh smoke      # 400 frames of LaMAria R_01_easy
  bash scripts/run_benchmark.sh lamaria    # R_01_easy and R_03_easy, complete
EOT
