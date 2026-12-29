#!/usr/bin/env bash
# One-time setup on a RunPod (Ubuntu, CUDA, root) pod:
#   1. system packages (Python, compiler, Eigen, SuiteSparse, Boost headers),
#   2. a Python environment (venv), pip upgraded, requirements installed,
#   3. the MSCKF without ROS as the Python module pymsckf, built from source.
#
#   cd /root
#   git clone -b msckf-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git
#   cd Benchmark-VIO/msckf_vio/benchmark
#   bash scripts/setup_runpod.sh
#
# Stages can be run on their own:  bash scripts/setup_runpod.sh python|native
# Paths are set in scripts/pod_env.sh. No GPU is needed here. After a pod
# restart /root is empty again: clone and run this script again.
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/pod_env.sh"
STAGE="${1:-all}"
case "$STAGE" in all|python|native) ;; *) echo "unknown stage '$STAGE' (all, python, native)" >&2; exit 1;; esac

exec > >(tee -a "$ROOT/setup.log") 2>&1
echo "==== $(date -u +%FT%TZ) setup stage: $STAGE"
echo "project: $ROOT"
echo "venv:    $VENV"

SUDO=""
if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi

if [ "$STAGE" = all ] || [ "$STAGE" = python ]; then
  echo "==> system packages (Python)"
  export DEBIAN_FRONTEND=noninteractive
  $SUDO apt-get update
  $SUDO apt-get install -y --no-install-recommends python3 python3-venv python3-pip python3-dev git ca-certificates

  echo "==> Python environment"
  if [ ! -x "$PYTHON" ]; then
    python3 -m venv "$VENV"
  fi
  "$PYTHON" -m pip install --upgrade pip
  "$PYTHON" -m pip install -r "$ROOT/requirements.txt"
  "$PYTHON" - <<'PYEOF'
import cv2, kornia, numpy, scipy, torch
print(f"torch {torch.__version__}, cuda available: {torch.cuda.is_available()}"
      + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
print(f"kornia {kornia.__version__}, opencv {cv2.__version__}, numpy {numpy.__version__}, scipy {scipy.__version__}")
assert hasattr(cv2, "USAC_MAGSAC"), "this OpenCV build has no MAGSAC++"
PYEOF
fi

if [ "$STAGE" = all ] || [ "$STAGE" = native ]; then
  echo "==> system packages (C++ build)"
  export DEBIAN_FRONTEND=noninteractive
  $SUDO apt-get update
  $SUDO apt-get install -y --no-install-recommends \
    build-essential python3 python3-venv python3-dev \
    libeigen3-dev libsuitesparse-dev libboost-dev libblas-dev liblapack-dev

  if [ ! -x "$PYTHON" ]; then
    python3 -m venv "$VENV"
    "$PYTHON" -m pip install --upgrade pip
  fi
  # CMake, Ninja and pybind11 from pip (already there after the python stage).
  "$PYTHON" -m pip install 'pybind11>=2.12' 'cmake>=3.24' 'ninja>=1.11'
  export PATH="$VENV/bin:$PATH"

  echo "==> build pymsckf ($BUILD_DIR)"
  cmake -S "$MSCKF_ROOT/standalone" -B "$BUILD_DIR" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -Dpybind11_DIR="$("$PYTHON" -m pybind11 --cmakedir)" \
    -DPython_EXECUTABLE="$PYTHON" \
    -DMSCKF_PYTHON_OUTPUT_DIR="$ROOT"
  cmake --build "$BUILD_DIR" -j"${JOBS:-$(nproc)}"

  echo "==> check"
  (cd "$ROOT" && "$PYTHON" -c "import pymsckf; print('pymsckf OK:', pymsckf.__file__)")
fi

cat <<EOF2

Done. Next:
  cd $ROOT
  bash scripts/run_benchmark.sh smoke     # simple test: unit tests + 200 stereo pairs end to end
  bash scripts/run_benchmark.sh small     # first 1000 stereo pairs of R_01_easy, compared with GT
  bash scripts/run_benchmark.sh full      # R_01_easy, R_02_easy, R_03_easy complete, compared with GT
EOF2
