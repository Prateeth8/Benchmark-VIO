#!/usr/bin/env bash
# Set up AirSLAM with the DISK + LightGlue + MAGSAC++ front end on a GPU pod
# (Ubuntu 22.04 or newer, root), from a fresh clone:
#
#   cd /root && git clone -b airslam-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git
#   bash /root/Benchmark-VIO/AirSLAM/scripts/setup_pod.sh
#
#   1. system packages (compiler, OpenCV, Eigen, yaml-cpp, Boost, glog, gflags,
#      SuiteSparse, Python headers),
#   2. a Python environment in <repository>/.venv: pip is upgraded and
#      requirements.txt is installed,
#   3. g2o (tag 20230223_git) built from source into /usr/local,
#   4. build/airslam_vo: AirSLAM without ROS and without TensorRT,
#   5. a check that DISK and LightGlue load and run on the GPU.
#
# It can be run again: finished steps are skipped or are quick. The full log is
# setup.log next to this folder. Environment variables:
#   VENV     Python environment (default <repository>/.venv)
#   PYTHON   interpreter the environment is created with (default python3)
#   JOBS     parallel compile jobs (default: number of CPUs)
#   DEPS_DIR where g2o is cloned and built (default <repository>/.deps)
#
# On RunPod /root does not survive a pod restart (unlike /workspace). The
# results of the runs go to /workspace; after a restart clone and run this
# script again, or clone into /workspace in the first place.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$ROOT/.." && pwd)"
VENV="${VENV:-$REPO/.venv}"
PYTHON="${PYTHON:-python3}"
JOBS="${JOBS:-$(nproc)}"
DEPS_DIR="${DEPS_DIR:-$REPO/.deps}"

exec > >(tee "$ROOT/setup.log") 2>&1
step() { echo; echo "==> $*"; }
SUDO=""
if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi

step "1/5 system packages"
export DEBIAN_FRONTEND=noninteractive
PYV="$("$PYTHON" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
echo "python: $(command -v "$PYTHON") ($PYV)"
$SUDO apt-get update
$SUDO apt-get install -y --no-install-recommends \
  ca-certificates git wget build-essential cmake pkg-config \
  libopencv-dev libeigen3-dev libyaml-cpp-dev libboost-serialization-dev \
  libgoogle-glog-dev libgflags-dev libsuitesparse-dev libceres-dev
# headers and venv module of the interpreter in use (it may not be the
# distribution's default Python)
$SUDO apt-get install -y --no-install-recommends "python${PYV}-dev" "python${PYV}-venv" \
  || $SUDO apt-get install -y --no-install-recommends python3-dev python3-venv \
  || echo "note: no python dev/venv packages from apt; continuing with what the interpreter has"

step "2/5 Python environment $VENV"
if [ ! -x "$VENV/bin/python" ]; then
  "$PYTHON" -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip
pip install -r "$ROOT/requirements.txt"
python - <<'PYEOF'
import os, sys, sysconfig
include = sysconfig.get_paths()["include"]
if not os.path.exists(os.path.join(include, "Python.h")):
    sys.exit(f"Python.h is missing in {include}: install the development package of "
             f"Python {sys.version_info[0]}.{sys.version_info[1]}")
if not sysconfig.get_config_var("Py_ENABLE_SHARED"):
    print("note: this Python was built without a shared library; if the link step fails, "
          "use a Python with libpython (PYTHON=/usr/bin/python3 bash scripts/setup_pod.sh)")
import torch
print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}"
      + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
PYEOF

step "3/5 g2o"
if ls /usr/local/lib/libg2o_core.so* >/dev/null 2>&1 && [ -d /usr/local/include/g2o ]; then
  echo "g2o is installed in /usr/local"
else
  mkdir -p "$DEPS_DIR"
  if [ ! -d "$DEPS_DIR/g2o" ]; then
    git clone --depth 1 --branch 20230223_git https://github.com/RainerKuemmerle/g2o.git "$DEPS_DIR/g2o"
  fi
  cmake -S "$DEPS_DIR/g2o" -B "$DEPS_DIR/g2o/build" -DCMAKE_BUILD_TYPE=Release \
    -DG2O_BUILD_APPS=OFF -DG2O_BUILD_EXAMPLES=OFF -DG2O_USE_OPENGL=OFF -DBUILD_WITH_MARCH_NATIVE=OFF
  cmake --build "$DEPS_DIR/g2o/build" -j"$JOBS"
  $SUDO cmake --install "$DEPS_DIR/g2o/build"
  $SUDO ldconfig
fi

step "4/5 AirSLAM (build/airslam_vo)"
# CMAKE_POLICY_VERSION_MINIMUM: DBoW2 asks for CMake 3.0, which CMake 4 refuses without it
cmake -S "$ROOT/standalone" -B "$ROOT/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DPython_EXECUTABLE="$VENV/bin/python" -DPython3_EXECUTABLE="$VENV/bin/python"
cmake --build "$ROOT/build" -j"$JOBS"
"$ROOT/build/airslam_vo" --help

step "5/5 DISK + LightGlue check (downloads the weights at the first run)"
PYTHONPATH="$ROOT/python" python -m airslam_kornia.disk_lightglue
# MixVPR weights (44 MB, from the authors' Google Drive link) for the loop detector of version 3
PYTHONPATH="$ROOT/python" python -m airslam_kornia.place_recognition \
  || echo "note: MixVPR is not ready (see above). Version 3 needs it unless frontend.vpr is set to 0."

cat <<EOT

Setup is done. Next:
  source $VENV/bin/activate
  cd $ROOT
  bash scripts/run_lamaria_tests.sh smoke     # 200 frames of R_01_easy, checks every stage
  bash scripts/run_lamaria_tests.sh small     # 1000 frames of R_01_easy, compared with the ground truth
  bash scripts/run_lamaria_tests.sh full      # R_01_easy, R_02_easy, R_03_easy complete
EOT
