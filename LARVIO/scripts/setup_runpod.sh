#!/usr/bin/env bash
# One-time setup on a RunPod (Ubuntu, CUDA, root) pod:
#   1. system packages LARVIO needs (Eigen, Boost, SuiteSparse, Ceres, OpenCV),
#   2. a Python environment (.venv), pip upgraded, requirements.txt installed,
#   3. the LARVIO estimator without a window (build/larvio_tracks),
#   4. the tests that need no data.
#
#   cd /root
#   git clone -b larvio-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git
#   cd Benchmark-VIO/LARVIO
#   bash scripts/setup_runpod.sh
#
# /root does not survive a pod restart, and neither do the system packages:
# after a restart clone and run this script again (a few minutes; nothing here
# takes long to build). Results are written under /workspace, which survives.
#
# Environment variables: VENV (default <LARVIO>/.venv), JOBS (default: all CPUs),
# VENV_SYSTEM_PACKAGES=0 for an environment that does not see the system's
# Python packages (then pip downloads torch as well).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VENV:-$ROOT/.venv}"
JOBS="${JOBS:-$(nproc)}"

# Keep a full log; send setup.log when something fails.
exec > >(tee "$ROOT/setup.log") 2>&1
echo "project: $ROOT"
echo "venv:    $VENV"

SUDO=""
if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi

echo "==> system packages"
export DEBIAN_FRONTEND=noninteractive
# wait for the package lock instead of failing when another setup holds it
APT=(apt-get -o DPkg::Lock::Timeout=900)
$SUDO "${APT[@]}" update
$SUDO "${APT[@]}" install -y --no-install-recommends \
  ca-certificates git build-essential cmake pkg-config \
  python3 python3-dev python3-pip python3-venv \
  libeigen3-dev libboost-dev libsuitesparse-dev libceres-dev libopencv-dev

echo "==> Python environment"
if [ ! -x "$VENV/bin/python" ]; then
  VENV_ARGS=()
  if [ "${VENV_SYSTEM_PACKAGES:-1}" = 1 ]; then VENV_ARGS+=(--system-site-packages); fi
  if ! python3 -m venv ${VENV_ARGS[@]+"${VENV_ARGS[@]}"} "$VENV"; then
    # python3 is not the distribution's default one: its venv module comes in
    # a package named after the version
    PYVER="$(python3 -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
    rm -rf "$VENV"
    $SUDO "${APT[@]}" install -y --no-install-recommends "python${PYVER}-venv" || true
    if ! python3 -m venv ${VENV_ARGS[@]+"${VENV_ARGS[@]}"} "$VENV"; then
      rm -rf "$VENV"
      python3 -m pip install virtualenv
      python3 -m virtualenv ${VENV_ARGS[@]+"${VENV_ARGS[@]}"} "$VENV"
    fi
  fi
fi
PYTHON="$VENV/bin/python"
"$PYTHON" -m pip install --upgrade pip
"$PYTHON" -m pip install -r "$ROOT/requirements.txt"
"$PYTHON" - <<'PYEOF'
import cv2, kornia, numpy, scipy, torch
print(f"torch {torch.__version__}, cuda available: {torch.cuda.is_available()}"
      + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
print(f"kornia {kornia.__version__}, opencv {cv2.__version__}, numpy {numpy.__version__}, "
      f"scipy {scipy.__version__}")
assert hasattr(cv2, "USAC_MAGSAC"), "this OpenCV build has no MAGSAC++"
if not torch.cuda.is_available():
    print("WARNING: no GPU is visible to torch; the front end will run on the CPU (slow)")
PYEOF

echo "==> build LARVIO (larvio_tracks)"
# the viewer needs Pangolin and a display; it is not built here
cmake -S "$ROOT" -B "$ROOT/build" -DLARVIO_BUILD_VIEWER=OFF
cmake --build "$ROOT/build" --target larvio_tracks test_track_feed -j"$JOBS"

echo "==> tests without data"
"$ROOT/build/test_track_feed" "$ROOT/build"
"$PYTHON" "$ROOT/tests/test_frontend_io.py"

echo "==> front-end weights (DISK, LightGlue)"
# Not fatal: run_larvio.py downloads them on first use.
(cd "$ROOT" && "$PYTHON" - <<'PYEOF') || echo "WARNING: could not load DISK / LightGlue (see above); run_larvio.py tries again"
from learned_frontend.disk_lightglue import DiskLightGlueFrontend, PinholeCamera
f = DiskLightGlueFrontend(PinholeCamera(240.0, 240.0, 380.0, 286.0))
print(f"DISK and LightGlue loaded on {f.device}")
PYEOF

cat <<NEXT

Done. Next (results go to /workspace/prateeth/lamaria/benchmark-vio-out/larvio):
  cd $ROOT
  bash scripts/run_benchmark.sh smoke     # simple test: 300 frames of R_01_easy, every stage
  bash scripts/run_benchmark.sh 1000      # first 1000 frames of R_01, R_02, R_03 easy vs GT
  bash scripts/run_benchmark.sh full      # complete sequences vs GT
  bash scripts/run_benchmark.sh           # all three, one after the other
NEXT
