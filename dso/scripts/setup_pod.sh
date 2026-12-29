#!/usr/bin/env bash
# Set up the DSO-Kosha pipeline on a RunPod GPU pod (Ubuntu, root):
#
#   cd /root
#   git clone -b dso-disk-lightglue-gtsam https://github.com/Prateeth8/Benchmark-VIO.git
#   bash Benchmark-VIO/dso/scripts/setup_pod.sh
#
# 1. system packages DSO needs (Eigen, SuiteSparse, Boost) and a compiler
# 2. a Python environment in <repository>/.venv, pip upgraded
# 3. the Python packages of requirements.txt (GTSAM, kornia, OpenCV, ...)
# 4. the pydso C++ module (DSO + bindings), placed in kosha_dso/
# 5. a check that everything imports and that the GPU is visible
#
# Environment variables:
#   VENV          environment folder (default <repository>/.venv)
#   PYTHON        interpreter to create it from (default python3)
#   CLEAN_VENV=1  do not reuse the image's site-packages (torch is then
#                 downloaded into the environment, about 2.5 GB)
#   JOBS          parallel compile jobs (default: the pod's CPU quota)
#   SKIP_APT=1    do not install system packages
#
# Safe to run again: finished steps are quick the second time. The log goes
# to setup.log next to this folder's CMakeLists.txt.
set -euo pipefail

DSO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_DIR="$(cd "$DSO_DIR/.." && pwd)"
VENV="${VENV:-$REPO_DIR/.venv}"
PYTHON="${PYTHON:-python3}"
LOG="$DSO_DIR/setup.log"
exec > >(tee "$LOG") 2>&1

step() { echo; echo "=== $*"; }
die() { echo; echo "SETUP FAILED: $*" >&2; echo "(log: $LOG)" >&2; exit 1; }

# CPUs this pod may use (the machine's core count is larger than the quota)
cpus=$(nproc)
if [ -r /sys/fs/cgroup/cpu.max ]; then
  read -r q p < /sys/fs/cgroup/cpu.max || true
  if [ "${q:-max}" != "max" ] && [ "${p:-0}" -gt 0 ]; then cpus=$(( q / p )); fi
fi
[ "$cpus" -ge 1 ] || cpus=1
JOBS="${JOBS:-$cpus}"

step "1/5 system packages"
if [ "${SKIP_APT:-0}" = "1" ]; then
  echo "skipped (SKIP_APT=1)"
else
  SUDO=""; [ "$(id -u)" -eq 0 ] || SUDO="sudo"
  export DEBIAN_FRONTEND=noninteractive
  $SUDO apt-get update -y
  $SUDO apt-get install -y --no-install-recommends \
      build-essential git pkg-config \
      libeigen3-dev libsuitesparse-dev libboost-system-dev libboost-thread-dev \
      python3-venv python3-dev \
    || die "apt-get install failed"
fi

step "2/5 Python environment in $VENV"
if [ ! -x "$VENV/bin/python" ]; then
  if [ "${CLEAN_VENV:-0}" = "1" ]; then
    "$PYTHON" -m venv "$VENV" || die "could not create the environment"
  else
    # the image's CUDA build of torch stays usable inside the environment
    "$PYTHON" -m venv --system-site-packages "$VENV" || die "could not create the environment"
  fi
fi
PY="$VENV/bin/python"
"$PY" -m pip install --upgrade pip setuptools wheel || die "could not upgrade pip"
"$PY" --version
"$PY" -m pip --version

step "3/5 Python packages"
# GTSAM first, on its own: its wheels exist for a limited set of Python
# versions, and a clear message is better than a failed resolve of everything.
if ! "$PY" -c "import gtsam" 2>/dev/null; then
  "$PY" -m pip install "gtsam>=4.2" "numpy>=1.24,<2" \
    || "$PY" -m pip install --pre "gtsam>=4.2" \
    || "$PY" -m pip install gtsam-develop \
    || die "no GTSAM wheel for $("$PY" --version) on this platform. Use a pod image with Python 3.10 or 3.11, or build GTSAM from source with -DGTSAM_BUILD_PYTHON=ON."
fi
"$PY" -m pip install -r "$DSO_DIR/requirements.txt" || {
  # a pre-release GTSAM satisfies the code but not the version pin
  grep -v '^gtsam' "$DSO_DIR/requirements.txt" > /tmp/requirements-no-gtsam.txt
  "$PY" -m pip install -r /tmp/requirements-no-gtsam.txt || die "pip install failed"
}

step "4/5 pydso (DSO + Python bindings), $JOBS jobs"
PYBIND11_DIR="$("$PY" -m pybind11 --cmakedir)" || die "pybind11 is not installed"
CMAKE="$VENV/bin/cmake"; [ -x "$CMAKE" ] || CMAKE="cmake"
BUILD="$DSO_DIR/build-pydso"
"$CMAKE" -S "$DSO_DIR" -B "$BUILD" \
    -DBUILD_PYDSO=ON -DCMAKE_BUILD_TYPE=Release \
    -Dpybind11_DIR="$PYBIND11_DIR" \
    -DPython_EXECUTABLE="$PY" -DPYTHON_EXECUTABLE="$PY" \
    -DDSO_MARCH_NATIVE="${DSO_MARCH_NATIVE:-ON}" \
  || die "CMake configuration failed"
"$CMAKE" --build "$BUILD" --target pydso -j "$JOBS" || die "the pydso build failed"
ls -l "$DSO_DIR"/kosha_dso/pydso*.so || die "pydso*.so was not produced"

step "5/5 check"
cd "$DSO_DIR"
"$PY" - <<'PYEOF' || die "the check failed (see above)"
import numpy, scipy, cv2, torch, kornia, gtsam
print(f"numpy {numpy.__version__}, scipy {scipy.__version__}, OpenCV {cv2.__version__}, "
      f"torch {torch.__version__}, kornia {kornia.__version__}, "
      f"GTSAM {getattr(gtsam, '__version__', '?')}")
assert hasattr(cv2, "USAC_MAGSAC"), "this OpenCV build has no MAGSAC++"
from kosha_dso import pydso
print("pydso:", pydso.__file__)
import kosha_dso.backend, kosha_dso.frontend, kosha_dso.pipeline  # noqa: F401
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("WARNING: torch sees no GPU; the front end would run on the CPU (slow)")
PYEOF

cat <<EOF

SETUP FINISHED. Next (from $DSO_DIR):

  source $VENV/bin/activate
  python tests/test_backend_synthetic.py           # back end alone, 1 minute, no data
  bash scripts/smoke_test.sh                       # 300 frames of R_01_easy, every stage
  bash scripts/run_lamaria.sh R_01_easy --max-frames 1000
  bash scripts/run_lamaria.sh                      # R_01_easy R_02_easy R_03_easy, complete
EOF
