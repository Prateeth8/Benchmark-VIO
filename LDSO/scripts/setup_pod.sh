#!/usr/bin/env bash
# Set up the LDSO-Kosha pipeline on a RunPod GPU pod (Ubuntu, root):
#
#   mkdir -p /root/ldso && cd /root/ldso
#   git clone -b ldso-disk-lightglue-gtsam https://github.com/Prateeth8/Benchmark-VIO.git
#   bash Benchmark-VIO/LDSO/scripts/setup_pod.sh
#
# 1. a Python environment in <repository>/.venv, pip upgraded
# 2. the Python packages of requirements.txt (GTSAM, kornia, OpenCV, ...)
# 3. a check that everything imports, that the GPU is visible and that the
#    DISK and LightGlue weights can be loaded (downloads them once)
# 4. the CPU-only tests of the back end (synthetic data, about a minute)
#
# Nothing is compiled. Environment variables:
#   VENV          environment folder (default <repository>/.venv)
#   PYTHON        interpreter to create it from (default python3)
#   CLEAN_VENV=1  do not reuse the image's site-packages (torch is then
#                 downloaded into the environment, about 2.5 GB)
#   SKIP_TESTS=1  skip step 4
#
# Safe to run again. The log goes to LDSO/setup.log.
#
# Note: /root is wiped when a RunPod pod restarts; run this script again after
# a restart. Data and results stay under /workspace.
set -euo pipefail

LDSO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_DIR="$(cd "$LDSO_DIR/.." && pwd)"
VENV="${VENV:-$REPO_DIR/.venv}"
PYTHON="${PYTHON:-python3}"
LOG="$LDSO_DIR/setup.log"
exec > >(tee "$LOG") 2>&1

step() { echo; echo "=== $*"; }
die() { echo; echo "SETUP FAILED: $*" >&2; echo "(log: $LOG)" >&2; exit 1; }

step "1/4 Python environment in $VENV"
if [ ! -x "$VENV/bin/python" ]; then
  if ! "$PYTHON" -c "import venv, ensurepip" 2>/dev/null; then
    echo "python3-venv is missing; installing it"
    SUDO=""; [ "$(id -u)" -eq 0 ] || SUDO="sudo"
    export DEBIAN_FRONTEND=noninteractive
    $SUDO apt-get update -y && $SUDO apt-get install -y --no-install-recommends python3-venv \
      || die "could not install python3-venv"
  fi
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

step "2/4 Python packages"
"$PY" -m pip install -r "$LDSO_DIR/requirements.txt" || die "pip install failed"

step "3/4 imports, GPU, network weights"
cd "$LDSO_DIR"
"$PY" - <<'PYEOF' || die "the import check failed (see above)"
import cv2, gtsam, kornia, numpy, scipy, torch
from kosha_ldso import gtsam_compat  # fails if the fixed-lag smoothers are missing
print("torch", torch.__version__, "| kornia", kornia.__version__, "| opencv", cv2.__version__,
      "| numpy", numpy.__version__, "| gtsam", getattr(gtsam, "__version__", "?"))
assert hasattr(cv2, "USAC_MAGSAC"), "this OpenCV build has no MAGSAC++ (USAC)"
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("WARNING: no CUDA device visible; the front end would run on the CPU (slow)")
from kosha_ldso.frontend import _load_pretrained
import kornia.feature as KF
_load_pretrained(lambda: KF.DISK.from_pretrained("depth"))
_load_pretrained(lambda: KF.LightGlue("disk"))
print("DISK and LightGlue weights loaded")
PYEOF

step "4/4 CPU tests of the back end (synthetic data)"
if [ "${SKIP_TESTS:-0}" = "1" ]; then
  echo "skipped (SKIP_TESTS=1)"
else
  "$PY" -m pytest tests -q -p no:cacheprovider || die "the tests failed"
fi

cat <<MSG

SETUP OK. Next:
  cd $LDSO_DIR
  bash scripts/smoke_test.sh                               # simple test (200 frames)
  bash scripts/run_lamaria.sh R_01_easy --max-frames 1000  # 1000-frame test
  bash scripts/run_lamaria.sh                              # R_01_easy R_02_easy R_03_easy, complete
MSG
