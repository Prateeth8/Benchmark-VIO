#!/usr/bin/env bash
# One-time setup on a RunPod GPU pod (Ubuntu 22.04 or newer, root):
#
#   mkdir -p /root/openvio
#   git clone -b openvio-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git /root/openvio/Benchmark-VIO
#   bash /root/openvio/Benchmark-VIO/openvio/kosha/scripts/setup_pod.sh
#
#   1. system packages (compiler, CMake, OpenCV, Eigen, libpng, BLAS/LAPACK, unzip, wget),
#   2. Python environment /root/openvio/venv: created with python3, pip upgraded, requirements installed,
#      DISK and LightGlue weights downloaded (kornia),
#   3. OpenVIO -> <repo>/openvio/build/bin/vio (Ceres and spdlog are in thirdparty/),
#   4. repositories and weights of Efficient LoFTR, OANet and RAFT, and the Kalibr sources
#      (scripts/get_weights.sh; a failed download there does not undo steps 1-3).
#
# Every step is skipped when its result exists, so the script can be run again
# after a failure. The full log is <repo>/openvio/setup.log.
#
# Environment variables:
#   VENV       Python environment     (default /root/openvio/venv)
#   BUILD_DIR  OpenVIO build folder   (default <repo>/openvio/build, where run_openvio.py looks for bin/vio)
#   JOBS       parallel compile jobs  (default: number of CPUs, at most 16)
#   REBUILD=1  configure and build OpenVIO again
#
# Note: RunPod wipes /root when a pod restarts. The clone, the environment and
# the build then have to be made again (about ten minutes); data, weights and
# results live under /workspace.
set -euo pipefail

KOSHA="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OPENVIO="$(cd "$KOSHA/.." && pwd)"
VENV="${VENV:-/root/openvio/venv}"
BUILD_DIR="${BUILD_DIR:-$OPENVIO/build}"
CPUS="$(nproc)"
JOBS="${JOBS:-$(( CPUS > 16 ? 16 : CPUS ))}"

exec > >(tee "$OPENVIO/setup.log") 2>&1
echo "openvio:     $OPENVIO"
echo "environment: $VENV"
echo "build:       $BUILD_DIR"
echo "jobs:        $JOBS"

SUDO=""
[ "$(id -u)" -eq 0 ] || SUDO="sudo"

echo "==> 1/4 system packages"
export DEBIAN_FRONTEND=noninteractive
$SUDO apt-get update
$SUDO apt-get install -y --no-install-recommends \
  ca-certificates git build-essential cmake pkg-config unzip wget \
  python3 python3-venv python3-dev python3-pip \
  libopencv-dev libpng-dev libeigen3-dev \
  libgoogle-glog-dev libgflags-dev libblas-dev liblapack-dev

# OpenVIO needs Eigen >= 3.4 (Ubuntu 22.04 and newer) and OpenCV 4.
eigen="$(pkg-config --modversion eigen3 2>/dev/null || echo 0)"
if [ "$(printf '%s\n' 3.4 "$eigen" | sort -V | head -n 1)" != "3.4" ]; then
  echo "Eigen $eigen was found; OpenVIO needs Eigen >= 3.4 (Ubuntu 22.04 or newer)." >&2
  exit 1
fi
echo "Eigen $eigen, OpenCV $(pkg-config --modversion opencv4 2>/dev/null || echo '?'), $(cmake --version | head -n 1)"

echo "==> 2/4 Python environment"
if [ ! -x "$VENV/bin/python" ]; then
  mkdir -p "$(dirname "$VENV")"
  python3 -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r "$KOSHA/requirements.txt"
# Versions, GPU, and the DISK / LightGlue weights (downloaded once into the torch cache)
( cd "$KOSHA" && python - <<'PYEOF'
import cv2, kornia, torch
import kornia.feature as KF
from kosha_openvio.frontend import _load_pretrained

print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available(),
      "| kornia", kornia.__version__, "| opencv", cv2.__version__)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("WARNING: torch does not see a GPU; the front end would run on the CPU (slow)")
if not hasattr(cv2, "USAC_MAGSAC"):
    raise SystemExit("this OpenCV has no MAGSAC++ (cv2.USAC_MAGSAC)")
_load_pretrained(lambda: KF.DISK.from_pretrained("depth"))
_load_pretrained(lambda: KF.LightGlue("disk"))
print("DISK and LightGlue weights: ok")
PYEOF
)

echo "==> 3/4 OpenVIO"
if [ "${REBUILD:-0}" = 1 ] || [ ! -x "$BUILD_DIR/bin/vio" ]; then
  # TBB and SuiteSparse off, as in OpenVIO's own build.sh (the bundled Ceres then needs neither)
  cmake -S "$OPENVIO" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DTBB_FOUND=FALSE -DSUITESPARSE=OFF
  cmake --build "$BUILD_DIR" --target vio_main -j "$JOBS"
fi
if ! "$BUILD_DIR/bin/vio" help | grep -q -- "--map_path"; then
  echo "$BUILD_DIR/bin/vio does not know --map_path: it was built from older sources." >&2
  echo "Run again with REBUILD=1." >&2
  exit 1
fi
echo "vio: $BUILD_DIR/bin/vio"

echo "==> 4/4 repositories and weights of Efficient LoFTR, OANet, RAFT"
WEIGHTS_NOTE=""
PYTHON="$VENV/bin/python" bash "$KOSHA/scripts/get_weights.sh" \
  || WEIGHTS_NOTE=" EXCEPT some weights (see the list above, then run scripts/get_weights.sh again)"

cat <<EOF

Setup finished$WEIGHTS_NOTE. Next:
  source $VENV/bin/activate
  cd $KOSHA
  python prepare_data.py all                 # TUM-VI bags and EuRoC zips -> ASL folders (once)
  bash scripts/run_benchmark.sh smoke        # 400 frames of LaMAria R_01_easy with every front end
  bash scripts/run_benchmark.sh all          # every front end on every dataset
EOF
