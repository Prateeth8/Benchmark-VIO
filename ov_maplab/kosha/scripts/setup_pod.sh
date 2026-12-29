#!/usr/bin/env bash
# One-time setup on a RunPod GPU pod (Ubuntu 20.04 / 22.04 / 24.04, root):
#
#   git clone -b ovmaplab-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git /root/ov_maplab/Benchmark-VIO
#   bash /root/ov_maplab/Benchmark-VIO/ov_maplab/kosha/scripts/setup_pod.sh
#
#   1. system packages (compiler, Eigen, OpenCV, Boost, Ceres),
#   2. Python environment <repo>/ov_maplab/.venv: created, pip upgraded, requirements installed,
#   3. OpenVINS at the commit ov_maplab is tested with, into $DEPS_DIR/src/open_vins,
#      and Ceres 2.1 into $DEPS_DIR/install where Ubuntu ships Ceres >= 2.2
#      (this OpenVINS version uses an interface Ceres 2.2 removed),
#   4. the estimator: kosha/cpp (OpenVINS + src/kosha_serial_msckf.cpp, no ROS)
#      -> $DEPS_DIR/build/kosha_serial_msckf, linked as kosha/bin/kosha_serial_msckf.
#
# Neither ROS nor maplab is installed: the benchmark runs the OpenVINS
# estimator of ov_maplab on its own (see kosha/README.md for the maplab part).
#
# Every step is skipped when its result exists, so the script can be run again
# after a failure and continues there. The full log is <repo>/ov_maplab/setup.log.
#
# Environment variables:
#   VENV       Python environment (default <repo>/ov_maplab/.venv)
#   DEPS_DIR   OpenVINS sources, Ceres, build folder
#              (default /workspace/prateeth/benchmark-vio-build/ov_maplab, so that
#              it survives a pod restart; without /workspace:
#              <repo>/../benchmark-vio-build/ov_maplab)
#   JOBS       parallel compile jobs (default: number of CPUs, at most 16)
#
# Note: RunPod wipes /root when a pod restarts. The repository and .venv then
# have to be set up again (same two commands); the build in /workspace is reused.
set -euo pipefail

KOSHA="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OVMAPLAB="$(cd "$KOSHA/.." && pwd)"
REPO="$(cd "$OVMAPLAB/.." && pwd)"
VENV="${VENV:-$OVMAPLAB/.venv}"
if [ -z "${DEPS_DIR:-}" ]; then
  if [ -d /workspace/prateeth ]; then DEPS_DIR=/workspace/prateeth/benchmark-vio-build/ov_maplab
  elif [ -d /workspace ]; then DEPS_DIR=/workspace/benchmark-vio-build/ov_maplab
  else DEPS_DIR="$(dirname "$REPO")/benchmark-vio-build/ov_maplab"; fi
fi
PREFIX="$DEPS_DIR/install"
SRC="$DEPS_DIR/src"
BUILD="$DEPS_DIR/build"
CPUS="$(nproc)"
JOBS="${JOBS:-$(( CPUS > 16 ? 16 : CPUS ))}"
# the commit ov_maplab's ReadMe names as last tested (OpenVINS v2.7)
OPENVINS_COMMIT=4534a2f32d4763bdc8c95121b3292c7423e12aca
CERES_VERSION=2.1.0

exec > >(tee "$OVMAPLAB/setup.log") 2>&1
echo "repository:   $REPO"
echo "environment:  $VENV"
echo "dependencies: $DEPS_DIR"
echo "jobs:         $JOBS"

# CMake 4 rejects projects that declare compatibility with CMake < 3.5.
export CMAKE_POLICY_VERSION_MINIMUM=3.5

SUDO=""
[ "$(id -u)" -eq 0 ] || SUDO="sudo"

echo "==> 1/4 system packages"
export DEBIAN_FRONTEND=noninteractive
$SUDO apt-get update
$SUDO apt-get install -y --no-install-recommends \
  ca-certificates git wget pkg-config build-essential cmake \
  python3 python3-venv python3-dev python3-pip \
  libeigen3-dev libopencv-dev \
  libboost-system-dev libboost-filesystem-dev libboost-thread-dev \
  libboost-date-time-dev libboost-math-dev \
  libgoogle-glog-dev libgflags-dev libsuitesparse-dev libatlas-base-dev
# Ceres from Ubuntu if it is older than 2.2 (20.04: 1.14, 22.04: 2.0), else from source below
CERES_CANDIDATE="$(apt-cache policy libceres-dev | awk '/Candidate:/ {print $2}')"
CERES_FROM_SOURCE=1
if [ -n "$CERES_CANDIDATE" ] && [ "$CERES_CANDIDATE" != "(none)" ] \
   && dpkg --compare-versions "$CERES_CANDIDATE" lt 2.2; then
  $SUDO apt-get install -y --no-install-recommends libceres-dev
  CERES_FROM_SOURCE=0
  echo "Ceres: Ubuntu package $CERES_CANDIDATE"
fi

echo "==> 2/4 Python environment"
if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r "$KOSHA/requirements.txt"
python - <<'PYEOF'
import cv2, kornia, torch
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available(),
      "| kornia", kornia.__version__, "| opencv", cv2.__version__)
assert hasattr(cv2, "USAC_MAGSAC"), "this OpenCV has no MAGSAC++ (need >= 4.5)"
if not torch.cuda.is_available():
    print("WARNING: torch does not see a GPU; the front end would run on the CPU (slow)")
PYEOF

echo "==> 3/4 OpenVINS sources and Ceres (in $DEPS_DIR)"
mkdir -p "$SRC" "$PREFIX"
OPENVINS_DIR="$SRC/open_vins"
if [ "$(git -C "$OPENVINS_DIR" rev-parse HEAD 2>/dev/null || true)" != "$OPENVINS_COMMIT" ]; then
  echo "--- OpenVINS $OPENVINS_COMMIT"
  rm -rf "$OPENVINS_DIR"
  mkdir -p "$OPENVINS_DIR"
  git -C "$OPENVINS_DIR" init -q
  git -C "$OPENVINS_DIR" remote add origin https://github.com/rpng/open_vins.git
  # one commit, without the large documentation images
  if ! git -C "$OPENVINS_DIR" fetch -q --depth 1 --filter=blob:limit=300k origin "$OPENVINS_COMMIT"; then
    git -C "$OPENVINS_DIR" fetch -q origin
  fi
  git -C "$OPENVINS_DIR" checkout -q "$OPENVINS_COMMIT"
fi
echo "OpenVINS: $(git -C "$OPENVINS_DIR" rev-parse --short HEAD) in $OPENVINS_DIR"

if [ "$CERES_FROM_SOURCE" = 1 ]; then
  if [ ! -f "$PREFIX/lib/cmake/Ceres/CeresConfig.cmake" ]; then
    echo "--- Ceres $CERES_VERSION (Ubuntu offers ${CERES_CANDIDATE:-no package})"
    if [ ! -d "$SRC/ceres-solver-$CERES_VERSION" ]; then
      wget -q "https://github.com/ceres-solver/ceres-solver/archive/refs/tags/$CERES_VERSION.tar.gz" -O "$SRC/ceres.tar.gz"
      tar -xzf "$SRC/ceres.tar.gz" -C "$SRC" && rm "$SRC/ceres.tar.gz"
    fi
    cmake -S "$SRC/ceres-solver-$CERES_VERSION" -B "$SRC/ceres-solver-$CERES_VERSION/build" \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_INSTALL_LIBDIR=lib \
      -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF -DUSE_CUDA=OFF
    cmake --build "$SRC/ceres-solver-$CERES_VERSION/build" -j "$JOBS"
    cmake --install "$SRC/ceres-solver-$CERES_VERSION/build"
  fi
  echo "Ceres: $CERES_VERSION in $PREFIX"
fi

echo "==> 4/4 estimator (OpenVINS + Kosha front-end reader, no ROS)"
cmake -S "$KOSHA/cpp" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DOPENVINS_DIR="$OPENVINS_DIR" -DCMAKE_PREFIX_PATH="$PREFIX"
cmake --build "$BUILD" -j "$JOBS"
mkdir -p "$KOSHA/bin"
ln -sfn "$BUILD/kosha_serial_msckf" "$KOSHA/bin/kosha_serial_msckf"
# without arguments the program prints its usage
USAGE="$("$KOSHA/bin/kosha_serial_msckf" 2>&1 || true)"
case "$USAGE" in
  *usage:*) echo "kosha_serial_msckf OK ($BUILD)";;
  *) echo "kosha_serial_msckf does not start:" >&2; echo "$USAGE" >&2; exit 1;;
esac

echo
echo "SETUP OK"
echo "  source $VENV/bin/activate"
echo "  cd $KOSHA"
echo "  bash scripts/run_benchmark.sh smoke     # 300 frames, checks every stage"
echo "  bash scripts/run_benchmark.sh small     # 1000 frames of R_01_easy vs ground truth"
echo "  bash scripts/run_benchmark.sh full      # R_01_easy, R_02_easy, R_03_easy vs ground truth"
