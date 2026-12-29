#!/usr/bin/env bash
# One-time setup on a RunPod GPU pod (Ubuntu, root):
#
#   git clone -b okvis-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git /root/Benchmark-VIO
#   bash /root/Benchmark-VIO/okvis/kosha/scripts/setup_pod.sh
#
#   1. system packages (compiler, CMake, glog, SuiteSparse, OpenCV, Boost headers),
#   2. Python environment <repo>/okvis/.venv: created, pip upgraded, requirements installed,
#   3. Eigen 3.3.7 (headers only) into $DEPS_DIR/install: the Eigen generation
#      OKVIS, its ceres 1.9 and its OpenGV were written for,
#   4. OKVIS without BRISK and without the display app, plus okvis_app_kosha
#      -> <repo>/okvis/build/okvis_app_kosha. CMake downloads and builds ceres
#      1.9 and OpenGV on the way (as upstream OKVIS does).
#
# Every step is skipped or continued when its result exists, so the script can
# be run again after a failure. The full log is <repo>/okvis/setup.log.
#
# Environment variables:
#   VENV          Python environment (default <repo>/okvis/.venv)
#   VENV_SYSTEM_SITE=1  let the environment see the image's Python packages
#                 (a RunPod PyTorch image ships torch; saves its download)
#   DEPS_DIR      Eigen and the OKVIS build tree (default
#                 /workspace/prateeth/benchmark-vio-build/okvis, so that the
#                 build survives a pod restart; without /workspace:
#                 <repo>/../benchmark-vio-build/okvis)
#   SYSTEM_EIGEN=1  use the Eigen of the distribution instead of 3.3.7
#   CERES_GIT     repository of ceres (default: the GitHub mirror)
#   JOBS          parallel compile jobs (default: number of CPUs, at most 8;
#                 OpenGV needs about 2 GB of memory per job)
#
# Note: RunPod wipes /root when a pod restarts. The repository and .venv then
# have to be set up again; the build in /workspace is reused (minutes).
set -euo pipefail

KOSHA="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OKVIS="$(cd "$KOSHA/.." && pwd)"
REPO="$(cd "$OKVIS/.." && pwd)"
VENV="${VENV:-$OKVIS/.venv}"
if [ -z "${DEPS_DIR:-}" ]; then
  if [ -d /workspace/prateeth ]; then DEPS_DIR=/workspace/prateeth/benchmark-vio-build/okvis
  elif [ -d /workspace ]; then DEPS_DIR=/workspace/benchmark-vio-build/okvis
  else DEPS_DIR="$(dirname "$REPO")/benchmark-vio-build/okvis"; fi
fi
PREFIX="$DEPS_DIR/install"
SRC="$DEPS_DIR/src"
BUILD="$DEPS_DIR/build"
CPUS="$(nproc)"
JOBS="${JOBS:-$(( CPUS > 8 ? 8 : CPUS ))}"
CERES_GIT="${CERES_GIT:-https://github.com/ceres-solver/ceres-solver.git}"

exec > >(tee "$OKVIS/setup.log") 2>&1
echo "repository:   $REPO ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?'))"
echo "environment:  $VENV"
echo "dependencies: $DEPS_DIR"
echo "jobs:         $JOBS"

# CMake 4 rejects projects that declare compatibility with CMake < 3.5, which
# OKVIS, ceres 1.9 and OpenGV do. Ignored by older CMake versions.
export CMAKE_POLICY_VERSION_MINIMUM=3.5

SUDO=""
[ "$(id -u)" -eq 0 ] || SUDO="sudo"

echo "==> 1/4 system packages"
export DEBIAN_FRONTEND=noninteractive
$SUDO apt-get update
$SUDO apt-get install -y --no-install-recommends \
  ca-certificates git wget curl unzip patch pkg-config build-essential cmake \
  python3 python3-venv python3-dev python3-pip \
  libgoogle-glog-dev libgflags-dev libsuitesparse-dev libblas-dev liblapack-dev \
  libopencv-dev libboost-dev
echo "compiler: $(g++ --version | head -n 1); $(cmake --version | head -n 1)"
echo "OpenCV:   $(pkg-config --modversion opencv4 2>/dev/null || echo 'not reported by pkg-config')"

echo "==> 2/4 Python environment"
if [ ! -x "$VENV/bin/python" ]; then
  if [ "${VENV_SYSTEM_SITE:-0}" = 1 ]; then
    python3 -m venv --system-site-packages "$VENV"
  else
    python3 -m venv "$VENV"
  fi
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

mkdir -p "$SRC" "$PREFIX" "$BUILD"

echo "==> 3/4 Eigen"
EIGEN_ARGS=()
if [ "${SYSTEM_EIGEN:-0}" = 1 ]; then
  $SUDO apt-get install -y --no-install-recommends libeigen3-dev
  EIGEN_ARGS=(-DEIGEN_INCLUDE_DIR=/usr/include/eigen3)
  echo "using the distribution's Eigen"
else
  EIGEN_VERSION=3.3.7
  if [ ! -f "$PREFIX/include/eigen3/signature_of_eigen3_matrix_library" ]; then
    if [ ! -d "$SRC/eigen-$EIGEN_VERSION" ]; then
      wget -q "https://gitlab.com/libeigen/eigen/-/archive/$EIGEN_VERSION/eigen-$EIGEN_VERSION.tar.gz" \
        -O "$SRC/eigen.tar.gz"
      tar -xzf "$SRC/eigen.tar.gz" -C "$SRC" && rm "$SRC/eigen.tar.gz"
    fi
    # header-only: copying the headers is the installation
    mkdir -p "$PREFIX/include/eigen3"
    cp -r "$SRC/eigen-$EIGEN_VERSION/Eigen" "$SRC/eigen-$EIGEN_VERSION/unsupported" \
          "$SRC/eigen-$EIGEN_VERSION/signature_of_eigen3_matrix_library" "$PREFIX/include/eigen3/"
  fi
  EIGEN_ARGS=(-DEIGEN_INCLUDE_DIR="$PREFIX/include/eigen3")
  echo "Eigen $EIGEN_VERSION in $PREFIX/include/eigen3"
fi

echo "==> 4/4 OKVIS (ceres 1.9 and OpenGV are downloaded and built first; 15-30 minutes)"
# -DGLOG_USE_GLOG_EXPORT: needed by glog >= 0.7 when it is found without its
# CMake package (as the find script of OKVIS does); unused by older glog.
cmake -S "$OKVIS" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DOKVIS_USE_BRISK=OFF -DBUILD_APPS=OFF -DBUILD_TESTS=OFF -DBUILD_KOSHA_APP=ON \
  -DCERES_GIT_REPOSITORY="$CERES_GIT" -DN_CORES="$JOBS" \
  -DCMAKE_CXX_FLAGS="-DGLOG_USE_GLOG_EXPORT" \
  "${EIGEN_ARGS[@]}"
cmake --build "$BUILD" --target okvis_app_kosha -j"$JOBS"

BIN="$BUILD/okvis_app_kosha"
[ -x "$BIN" ] || { echo "the build finished without $BIN" >&2; exit 1; }
if ldd "$BIN" | grep -q "not found"; then
  echo "okvis_app_kosha has unresolved libraries:" >&2
  ldd "$BIN" | grep "not found" >&2
  exit 1
fi
# the runner looks for the program inside the repository
mkdir -p "$OKVIS/build"
cp -f "$BIN" "$OKVIS/build/okvis_app_kosha"
usage="$("$OKVIS/build/okvis_app_kosha" 2>&1 || true)"   # without arguments: prints its usage
grep -q "Usage" <<<"$usage" || { echo "okvis_app_kosha does not start: $usage" >&2; exit 1; }
echo "okvis_app_kosha OK: $OKVIS/build/okvis_app_kosha"

cat <<EOT

Done. Next:
  source $VENV/bin/activate
  cd $KOSHA
  bash scripts/run_benchmark.sh smoke     # 200 frames of R_01_easy, checks every stage
  bash scripts/run_benchmark.sh small     # 1000 frames of R_01_easy, compared with GT
  bash scripts/run_benchmark.sh full      # R_01_easy, R_02_easy, R_03_easy, compared with GT
EOT
