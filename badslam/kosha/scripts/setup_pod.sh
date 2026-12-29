#!/usr/bin/env bash
# One-time setup on a RunPod GPU pod (Ubuntu, CUDA toolkit with nvcc, root):
#
#   git clone -b badslam-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git /root/Benchmark-VIO
#   bash /root/Benchmark-VIO/badslam/kosha/scripts/setup_pod.sh
#
#   1. system packages,
#   2. Python environment <repo>/badslam/.venv: created, pip upgraded, requirements installed,
#   3. BAD SLAM's C++ dependencies that Ubuntu does not package in a usable
#      version: OpenCV 3.4, DLib (dorian3d), OpenGV, g2o  (versions as in
#      BAD SLAM's own Dockerfile), installed into $DEPS_DIR,
#   4. BAD SLAM itself -> <repo>/badslam/build/applications/badslam/badslam.
#
# Every step is skipped when its result exists, so the script can be run again
# after a failure and continues there. The full log is <repo>/badslam/setup.log.
#
# Environment variables:
#   VENV       Python environment          (default <repo>/badslam/.venv)
#   DEPS_DIR   sources + install prefix of the C++ dependencies
#              (default /workspace/prateeth/benchmark-vio-build/badslam, so that
#              it survives a pod restart; without /workspace:
#              <repo>/../benchmark-vio-build/badslam)
#   CUDA_ARCH  e.g. sm_86 (default: from the GPU's compute capability)
#   JOBS       parallel compile jobs       (default: number of CPUs, at most 16)
#
# Note: RunPod wipes /root when a pod restarts. The repository and .venv then
# have to be set up again; the dependencies in /workspace are reused.
set -euo pipefail

KOSHA="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BADSLAM="$(cd "$KOSHA/.." && pwd)"
REPO="$(cd "$BADSLAM/.." && pwd)"
VENV="${VENV:-$BADSLAM/.venv}"
if [ -z "${DEPS_DIR:-}" ]; then
  if [ -d /workspace/prateeth ]; then DEPS_DIR=/workspace/prateeth/benchmark-vio-build/badslam
  elif [ -d /workspace ]; then DEPS_DIR=/workspace/benchmark-vio-build/badslam
  else DEPS_DIR="$(dirname "$REPO")/benchmark-vio-build/badslam"; fi
fi
PREFIX="$DEPS_DIR/install"
SRC="$DEPS_DIR/src"
CPUS="$(nproc)"
JOBS="${JOBS:-$(( CPUS > 16 ? 16 : CPUS ))}"

exec > >(tee "$BADSLAM/setup.log") 2>&1
echo "repository:   $REPO"
echo "environment:  $VENV"
echo "dependencies: $DEPS_DIR"
echo "jobs:         $JOBS"

# CMake 4 rejects projects that declare compatibility with CMake < 3.5, which
# the older dependencies do. Ignored by older CMake versions.
export CMAKE_POLICY_VERSION_MINIMUM=3.5

SUDO=""
[ "$(id -u)" -eq 0 ] || SUDO="sudo"

echo "==> 1/4 system packages"
export DEBIAN_FRONTEND=noninteractive
$SUDO apt-get update
$SUDO apt-get install -y --no-install-recommends \
  ca-certificates git wget curl unzip pkg-config build-essential cmake \
  python3 python3-venv python3-dev python3-pip \
  libeigen3-dev libsuitesparse-dev zlib1g-dev \
  libboost-filesystem-dev libboost-serialization-dev libboost-system-dev \
  libgl1-mesa-dev libglu1-mesa-dev libglew-dev libx11-dev \
  qtbase5-dev libqt5opengl5-dev libqt5x11extras5-dev \
  libjpeg-dev libpng-dev libtiff-dev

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
if not torch.cuda.is_available():
    print("WARNING: torch does not see a GPU; the front end would run on the CPU (slow)")
PYEOF

echo "==> CUDA toolkit"
if ! command -v nvcc >/dev/null 2>&1 && [ -x /usr/local/cuda/bin/nvcc ]; then
  export PATH="/usr/local/cuda/bin:$PATH"
fi
if ! command -v nvcc >/dev/null 2>&1; then
  echo "nvcc was not found. BAD SLAM is CUDA code and needs the CUDA toolkit" >&2
  echo "(a '-devel' image; '-runtime' images have the libraries only)." >&2
  exit 1
fi
nvcc --version | tail -n 2
if [ -z "${CUDA_ARCH:-}" ]; then
  cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' .')" || cap=""
  if [[ "$cap" =~ ^[0-9]+$ ]]; then
    CUDA_ARCH="sm_$cap"
  else
    echo "Could not read the GPU's compute capability; set CUDA_ARCH, e.g." >&2
    echo "  CUDA_ARCH=sm_86 bash $0     (RTX 30xx / A4000-A6000: sm_86, RTX 40xx / L4 / L40: sm_89, A100: sm_80)" >&2
    exit 1
  fi
fi
echo "CUDA architecture: $CUDA_ARCH"

mkdir -p "$SRC" "$PREFIX"
# All C++ code that exchanges Eigen objects must agree on the instruction set:
# OpenGV always uses -march=native, so everything else does too (BAD SLAM README).
NATIVE="-march=native"

echo "==> 3/4 C++ dependencies (in $DEPS_DIR)"

# --- OpenCV 3.4 (BAD SLAM and DLib do not build against OpenCV 4) -------------
OPENCV_VERSION=3.4.20
if [ ! -f "$PREFIX/share/OpenCV/OpenCVConfig.cmake" ]; then
  echo "--- OpenCV $OPENCV_VERSION"
  if [ ! -d "$SRC/opencv-$OPENCV_VERSION" ]; then
    wget -q "https://github.com/opencv/opencv/archive/$OPENCV_VERSION.tar.gz" -O "$SRC/opencv.tar.gz"
    tar -xzf "$SRC/opencv.tar.gz" -C "$SRC" && rm "$SRC/opencv.tar.gz"
  fi
  cmake -S "$SRC/opencv-$OPENCV_VERSION" -B "$SRC/opencv-$OPENCV_VERSION/build" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
    -DBUILD_LIST=core,imgproc,imgcodecs,highgui,features2d,calib3d,flann \
    -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_DOCS=OFF \
    -DBUILD_opencv_apps=OFF -DBUILD_JAVA=OFF -DBUILD_opencv_python2=OFF -DBUILD_opencv_python3=OFF \
    -DWITH_CUDA=OFF -DWITH_OPENCL=OFF -DWITH_IPP=OFF -DWITH_ITT=OFF -DWITH_FFMPEG=OFF \
    -DWITH_GSTREAMER=OFF -DWITH_GTK=OFF -DWITH_QT=OFF -DWITH_V4L=OFF -DWITH_1394=OFF \
    -DWITH_PROTOBUF=OFF -DWITH_WEBP=OFF -DWITH_JASPER=OFF -DWITH_OPENEXR=OFF \
    -DENABLE_PRECOMPILED_HEADERS=OFF
  cmake --build "$SRC/opencv-$OPENCV_VERSION/build" -j"$JOBS"
  cmake --install "$SRC/opencv-$OPENCV_VERSION/build" >/dev/null
fi
OPENCV_DIR="$PREFIX/share/OpenCV"

clone_at() {  # <url> <dir> <commit>
  if [ ! -d "$2/.git" ]; then
    git clone "$1" "$2"
  fi
  git -C "$2" checkout -q "$3"
}

# --- DLib (dorian3d; used by the loop detector) --------------------------------
if [ ! -f "$PREFIX/.dlib_done" ]; then
  echo "--- DLib"
  clone_at https://github.com/dorian3d/DLib.git "$SRC/DLib" b6c28fb
  cmake -S "$SRC/DLib" -B "$SRC/DLib/build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PREFIX" -DOpenCV_DIR="$OPENCV_DIR" -DCMAKE_CXX_FLAGS="$NATIVE"
  cmake --build "$SRC/DLib/build" -j"$JOBS"
  cmake --install "$SRC/DLib/build" >/dev/null
  touch "$PREFIX/.dlib_done"
fi

# --- OpenGV (relative pose for loop closures) -----------------------------------
if [ ! -f "$PREFIX/.opengv_done" ]; then
  echo "--- OpenGV (slow to compile)"
  clone_at https://github.com/laurentkneip/opengv.git "$SRC/opengv" 91f4b19
  cmake -S "$SRC/opengv" -B "$SRC/opengv/build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PREFIX" -DBUILD_TESTS=OFF -DCMAKE_CXX_FLAGS="$NATIVE"
  cmake --build "$SRC/opengv/build" -j"$(( JOBS > 8 ? 8 : JOBS ))"   # memory hungry
  cmake --install "$SRC/opengv/build" >/dev/null
  touch "$PREFIX/.opengv_done"
fi

# --- g2o (pose graph optimization for loop closures) -------------------------------
if [ ! -f "$PREFIX/.g2o_done" ]; then
  echo "--- g2o"
  clone_at https://github.com/RainerKuemmerle/g2o.git "$SRC/g2o" b1ba729
  cmake -S "$SRC/g2o" -B "$SRC/g2o/build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PREFIX" -DBUILD_WITH_MARCH_NATIVE=ON \
    -DG2O_BUILD_APPS=OFF -DG2O_BUILD_EXAMPLES=OFF -DG2O_USE_OPENGL=OFF
  cmake --build "$SRC/g2o/build" -j"$JOBS"
  cmake --install "$SRC/g2o/build" >/dev/null
  touch "$PREFIX/.g2o_done"
fi

echo "==> 4/4 BAD SLAM"
BUILD="$BADSLAM/build"
CXXFLAGS="$NATIVE" cmake -S "$BADSLAM" -B "$BUILD" -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_PREFIX_PATH="$PREFIX" -DOpenCV_DIR="$OPENCV_DIR" \
  -DCMAKE_CUDA_FLAGS="-arch=$CUDA_ARCH"
cmake --build "$BUILD" --target badslam -j"$JOBS"

BIN="$BUILD/applications/badslam/badslam"
[ -x "$BIN" ] || { echo "the build finished without $BIN" >&2; exit 1; }
if ldd "$BIN" | grep -q "not found"; then
  echo "badslam has unresolved libraries:" >&2
  ldd "$BIN" | grep "not found" >&2
  exit 1
fi
echo "badslam OK: $BIN"

cat <<EOT

Done. Next:
  source $VENV/bin/activate
  cd $KOSHA
  bash scripts/run_benchmark.sh smoke     # 200 frames of R_01_easy, checks every stage
  bash scripts/run_benchmark.sh small     # 1000 frames of R_01_easy
  bash scripts/run_benchmark.sh full      # R_01_easy, R_02_easy, R_03_easy, compared with GT
EOT
