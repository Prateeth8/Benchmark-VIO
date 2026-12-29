#!/usr/bin/env bash
# One-time setup on a RunPod GPU pod (Ubuntu, root):
#
#   git clone -b kimera-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git /root/Benchmark-VIO
#   bash /root/Benchmark-VIO/Kimera-VIO/kosha/scripts/setup_pod.sh
#
#   1. system packages (compiler, Boost, Eigen, OpenCV, glog, gflags, ...),
#   2. Python environment <repo>/Kimera-VIO/.venv: created, pip upgraded,
#      requirements installed,
#   3. Kimera's C++ dependencies that Ubuntu does not package: GTSAM 4.2,
#      OpenGV, DBoW2, Kimera-RPGO (versions and options of Kimera's own
#      Dockerfile), installed into $DEPS_DIR/install,
#   4. Kimera-VIO itself -> <repo>/Kimera-VIO/build/stereoVIOEuroc.
#
# Every step is skipped when its result exists, so the script can be run again
# after a failure and continues there. The full log is
# <repo>/Kimera-VIO/setup.log. Nothing here needs the GPU.
#
# Environment variables:
#   VENV       Python environment          (default <repo>/Kimera-VIO/.venv)
#   DEPS_DIR   sources + install prefix of the C++ dependencies
#              (default /workspace/prateeth/benchmark-vio-build/kimera, so that
#              it survives a pod restart; without /workspace:
#              <repo>/../benchmark-vio-build/kimera)
#   JOBS       parallel compile jobs       (default: number of CPUs, at most 16)
#
# Note: RunPod wipes /root and the system packages when a pod restarts. Run
# this script again then: the dependencies in /workspace are reused, only the
# packages, the environment and Kimera itself are redone.
set -euo pipefail

KOSHA="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KIMERA="$(cd "$KOSHA/.." && pwd)"
REPO="$(cd "$KIMERA/.." && pwd)"
VENV="${VENV:-$KIMERA/.venv}"
if [ -z "${DEPS_DIR:-}" ]; then
  if [ -d /workspace/prateeth ]; then DEPS_DIR=/workspace/prateeth/benchmark-vio-build/kimera
  elif [ -d /workspace ]; then DEPS_DIR=/workspace/benchmark-vio-build/kimera
  else DEPS_DIR="$(dirname "$REPO")/benchmark-vio-build/kimera"; fi
fi
PREFIX="$DEPS_DIR/install"
SRC="$DEPS_DIR/src"
CPUS="$(nproc)"
JOBS="${JOBS:-$(( CPUS > 16 ? 16 : CPUS ))}"

exec > >(tee "$KIMERA/setup.log") 2>&1
echo "repository:   $REPO"
echo "environment:  $VENV"
echo "dependencies: $DEPS_DIR"
echo "jobs:         $JOBS"

# CMake 4 rejects projects that declare compatibility with CMake < 3.5, which
# some of the dependencies do. Ignored by older CMake versions.
export CMAKE_POLICY_VERSION_MINIMUM=3.5

SUDO=""
[ "$(id -u)" -eq 0 ] || SUDO="sudo"

echo "==> 1/4 system packages"
export DEBIAN_FRONTEND=noninteractive
$SUDO apt-get update
$SUDO apt-get install -y --no-install-recommends \
  ca-certificates git wget curl unzip pkg-config build-essential cmake gfortran \
  python3 python3-venv python3-dev python3-pip \
  libatlas-base-dev libboost-all-dev libeigen3-dev libgflags-dev libgoogle-glog-dev \
  libmetis-dev libtbb-dev libopencv-dev libopencv-contrib-dev
if [ -f /etc/os-release ]; then . /etc/os-release; echo "system: $PRETTY_NAME"; fi
echo "compiler: $(g++ --version | head -n 1) | $(cmake --version | head -n 1)"
OPENCV_VERSION="$(pkg-config --modversion opencv4 2>/dev/null || echo unknown)"
echo "OpenCV (system): $OPENCV_VERSION"
case "$OPENCV_VERSION" in
  4.[0-4].*|3.*)
    echo "This OpenCV has no MAGSAC++ (USAC_MAGSAC needs >= 4.5; Ubuntu 22.04 ships 4.5.4)." >&2
    echo "Kimera would build, but --mono_ransac_magsac stops with an error; use" >&2
    echo "run_kimera.py --kimera-ransac opengv on this system, or a newer image." >&2 ;;
esac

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
assert hasattr(cv2, "USAC_MAGSAC"), "this OpenCV (Python) has no MAGSAC++"
if not torch.cuda.is_available():
    print("WARNING: torch does not see a GPU; the front end would run on the CPU (slow)")
PYEOF

mkdir -p "$SRC" "$PREFIX"

clone_at() {  # <url> <dir> <tag or commit, empty = default branch>
  if [ ! -d "$2/.git" ]; then
    git clone "$1" "$2"
  fi
  if [ -n "${3:-}" ]; then git -C "$2" checkout -q "$3"; fi
  echo "    $(basename "$2") at $(git -C "$2" rev-parse --short HEAD)"
}

echo "==> 3/4 C++ dependencies (in $DEPS_DIR)"

# --- GTSAM 4.2, with the options Kimera needs (see Kimera's Dockerfile_20_04) --
# TBB is switched off: GTSAM then needs no particular TBB version.
if [ ! -f "$PREFIX/.gtsam_done" ]; then
  echo "--- GTSAM 4.2 (slow to compile)"
  clone_at https://github.com/borglab/gtsam.git "$SRC/gtsam" 4.2
  cmake -S "$SRC/gtsam" -B "$SRC/gtsam/build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PREFIX" \
    -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF \
    -DGTSAM_BUILD_TESTS=OFF \
    -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF \
    -DGTSAM_BUILD_UNSTABLE=ON \
    -DGTSAM_POSE3_EXPMAP=ON \
    -DGTSAM_ROT3_EXPMAP=ON \
    -DGTSAM_TANGENT_PREINTEGRATION=OFF \
    -DGTSAM_USE_SYSTEM_EIGEN=ON \
    -DGTSAM_USE_SYSTEM_METIS=ON \
    -DGTSAM_WITH_TBB=OFF \
    -DGTSAM_BUILD_PYTHON=OFF \
    -DGTSAM_INSTALL_MATLAB_TOOLBOX=OFF
  cmake --build "$SRC/gtsam/build" -j"$JOBS"
  cmake --install "$SRC/gtsam/build" >/dev/null
  touch "$PREFIX/.gtsam_done"
fi

# --- OpenGV (Kimera's fork; -march=native removed so that it agrees with GTSAM) -
if [ ! -f "$PREFIX/.opengv_done" ]; then
  echo "--- OpenGV (slow to compile)"
  clone_at https://github.com/marcusabate/opengv.git "$SRC/opengv" ""
  if git -C "$SRC/opengv" apply --check march_native_disable.patch 2>/dev/null; then
    git -C "$SRC/opengv" apply march_native_disable.patch
  fi
  cmake -S "$SRC/opengv" -B "$SRC/opengv/build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PREFIX" -DBUILD_TESTS=OFF
  cmake --build "$SRC/opengv/build" -j"$(( JOBS > 8 ? 8 : JOBS ))"   # memory hungry
  cmake --install "$SRC/opengv/build" >/dev/null
  touch "$PREFIX/.opengv_done"
fi

# --- DBoW2 (loop closure library; Kimera links it also when loop closing is off) -
if [ ! -f "$PREFIX/.dbow2_done" ]; then
  echo "--- DBoW2"
  clone_at https://github.com/dorian3d/DBoW2.git "$SRC/DBoW2" ""
  if git -C "$SRC/DBoW2" apply --check "$KIMERA/.patches/fix_vocab.patch" 2>/dev/null; then
    git -C "$SRC/DBoW2" apply "$KIMERA/.patches/fix_vocab.patch"
  fi
  cmake -S "$SRC/DBoW2" -B "$SRC/DBoW2/build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PREFIX"
  cmake --build "$SRC/DBoW2/build" -j"$JOBS"
  cmake --install "$SRC/DBoW2/build" >/dev/null
  touch "$PREFIX/.dbow2_done"
fi

# --- Kimera-RPGO (robust pose graph optimization; linked by Kimera) -------------
if [ ! -f "$PREFIX/.rpgo_done" ]; then
  echo "--- Kimera-RPGO"
  clone_at https://github.com/MIT-SPARK/Kimera-RPGO.git "$SRC/Kimera-RPGO" ""
  cmake -S "$SRC/Kimera-RPGO" -B "$SRC/Kimera-RPGO/build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_PREFIX_PATH="$PREFIX" \
    -DBUILD_TESTING=OFF -DKIMERA_RPGO_BUILD_TESTS=OFF
  cmake --build "$SRC/Kimera-RPGO/build" -j"$JOBS"
  cmake --install "$SRC/Kimera-RPGO/build" >/dev/null
  touch "$PREFIX/.rpgo_done"
fi

# The dependencies are shared libraries outside of the system folders.
if [ -d /etc/ld.so.conf.d ]; then
  echo "$PREFIX/lib" | $SUDO tee /etc/ld.so.conf.d/kosha-kimera.conf >/dev/null
  $SUDO ldconfig
fi
export LD_LIBRARY_PATH="$PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

echo "==> 4/4 Kimera-VIO"
BUILD="$KIMERA/build"
cmake -S "$KIMERA" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PREFIX" -DKIMERA_BUILD_TESTS=OFF
cmake --build "$BUILD" --target stereoVIOEuroc -j"$JOBS"

BIN="$BUILD/stereoVIOEuroc"
[ -x "$BIN" ] || { echo "the build finished without $BIN" >&2; exit 1; }
if ldd "$BIN" | grep -q "not found"; then
  echo "stereoVIOEuroc has unresolved libraries:" >&2
  ldd "$BIN" | grep "not found" >&2
  exit 1
fi
# The two additions of this repository must be in the binary.
HELP="$("$BIN" --helpfull 2>&1 || true)"
for flag in external_tracks_dir mono_ransac_magsac; do
  echo "$HELP" | grep -q -- "-$flag" || { echo "stereoVIOEuroc has no --$flag" >&2; exit 1; }
done
echo "Kimera-VIO OK: $BIN"

cat <<EOT

Done. Next:
  source $VENV/bin/activate
  cd $KOSHA
  bash scripts/run_benchmark.sh smoke     # 200 frames of R_01_easy, checks every stage
  bash scripts/run_benchmark.sh small     # 1000 frames of R_01_easy, compared with GT
  bash scripts/run_benchmark.sh full      # R_01_easy, R_02_easy, R_03_easy, compared with GT
EOT
