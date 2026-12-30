#!/usr/bin/env bash
# One-time setup on a RunPod GPU pod (Ubuntu, root):
#
#   mkdir -p /root/plvio
#   git clone -b plvio-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git /root/plvio/Benchmark-VIO
#   bash /root/plvio/Benchmark-VIO/PL-VIO/kosha/scripts/setup_pod.sh
#
#   1. system packages (compiler, CMake, Eigen, OpenCV, glog, Boost),
#   2. Python environment <repo>/PL-VIO/.venv: created, pip upgraded,
#      requirements installed; then LightGlue (ALIKED) and SupeRANSAC from
#      their repositories, and the network weights fetched once,
#   3. Ceres Solver: the system package if it is older than 2.2, otherwise
#      Ceres 2.1.0 built into $DEPS_DIR (PL-VIO needs ceres::LocalParameterization,
#      which 2.2 removed),
#   4. plvio_offline (PL-VIO's estimator without ROS) -> $DEPS_DIR/build,
#      linked as <repo>/PL-VIO/kosha/bin/plvio_offline.
#
# ROS is not needed. Every step is skipped when its result exists, so the
# script can be run again after a failure. Log: <repo>/PL-VIO/setup.log.
#
# Environment variables:
#   VENV                 Python environment      (default <repo>/PL-VIO/.venv)
#   DEPS_DIR             Ceres sources/install and the build folder
#                        (default <repo>/../benchmark-vio-build/plvio, local disk)
#   CERES_FROM_SOURCE=1  build Ceres 2.1.0 even if the system package would do
#   SKIP_WEIGHTS=1       do not fetch the network weights now (they are fetched
#                        at the first run of each front end instead)
#   JOBS                 parallel compile jobs   (default: number of CPUs, at most 16)
#
# Note: RunPod wipes /root when a pod restarts. The repository and .venv then
# have to be set up again; the builds in /workspace are reused.
set -euo pipefail

KOSHA="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLVIO="$(cd "$KOSHA/.." && pwd)"
REPO="$(cd "$PLVIO/.." && pwd)"
VENV="${VENV:-$PLVIO/.venv}"
# On the pod's local disk, not /workspace: that network volume refuses chmod,
# which breaks "git clone" and CMake's configure step.
DEPS_DIR="${DEPS_DIR:-$(dirname "$REPO")/benchmark-vio-build/plvio}"
PREFIX="$DEPS_DIR/install"
SRC="$DEPS_DIR/src"
BUILD="$DEPS_DIR/build"
CPUS="$(nproc)"
JOBS="${JOBS:-$(( CPUS > 16 ? 16 : CPUS ))}"

exec > >(tee "$PLVIO/setup.log") 2>&1
echo "repository:   $REPO"
echo "environment:  $VENV"
echo "builds:       $DEPS_DIR"
echo "jobs:         $JOBS"

SUDO=""
[ "$(id -u)" -eq 0 ] || SUDO="sudo"

echo "==> 1/4 system packages"
export DEBIAN_FRONTEND=noninteractive
$SUDO apt-get update
$SUDO apt-get install -y --no-install-recommends \
  ca-certificates git wget pkg-config build-essential cmake \
  python3 python3-venv python3-dev python3-pip \
  libeigen3-dev libopencv-dev libgoogle-glog-dev libgflags-dev \
  libopencv-contrib-dev libboost-all-dev libarpack++2-dev libarpack2-dev libsuperlu-dev

echo "==> 2/4 Python environment"
if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r "$KOSHA/requirements.txt"

mkdir -p "$SRC" "$PREFIX"

echo "--- LightGlue (ALIKED + LightGlue)"
# --no-deps: its dependencies are in requirements.txt already, except
# opencv-python, which would overwrite the contrib build (line_descriptor).
python -c "import lightglue" 2>/dev/null \
  || python -m pip install --no-deps "git+https://github.com/cvg/LightGlue.git"

# One OpenCV only: the contrib headless build of requirements.txt.
if python -m pip show opencv-python >/dev/null 2>&1 \
   || python -m pip show opencv-python-headless >/dev/null 2>&1 \
   || python -m pip show opencv-contrib-python >/dev/null 2>&1 \
   || ! python -c "import cv2; cv2.line_descriptor.BinaryDescriptorMatcher" 2>/dev/null; then
  echo "--- OpenCV: removing other builds, reinstalling opencv-contrib-python-headless"
  python -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python \
    opencv-contrib-python-headless >/dev/null 2>&1 || true
  rm -rf "$(python -c 'import sysconfig; print(sysconfig.get_paths()["platlib"])')/cv2"
  python -m pip install --no-cache-dir opencv-contrib-python-headless
fi
(cd "$KOSHA" && python -c "
from kosha_plvio.lines import LineTracker
LineTracker()
print('cv2.line_descriptor (LSD + LBD) works')")

echo "--- SupeRANSAC (pysuperansac, C++ build)"
if ! python -c "import pysuperansac" 2>/dev/null; then
  # Cloned next to the repository, not into $DEPS_DIR: the /workspace network
  # volume refuses chmod, which makes "git clone" fail there.
  SUPERANSAC_SRC="${SUPERANSAC_SRC:-$(dirname "$REPO")/superansac-src}"
  if [ ! -f "$SUPERANSAC_SRC/setup.py" ] && [ ! -f "$SUPERANSAC_SRC/pyproject.toml" ]; then
    rm -rf "$SUPERANSAC_SRC" "$SRC/superansac"
    git clone --recursive https://github.com/danini/superansac.git "$SUPERANSAC_SRC"
  fi
  PY="$VENV/bin/python"
  SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["platlib"])')"
  # lets its CMake find the pybind11 of this environment, if it looks for one
  pybind11_DIR="$("$PY" -m pybind11 --cmakedir)" "$PY" -m pip install "$SUPERANSAC_SRC" \
    || echo "pip install of SupeRANSAC failed; building it with CMake instead"
  if ! "$PY" -c "import pysuperansac" 2>/dev/null; then
    # Seen on the pod: the wheel builds and installs, but the module in it is
    # not importable by this Python (its CMake picked another interpreter).
    # Build it directly, with this interpreter stated, into site-packages.
    echo "pysuperansac does not import after pip install; files it installed:"
    ls -la "$SITE" | grep -i superansac || echo "  (none)"
    "$PY" -m pip uninstall -y pysuperansac >/dev/null 2>&1 || true
    rm -f "$SITE"/pysuperansac*.so "$SITE"/libsuperansac_core*
    SUPERANSAC_BUILD="$(dirname "$REPO")/superansac-build"
    rm -rf "$SUPERANSAC_BUILD"
    cmake -S "$SUPERANSAC_SRC" -B "$SUPERANSAC_BUILD" -DCMAKE_BUILD_TYPE=Release \
      -DPython_EXECUTABLE="$PY" -DPython3_EXECUTABLE="$PY" -DPYTHON_EXECUTABLE="$PY" \
      -DPython_FIND_VIRTUALENV=ONLY -DPython3_FIND_VIRTUALENV=ONLY \
      -Dpybind11_DIR="$("$PY" -m pybind11 --cmakedir)" \
      -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$SITE"
    cmake --build "$SUPERANSAC_BUILD" -j"$JOBS"
    echo "files built into $SITE:"
    ls -la "$SITE" | grep -i superansac || echo "  (none)"
    "$PY" -c "import pysuperansac; print('pysuperansac imports from', pysuperansac.__file__)"
  fi
fi

python - <<'PYEOF'
import cv2, kornia, torch, torchvision, transformers
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available(),
      "| kornia", kornia.__version__, "| transformers", transformers.__version__,
      "| opencv", cv2.__version__)
assert hasattr(cv2, "USAC_MAGSAC"), "this OpenCV has no MAGSAC++"
assert hasattr(cv2, "line_descriptor"), (
    "cv2 has no line_descriptor module: another OpenCV wheel shadows "
    "opencv-contrib-python-headless (pip uninstall opencv-python opencv-python-headless, "
    "then pip install --force-reinstall opencv-contrib-python-headless)")
import lightglue, pysuperansac
s = pysuperansac.RANSACSettings()
s.sampler = pysuperansac.SamplerType.PROSAC
s.scoring = pysuperansac.ScoringType.MAGSAC
s.local_optimization = pysuperansac.LocalOptimizationType.NestedRANSAC
s.final_optimization = pysuperansac.LocalOptimizationType.LSQ
print("lightglue and pysuperansac import; SupeRANSAC settings as used by kosha_plvio/ransac.py exist")
if not torch.cuda.is_available():
    print("WARNING: torch does not see a GPU; the front ends would run on the CPU (slow)")
PYEOF

if [ "${SKIP_WEIGHTS:-0}" != 1 ]; then
  echo "--- network weights (XFeat + LighterGlue, ALIKED + LightGlue, Efficient LoFTR)"
  (cd "$KOSHA" && python - <<'PYEOF'
from kosha_plvio.backends import make_backend
for name in ("xfeat", "aliked"):
    backend = make_backend(name)
    print("loaded:", backend.name, "on", backend.device)
    del backend
from kosha_plvio.eloftr import SemiDenseMatcher
m = SemiDenseMatcher()
print("loaded: Efficient LoFTR on", m.device)
PYEOF
  )
fi

echo "==> 3/4 Ceres Solver"
CMAKE_PREFIX=()
ceres_candidate="$(apt-cache policy libceres-dev 2>/dev/null | awk '/Candidate:/ {print $2}')"
use_system=0
if [ "${CERES_FROM_SOURCE:-0}" != 1 ] && [ -n "$ceres_candidate" ] && [ "$ceres_candidate" != "(none)" ] \
   && dpkg --compare-versions "$ceres_candidate" lt 2.2; then
  use_system=1
fi
if [ "$use_system" = 1 ]; then
  echo "--- system package libceres-dev $ceres_candidate"
  $SUDO apt-get install -y --no-install-recommends libceres-dev
else
  CERES_VERSION=2.1.0
  if [ ! -f "$PREFIX/lib/cmake/Ceres/CeresConfig.cmake" ]; then
    echo "--- Ceres $CERES_VERSION from source (system package: ${ceres_candidate:-none})"
    if [ ! -d "$SRC/ceres-solver-$CERES_VERSION" ]; then
      wget -q "https://github.com/ceres-solver/ceres-solver/archive/refs/tags/$CERES_VERSION.tar.gz" \
        -O "$SRC/ceres.tar.gz"
      tar -xzf "$SRC/ceres.tar.gz" -C "$SRC" && rm "$SRC/ceres.tar.gz"
    fi
    # PL-VIO only uses dense solvers: no SuiteSparse / CXSparse / LAPACK / CUDA.
    cmake -S "$SRC/ceres-solver-$CERES_VERSION" -B "$SRC/ceres-solver-$CERES_VERSION/build" \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
      -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF \
      -DSUITESPARSE=OFF -DCXSPARSE=OFF -DLAPACK=OFF -DCUDA=OFF -DEIGENSPARSE=ON \
      -DCMAKE_POLICY_VERSION_MINIMUM=3.5
    cmake --build "$SRC/ceres-solver-$CERES_VERSION/build" -j"$JOBS"
    cmake --install "$SRC/ceres-solver-$CERES_VERSION/build" >/dev/null
  else
    echo "--- Ceres from source: already in $PREFIX"
  fi
  CMAKE_PREFIX=(-DCMAKE_PREFIX_PATH="$PREFIX")
fi

echo "==> 4/4 plvio_offline"
cmake -S "$KOSHA/offline" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release ${CMAKE_PREFIX[@]+"${CMAKE_PREFIX[@]}"}
cmake --build "$BUILD" -j"$JOBS"

BIN="$BUILD/plvio_offline"
[ -x "$BIN" ] || { echo "the build finished without $BIN" >&2; exit 1; }
if ldd "$BIN" | grep -q "not found"; then
  echo "plvio_offline has unresolved libraries:" >&2
  ldd "$BIN" | grep "not found" >&2
  exit 1
fi
mkdir -p "$KOSHA/bin"
ln -sfn "$BIN" "$KOSHA/bin/plvio_offline"
echo "plvio_offline OK: $BIN"

cat <<EOT

Done. Next:
  source $VENV/bin/activate
  cd $KOSHA
  bash scripts/run_benchmark.sh smoke     # unit tests + 300 images of R_01_easy with each algorithm
  bash scripts/run_benchmark.sh small     # 1000 images of R_01_easy with each algorithm, compared with GT
  bash scripts/run_benchmark.sh full      # R_01_easy and R_02_easy complete with each algorithm, compared with GT
EOT
