#!/usr/bin/env bash
# One-time setup on a RunPod GPU pod (Ubuntu, root):
#
#   git clone -b okvis2-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git /root/Benchmark-VIO
#   bash /root/Benchmark-VIO/okvis2/kosha/scripts/setup_pod.sh
#
#   1. system packages,
#   2. Python environment <repo>/okvis2/.venv: created, pip upgraded, requirements installed,
#   3. the libraries OKVIS2 builds from source (brisk, DBoW2, ceres-solver,
#      opengv), fetched at the commits OKVIS2 pins,
#   4. OKVIS2 itself -> <repo>/okvis2/build/okvis_app_kosha.
#
# Every step is skipped when its result exists, so the script can be run again
# after a failure and continues there. The full log is <repo>/okvis2/setup.log.
#
# Environment variables:
#   VENV       Python environment          (default <repo>/okvis2/.venv)
#   DEPS_DIR   sources of the four libraries and the build folder
#              (default /workspace/prateeth/benchmark-vio-build/okvis2, so that
#              they survive a pod restart; without /workspace:
#              <repo>/../benchmark-vio-build/okvis2). <repo>/okvis2/build and
#              <repo>/okvis2/external/<library> are links into it.
#   JOBS       parallel compile jobs       (default: usable CPUs, at most 8)
#
# Note: RunPod wipes /root when a pod restarts. Clone the repository again and
# run this script again then: the environment is rebuilt, the C++ build in
# /workspace is reused. The build needs no GPU.
set -euo pipefail

KOSHA="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OKVIS="$(cd "$KOSHA/.." && pwd)"
REPO="$(cd "$OKVIS/.." && pwd)"
VENV="${VENV:-$OKVIS/.venv}"
if [ -z "${DEPS_DIR:-}" ]; then
  if [ -d /workspace/prateeth ]; then DEPS_DIR=/workspace/prateeth/benchmark-vio-build/okvis2
  elif [ -d /workspace ]; then DEPS_DIR=/workspace/benchmark-vio-build/okvis2
  else DEPS_DIR="$(dirname "$REPO")/benchmark-vio-build/okvis2"; fi
fi
BUILD="$DEPS_DIR/build"

# CPUs this pod may really use (the machine's core count is visible, the pod
# is limited to its quota; more compile jobs than that only cost memory).
CPUS="$(nproc)"
if [ -r /sys/fs/cgroup/cpu.max ]; then
  read -r quota period < /sys/fs/cgroup/cpu.max || true
  if [[ "${quota:-max}" =~ ^[0-9]+$ ]] && [[ "${period:-0}" =~ ^[1-9][0-9]*$ ]]; then
    q=$(( quota / period )); [ "$q" -ge 1 ] && [ "$q" -lt "$CPUS" ] && CPUS="$q"
  fi
fi
JOBS="${JOBS:-$(( CPUS > 8 ? 8 : CPUS ))}"

exec > >(tee "$OKVIS/setup.log") 2>&1
echo "repository:   $REPO"
echo "environment:  $VENV"
echo "build:        $DEPS_DIR"
echo "jobs:         $JOBS"

# CMake 4 rejects projects that declare compatibility with CMake < 3.5, which
# some of the libraries do. Ignored by older CMake versions.
export CMAKE_POLICY_VERSION_MINIMUM=3.5

SUDO=""
[ "$(id -u)" -eq 0 ] || SUDO="sudo"

echo "==> 1/4 system packages"
export DEBIAN_FRONTEND=noninteractive
$SUDO apt-get update
$SUDO apt-get install -y --no-install-recommends \
  ca-certificates git wget pkg-config build-essential cmake \
  python3 python3-venv python3-dev python3-pip \
  libgoogle-glog-dev libgflags-dev libatlas-base-dev libeigen3-dev libsuitesparse-dev \
  libboost-dev libboost-filesystem-dev libopencv-dev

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

echo "==> 3/4 libraries built with OKVIS2 (in $DEPS_DIR)"
mkdir -p "$DEPS_DIR/external"

fetch_at() {  # <name> <commit> <url> [<fallback url>]: sources of one library at a commit
  local name="$1" commit="$2" dir="$DEPS_DIR/external/$1" url
  shift 2
  if [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null || true)" != "$commit" ]; then
    local ok=0
    for url in "$@"; do
      echo "--- $name $commit from $url"
      rm -rf "$dir"
      mkdir -p "$dir"
      git -C "$dir" init -q
      git -C "$dir" remote add origin "$url"
      # one commit only; servers that refuse that get a full clone
      if git -C "$dir" fetch -q --depth 1 origin "$commit" 2>/dev/null \
         || git -C "$dir" fetch -q origin; then
        if git -C "$dir" checkout -q "$commit"; then ok=1; break; fi
      fi
    done
    [ "$ok" = 1 ] || { echo "could not fetch $name at $commit" >&2; exit 1; }
    git -C "$dir" submodule update --init --recursive --depth 1
  fi
  # OKVIS2 expects the sources in okvis2/external/<name>
  local link="$OKVIS/external/$name"
  if [ -L "$link" ]; then rm "$link"; elif [ -d "$link" ]; then rmdir "$link"; fi
  ln -s "$dir" "$link"
}

# The commits are those of the submodules of ethz-mrl/okvis2 at b348162.
fetch_at brisk fc746314179ca916357fa40151a8cda989944251 \
  https://github.com/ethz-mrl/brisk.git https://github.com/smartroboticslab/brisk.git
fetch_at DBoW2 3924753db6145f12618e7de09b7e6b258db93c6e \
  https://github.com/dorian3d/DBoW2.git
fetch_at ceres-solver 2017abdf9e7a5d42fa5b1c26df8bac853883c90a \
  https://github.com/ceres-solver/ceres-solver.git https://ceres-solver.googlesource.com/ceres-solver
fetch_at opengv 91f4b19c73450833a40e463ad3648aae80b3a7f3 \
  https://github.com/laurentkneip/opengv.git

echo "==> 4/4 OKVIS2"
mkdir -p "$BUILD"
if [ -L "$OKVIS/build" ]; then rm "$OKVIS/build"; fi
if [ ! -e "$OKVIS/build" ]; then ln -s "$BUILD" "$OKVIS/build"; fi
# Without ROS 2, RealSense and the segmentation network (libtorch): none of
# them is needed to run on a dataset.
cmake -S "$OKVIS" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_APPS=ON -DBUILD_TESTS=OFF -DBUILD_ROS2=OFF -DHAVE_LIBREALSENSE=OFF -DUSE_NN=OFF
cmake --build "$BUILD" --target okvis_app_kosha -j"$JOBS"

BIN="$BUILD/okvis_app_kosha"
[ -x "$BIN" ] || { echo "the build finished without $BIN" >&2; exit 1; }
[ -s "$BUILD/small_voc.yml.gz" ] || cp "$OKVIS/resources/small_voc.yml.gz" "$BUILD/"
if ldd "$BIN" | grep -q "not found"; then
  echo "okvis_app_kosha has unresolved libraries:" >&2
  ldd "$BIN" | grep "not found" >&2
  exit 1
fi
# started without arguments it prints its usage and returns 1
usage="$("$BIN" 2>&1 || true)"
if grep -q "Usage" <<<"$usage"; then
  echo "okvis_app_kosha OK: $BIN"
else
  echo "okvis_app_kosha does not start:" >&2
  echo "$usage" >&2
  exit 1
fi

cat <<EOT

Done. Next:
  source $VENV/bin/activate
  cd $KOSHA
  bash scripts/run_benchmark.sh smoke     # 200 frames of R_01_easy, checks every stage
  bash scripts/run_benchmark.sh small     # 1000 frames of R_01_easy, compared with GT
  bash scripts/run_benchmark.sh full      # R_01_easy, R_02_easy, R_03_easy, compared with GT
EOT
