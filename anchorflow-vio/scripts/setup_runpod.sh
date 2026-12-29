#!/usr/bin/env bash
# One-time setup on a RunPod (Ubuntu, CUDA, root) pod:
#   1. system packages for vcpkg, Basalt and the one-camera reader,
#   2. a Python environment (venv), pip upgraded, requirements installed,
#   3. the native AnchorFlow runtime (pinned Basalt + patch), built from source.
#
#   cd /root
#   git clone -b anchorflow-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git
#   cd Benchmark-VIO/anchorflow-vio
#   bash scripts/setup_runpod.sh
#
# Stages can be run on their own:  bash scripts/setup_runpod.sh python|native
# Paths are set in scripts/pod_env.sh. The native build lands on the persistent
# volume (BUILD_ROOT) and is skipped when it is already there, so after a pod
# restart only the Python environment is made again. The first native build
# compiles Basalt's vcpkg dependencies and takes long; a run that fails
# continues from the failed package when started again. No GPU is needed here.
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/pod_env.sh"
STAGE="${1:-all}"
case "$STAGE" in all|python|native) ;; *) echo "unknown stage '$STAGE' (all, python, native)" >&2; exit 1;; esac

mkdir -p "$BUILD_ROOT"
exec > >(tee -a "$BUILD_ROOT/setup.log") 2>&1
echo "==== $(date -u +%FT%TZ) setup stage: $STAGE"
echo "project: $ROOT"
echo "build:   $BUILD_ROOT"
echo "venv:    $VENV"

SUDO=""
if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi

if [ "$STAGE" = all ] || [ "$STAGE" = python ]; then
  echo "==> system packages (Python)"
  export DEBIAN_FRONTEND=noninteractive
  $SUDO apt-get update
  $SUDO apt-get install -y --no-install-recommends python3 python3-venv python3-pip python3-dev time git ca-certificates

  echo "==> Python environment"
  if [ ! -x "$PYTHON" ]; then
    python3 -m venv "$VENV"
  fi
  "$PYTHON" -m pip install --upgrade pip
  "$PYTHON" -m pip install -r "$ROOT/requirements-frontend.txt"
  "$PYTHON" - <<'PYEOF'
import cv2, kornia, numpy, scipy, torch
print(f"torch {torch.__version__}, cuda available: {torch.cuda.is_available()}"
      + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
print(f"kornia {kornia.__version__}, opencv {cv2.__version__}, numpy {numpy.__version__}, scipy {scipy.__version__}")
assert hasattr(cv2, "USAC_MAGSAC"), "this OpenCV build has no MAGSAC++"
PYEOF
fi

if [ "$STAGE" = all ] || [ "$STAGE" = native ]; then
  if [ -f "$RUNTIME/manifest.json" ] && [ -x "$RUNTIME/basalt_vio" ]; then
    echo "==> native runtime already built: $RUNTIME"
  else
    echo "==> system packages (native build)"
    export DEBIAN_FRONTEND=noninteractive
    $SUDO apt-get update
    $SUDO apt-get install -y --no-install-recommends \
      ca-certificates git curl wget zip unzip tar pkg-config build-essential ccache \
      autoconf autoconf-archive automake bison libtool libltdl-dev \
      python3 python3-venv python3-dev time libopencv-dev \
      libegl1-mesa-dev libgl1-mesa-dev libglu1-mesa-dev libglew-dev \
      libx11-dev libxcursor-dev libxinerama-dev libxrandr-dev libxi-dev libxtst-dev \
      libftdi-dev libusb-1.0-0-dev libudev-dev
    pkg-config --exists opencv4 || { echo "pkg-config cannot find opencv4 (libopencv-dev)" >&2; exit 1; }

    if [ ! -x "$PYTHON" ]; then
      python3 -m venv "$VENV"
      "$PYTHON" -m pip install --upgrade pip
    fi
    # CMake >= 3.24 and Ninja for the build, from pip like in Basalt-VIO-Kosha.
    "$PYTHON" -m pip install 'cmake>=3.24' 'ninja>=1.11'
    export PATH="$VENV/bin:$PATH"
    # CMake 4 rejects projects that declare compatibility with CMake < 3.5,
    # which some older dependencies still do. This restores the old behaviour.
    export CMAKE_POLICY_VERSION_MINIMUM=3.5
    export VCPKG_KEEP_ENV_VARS="CMAKE_POLICY_VERSION_MINIMUM${VCPKG_KEEP_ENV_VARS:+;$VCPKG_KEEP_ENV_VARS}"

    echo "==> Basalt sources ($BASALT_DIR)"
    PINS="$("$PYTHON" -c "import json,sys; m=json.load(open(sys.argv[1])); print(m['basalt_upstream'], m['basalt_commit'])" "$ROOT/native/source_manifest.json")"
    read -r BASALT_REPO BASALT_COMMIT <<< "$PINS"
    if [ ! -e "$BASALT_DIR/.git" ]; then
      git clone "$BASALT_REPO" "$BASALT_DIR"
    fi
    git -C "$BASALT_DIR" checkout --quiet "$BASALT_COMMIT"
    # vcpkg resolves dependency versions from its own git history
    git -C "$BASALT_DIR" submodule update --init --recursive

    # Compiled vcpkg packages are cached on the persistent volume. The cache of
    # a Basalt-VIO-Kosha build (same Basalt commit) is reused when present.
    if [ -z "${VCPKG_DEFAULT_BINARY_CACHE:-}" ]; then
      KOSHA_CACHE="$WORKSPACE/basalt-vio-code/vcpkg-binary-cache"
      if [ -d "$KOSHA_CACHE" ]; then
        VCPKG_DEFAULT_BINARY_CACHE="$KOSHA_CACHE"
      else
        VCPKG_DEFAULT_BINARY_CACHE="$BUILD_ROOT/vcpkg-binary-cache"
      fi
    fi
    export VCPKG_DEFAULT_BINARY_CACHE
    mkdir -p "$VCPKG_DEFAULT_BINARY_CACHE"
    echo "vcpkg cache: $VCPKG_DEFAULT_BINARY_CACHE"

    if [ ! -x "$BASALT_DIR/thirdparty/vcpkg/vcpkg" ]; then
      "$BASALT_DIR/thirdparty/vcpkg/bootstrap-vcpkg.sh" -disableMetrics
    fi

    # One compile worker needs about 4 GiB; use the CPUs this pod may really
    # use (its quota, not the machine's core count).
    if [ -z "${JOBS:-}" ]; then
      JOBS="$("$PYTHON" - <<'PYEOF'
import os
from pathlib import Path
cpus = len(os.sched_getaffinity(0))
try:
    quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
    if quota != "max":
        cpus = min(cpus, max(1, int(int(quota) / int(period))))
except (OSError, ValueError):
    pass
memory_kib = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
try:
    limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
    if limit != "max":
        memory_kib = min(memory_kib, int(limit) // 1024)
except (OSError, ValueError):
    pass
print(max(1, min(cpus, memory_kib // (4 * 1024 * 1024))))
PYEOF
)"
    fi
    echo "==> native build with $JOBS compile worker(s)"
    RESUME=()
    if [ -d "$NATIVE_WORK" ]; then
      if [ -f "$NATIVE_WORK/source_pins.json" ]; then
        RESUME=(--resume)
        echo "continuing the build in $NATIVE_WORK"
      else
        echo "$NATIVE_WORK exists but holds no reconstructed source (an earlier run stopped very early)." >&2
        echo "Remove it and run this script again:  rm -rf '$NATIVE_WORK'" >&2
        exit 1
      fi
    fi
    if ! "$PYTHON" "$ROOT/scripts/build_native.py" --source-repo "$BASALT_DIR" --work "$NATIVE_WORK" \
        --jobs "$JOBS" ${RESUME[@]+"${RESUME[@]}"}; then
      echo
      echo "==> NATIVE BUILD FAILED. Last lines of the most recent dependency logs:"
      # shellcheck disable=SC2012
      for f in $(ls -t "$BASALT_DIR"/thirdparty/vcpkg/buildtrees/*/*.log 2>/dev/null | head -n 2); do
        echo "--- $f"; tail -n 40 "$f"
      done
      echo
      echo "Packages that did build are cached: running this script again continues"
      echo "from the failed one. Full log: $BUILD_ROOT/setup.log"
      exit 1
    fi
  fi
  echo "==> check"
  MISSING="$(LD_LIBRARY_PATH="$RUNTIME" ldd "$RUNTIME/basalt_vio" "$RUNTIME/libmono_reader.so" | grep 'not found' || true)"
  if [ -n "$MISSING" ]; then
    echo "the native runtime misses shared libraries:" >&2
    echo "$MISSING" >&2
    exit 1
  fi
  [ -x /usr/bin/time ] || { echo "/usr/bin/time is missing (apt-get install time)" >&2; exit 1; }
  echo "native runtime: $RUNTIME"
fi

cat <<EOF2

Done. Next:
  cd $ROOT
  bash scripts/run_benchmark.sh smoke     # simple test: unit tests + 200 images end to end
  bash scripts/run_benchmark.sh small     # first 1000 images of R_01_easy, compared with GT
  bash scripts/run_benchmark.sh full      # R_01_easy, R_02_easy, R_03_easy complete, compared with GT
EOF2
