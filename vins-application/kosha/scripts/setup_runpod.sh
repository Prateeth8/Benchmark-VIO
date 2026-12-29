#!/usr/bin/env bash
# One-time setup on a RunPod (Ubuntu 22.04 / 24.04, CUDA, root) pod:
#   1. a Python environment (venv), pip upgraded, requirements installed,
#   2. the native runners kosha_<system> of the six estimators, built from
#      pinned upstream sources without ROS.
#
#   mkdir -p /root/vins-application && cd /root/vins-application
#   git clone -b vins-application-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git
#   cd Benchmark-VIO/vins-application/kosha
#   bash scripts/setup_runpod.sh
#
# (The clone sits in its own folder under /root because the other modules of
# Benchmark-VIO are cloned on the same pod, each from its own branch.)
#
#   bash scripts/setup_runpod.sh python            only the Python environment
#   bash scripts/setup_runpod.sh native            only the native builds
#   SYSTEMS="openvins vins_fusion" bash scripts/setup_runpod.sh native     selected estimators
#   FORCE=1 SYSTEMS=rovio bash scripts/setup_runpod.sh native              rebuild one
#
# Paths are set in scripts/pod_env.sh. The builds land on the persistent
# volume (BUILD_ROOT) and are skipped when the binary is already there, so
# after a pod restart only the Python environment is made again. A build that
# fails does not stop the others; the end of this script lists what was built
# and where the log of a failed build is. No GPU is needed for the builds.
set -uo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/pod_env.sh" || exit 1
STAGE="${1:-all}"
case "$STAGE" in all|python|native) ;; *) echo "unknown stage '$STAGE' (all, python, native)" >&2; exit 1;; esac

mkdir -p "$BUILD_ROOT" "$BIN_DIR" || exit 1
exec > >(tee -a "$BUILD_ROOT/setup.log") 2>&1
echo "==== $(date -u +%FT%TZ) setup stage: $STAGE"
echo "project: $ROOT"
echo "build:   $BUILD_ROOT"
echo "venv:    $VENV"
echo "systems: $SYSTEMS"

SUDO=""
if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi
export DEBIAN_FRONTEND=noninteractive

if [ "$STAGE" = all ] || [ "$STAGE" = python ]; then
  echo "==> system packages (Python)"
  $SUDO apt-get update || exit 1
  $SUDO apt-get install -y --no-install-recommends python3 python3-venv python3-pip python3-dev git ca-certificates || exit 1

  echo "==> Python environment"
  if [ ! -x "$PYTHON" ]; then
    python3 -m venv "$VENV" || exit 1
  fi
  "$PYTHON" -m pip install --upgrade pip || exit 1
  "$PYTHON" -m pip install -r "$ROOT/requirements.txt" || exit 1
  "$PYTHON" - <<'PYEOF' || exit 1
import cv2, kornia, numpy, scipy, torch
print(f"torch {torch.__version__}, cuda available: {torch.cuda.is_available()}"
      + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
print(f"kornia {kornia.__version__}, opencv {cv2.__version__}, numpy {numpy.__version__}, scipy {scipy.__version__}")
assert hasattr(cv2, "USAC_MAGSAC"), "this OpenCV build has no MAGSAC++"
PYEOF
  echo "==> unit tests (no GPU, no binaries needed)"
  (cd "$ROOT" && "$PYTHON" -m unittest discover -s tests) || { echo "unit tests failed" >&2; exit 1; }
fi

BUILT=(); FAILED=()
if [ "$STAGE" = all ] || [ "$STAGE" = native ]; then
  echo "==> system packages (native builds)"
  PACKAGES="build-essential cmake git pkg-config ca-certificates wget unzip"
  for s in $SYSTEMS; do
    if [ -f "$ROOT/native/$s/apt.txt" ]; then
      PACKAGES="$PACKAGES $(grep -v '^[[:space:]]*#' "$ROOT/native/$s/apt.txt" | tr '\n' ' ')"
    fi
  done
  $SUDO apt-get update || exit 1
  # shellcheck disable=SC2086
  $SUDO apt-get install -y --no-install-recommends $PACKAGES || exit 1

  # Compile workers: the CPUs this pod may really use (its quota, not the
  # machine's core count), and at most one per 3 GiB of memory (the templated
  # filters need that much per compiler process).
  if [ -z "${JOBS:-}" ]; then
    JOBS="$(python3 - <<'PYEOF'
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
print(max(1, min(cpus, memory_kib // (3 * 1024 * 1024))))
PYEOF
)"
  fi
  echo "compile workers: $JOBS"
  # CMake 4 rejects projects that declare compatibility with CMake < 3.5.
  export CMAKE_POLICY_VERSION_MINIMUM=3.5

  for s in $SYSTEMS; do
    echo
    echo "==> $s"
    if [ -x "$BIN_DIR/kosha_$s" ] && [ -z "${FORCE:-}" ]; then
      echo "already built: $BIN_DIR/kosha_$s (FORCE=1 rebuilds)"
      BUILT+=("$s"); continue
    fi
    mkdir -p "$BUILD_ROOT/$s"
    start=$SECONDS
    if BUILD_ROOT="$BUILD_ROOT" JOBS="$JOBS" KOSHA_DIR="$ROOT" FORCE="${FORCE:-}" \
        bash "$ROOT/native/$s/build.sh" > "$BUILD_ROOT/$s/build.log" 2>&1 \
        && [ -x "$BIN_DIR/kosha_$s" ]; then
      echo "built in $((SECONDS - start)) s: $BIN_DIR/kosha_$s"
      BUILT+=("$s")
    else
      echo "BUILD FAILED after $((SECONDS - start)) s. Last lines of $BUILD_ROOT/$s/build.log:"
      tail -n 40 "$BUILD_ROOT/$s/build.log"
      FAILED+=("$s")
    fi
  done

  echo
  echo "==> check"
  for s in "${BUILT[@]+"${BUILT[@]}"}"; do
    MISSING="$(ldd "$BIN_DIR/kosha_$s" 2>/dev/null | grep 'not found' || true)"
    if [ -n "$MISSING" ]; then
      echo "kosha_$s misses shared libraries:"; echo "$MISSING"
      FAILED+=("$s (shared libraries)")
    fi
  done
  echo "built:  ${BUILT[*]:-none}"
  echo "failed: ${FAILED[*]:-none}"
fi

cat <<EOF2

Setup log: $BUILD_ROOT/setup.log (build logs: $BUILD_ROOT/<system>/build.log)
Next:
  cd $ROOT
  bash scripts/run_benchmark.sh smoke     # simple test: unit tests + 200 images through every estimator
  bash scripts/run_benchmark.sh small     # first 1000 images of R_01_easy, compared with the ground truth
  bash scripts/run_benchmark.sh full      # R_01_easy, R_02_easy, R_03_easy complete, compared with the ground truth
EOF2
[ ${#FAILED[@]} -eq 0 ] || exit 1
