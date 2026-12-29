# Paths shared by setup_pod.sh and run_benchmark.sh (sourced, not executed).
# Every value can be overridden from the environment.
KOSHA="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RVIO="$(cd "$KOSHA/.." && pwd)"
WORKSPACE="${WORKSPACE:-/workspace/prateeth}"
VENV="${VENV:-$RVIO/.venv}"
if [ -z "${BUILD_DIR:-}" ]; then
  # /root is wiped when a pod restarts; the volume is not.
  if [ -d "$WORKSPACE" ] && [ -w "$WORKSPACE" ]; then
    BUILD_DIR="$WORKSPACE/benchmark-vio-build/R-VIO/build"
  else
    BUILD_DIR="$RVIO/build"
  fi
fi
BINARY="${RVIO_BINARY:-$BUILD_DIR/rvio_offline}"
DATA_ROOT="${DATA_ROOT:-$WORKSPACE/lamaria/data/training}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$WORKSPACE/lamaria/benchmark-vio-out/R-VIO}"
PYTHON="$VENV/bin/python"
