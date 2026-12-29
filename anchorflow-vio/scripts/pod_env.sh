# Paths shared by setup_runpod.sh and run_benchmark.sh (sourced, not executed).
# Every value can be overridden from the environment.
#
# The code may live under /root, which RunPod wipes when a pod restarts. The
# native build takes long, so it is kept on the persistent volume when there is
# one; only the Python environment has to be made again after a restart.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE="${WORKSPACE:-/workspace/prateeth}"
if [ -z "${BUILD_ROOT:-}" ]; then
  if [ -d "$WORKSPACE" ] && [ -w "$WORKSPACE" ]; then
    BUILD_ROOT="$WORKSPACE/benchmark-vio-build/anchorflow-vio"
  else
    BUILD_ROOT="$ROOT/build"
  fi
fi
VENV="${VENV:-$ROOT/.venv}"
BASALT_DIR="${BASALT_DIR:-$BUILD_ROOT/upstream-basalt}"
NATIVE_WORK="${NATIVE_WORK:-$BUILD_ROOT/native}"
RUNTIME="${RUNTIME:-$NATIVE_WORK/runtime}"
DATA_ROOT="${DATA_ROOT:-$WORKSPACE/lamaria/data/training}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$WORKSPACE/lamaria/benchmark-vio-out/anchorflow-vio}"
PYTHON="$VENV/bin/python"
