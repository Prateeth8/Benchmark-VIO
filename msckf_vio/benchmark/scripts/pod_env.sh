# Paths shared by setup_runpod.sh and run_benchmark.sh (sourced, not executed).
# Every value can be overridden from the environment.
#
# The code may live under /root, which RunPod wipes when a pod restarts. Setup
# takes a few minutes (the C++ module builds in under a minute), so everything
# it makes stays next to the code; only data and results are on the volume.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # msckf_vio/benchmark
MSCKF_ROOT="$(cd "$ROOT/.." && pwd)"                      # msckf_vio
WORKSPACE="${WORKSPACE:-/workspace/prateeth}"
VENV="${VENV:-$ROOT/.venv}"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
DATA_ROOT="${DATA_ROOT:-$WORKSPACE/lamaria/data/training}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$WORKSPACE/lamaria/benchmark-vio-out/msckf_vio}"
PYTHON="$VENV/bin/python"
