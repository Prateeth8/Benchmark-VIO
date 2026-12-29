# Paths shared by setup_runpod.sh and run_benchmark.sh (sourced, not executed).
# Every value can be overridden from the environment.
#
# The code may live under /root, which RunPod wipes when a pod restarts. The
# native builds take long, so they are kept on the persistent volume when
# there is one; only the Python environment has to be made again after a
# restart.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"     # .../vins-application/kosha
WORKSPACE="${WORKSPACE:-/workspace/prateeth}"
if [ -z "${BUILD_ROOT:-}" ]; then
  if [ -d "$WORKSPACE" ] && [ -w "$WORKSPACE" ]; then
    BUILD_ROOT="$WORKSPACE/benchmark-vio-build/vins-application"
  else
    BUILD_ROOT="$ROOT/build"
  fi
fi
BIN_DIR="$BUILD_ROOT/bin"
VENV="${VENV:-$ROOT/.venv}"
PYTHON="$VENV/bin/python"
DATA_ROOT="${DATA_ROOT:-$WORKSPACE/lamaria/data/training}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$WORKSPACE/lamaria/benchmark-vio-out/vins-application}"
ALL_SYSTEMS="openvins vins_fusion orbslam2 rovio envio dmvio"
SYSTEMS="${SYSTEMS:-$ALL_SYSTEMS}"
for _s in $SYSTEMS; do
  case " $ALL_SYSTEMS " in
    *" $_s "*) ;;
    *) echo "unknown system '$_s' in SYSTEMS (known: $ALL_SYSTEMS)" >&2; return 1 2>/dev/null || exit 1;;
  esac
done
unset _s
