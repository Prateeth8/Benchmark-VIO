#!/usr/bin/env bash
# One-time setup on a RunPod GPU pod (Ubuntu, root):
#
#   git clone -b rvio-disk-lightglue https://github.com/Prateeth8/Benchmark-VIO.git /root/Benchmark-VIO
#   bash /root/Benchmark-VIO/R-VIO/kosha/scripts/setup_pod.sh
#
#   1. system packages (compiler, CMake, Eigen, OpenCV, Python venv),
#   2. Python environment <repo>/R-VIO/.venv: created, pip upgraded,
#      requirements installed,
#   3. R-VIO without ROS -> $BUILD_DIR/rvio_offline (takes about a minute),
#   4. checks: GPU visible to torch, MAGSAC++ in OpenCV, DISK and LightGlue
#      weights downloaded and loaded, rvio_offline starts.
#
# The script can be run again at any time; it rebuilds rvio_offline from the
# current sources. The full log is <repo>/R-VIO/setup.log.
#
# Stages can be run on their own:  bash scripts/setup_pod.sh python|build|check
#
# Environment variables:
#   VENV       Python environment   (default <repo>/R-VIO/.venv)
#   BUILD_DIR  build folder         (default /workspace/prateeth/benchmark-vio-build/R-VIO/build
#              when /workspace/prateeth exists, so that it survives a pod
#              restart; otherwise <repo>/R-VIO/build)
#   JOBS       parallel compile jobs (default: number of CPUs, at most 8)
#
# Note: RunPod wipes /root when a pod restarts. The repository and .venv then
# have to be set up again.
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/pod_env.sh"
STAGE="${1:-all}"
case "$STAGE" in all|python|build|check) ;; *) echo "unknown stage '$STAGE' (all, python, build, check)" >&2; exit 1;; esac

exec > >(tee -a "$RVIO/setup.log") 2>&1
echo "==== $(date -u +%FT%TZ) setup stage: $STAGE"
echo "R-VIO:        $RVIO"
echo "environment:  $VENV"
echo "build folder: $BUILD_DIR"

SUDO=""
[ "$(id -u)" -eq 0 ] || SUDO="sudo"
CPUS="$(nproc)"
JOBS="${JOBS:-$(( CPUS > 8 ? 8 : CPUS ))}"

if [ "$STAGE" = all ]; then
  echo "==> 1/4 system packages"
  export DEBIAN_FRONTEND=noninteractive
  # Another setup may hold the apt lock (several modules on one pod): wait for it.
  $SUDO apt-get -o DPkg::Lock::Timeout=600 update
  $SUDO apt-get -o DPkg::Lock::Timeout=600 install -y --no-install-recommends \
    ca-certificates git build-essential cmake pkg-config \
    libeigen3-dev libopencv-dev \
    python3 python3-venv python3-dev python3-pip
fi

if [ "$STAGE" = all ] || [ "$STAGE" = python ]; then
  echo "==> 2/4 Python environment"
  if [ ! -x "$PYTHON" ]; then
    python3 -m venv "$VENV"
  fi
  "$PYTHON" -m pip install --upgrade pip
  "$PYTHON" -m pip install -r "$KOSHA/requirements.txt"
fi

if [ "$STAGE" = all ] || [ "$STAGE" = build ]; then
  echo "==> 3/4 R-VIO without ROS (rvio_offline)"
  mkdir -p "$BUILD_DIR"
  cmake -S "$RVIO" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DRVIO_BUILD_ROS=OFF
  cmake --build "$BUILD_DIR" --target rvio_offline -j"$JOBS"
  [ -x "$BINARY" ] || { echo "the build did not produce $BINARY" >&2; exit 1; }
  echo "built: $BINARY"
fi

if [ "$STAGE" = all ] || [ "$STAGE" = check ]; then
  echo "==> 4/4 checks"
  [ -x "$PYTHON" ] || { echo "no Python environment at $VENV" >&2; exit 1; }
  [ -x "$BINARY" ] || { echo "no rvio_offline at $BINARY" >&2; exit 1; }
  # Without arguments rvio_offline prints its usage and returns 1.
  usage="$("$BINARY" 2>&1 || true)"
  case "$usage" in *"Usage: rvio_offline"*) echo "rvio_offline starts";; *) echo "rvio_offline does not start: $usage" >&2; exit 1;; esac
  cd "$KOSHA"
  "$PYTHON" - <<'PYEOF'
import cv2, kornia, numpy, scipy, torch

print(f"torch {torch.__version__}, kornia {kornia.__version__}, opencv {cv2.__version__}, "
      f"numpy {numpy.__version__}, scipy {scipy.__version__}")
assert hasattr(cv2, "USAC_MAGSAC"), "this OpenCV build has no MAGSAC++"
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("WARNING: torch sees no GPU; the front end would run on the CPU (slow)")

# Downloads the DISK and LightGlue weights (once) and loads both networks.
from kosha_rvio.calibration import Calibration
from kosha_rvio.frontend import LearnedFrontend

calib = Calibration(fx=240.0, fy=240.0, cx=320.0, cy=240.0, width=640, height=480,
                    T_imu_cam=numpy.eye(4), imu_noise={}, imu_noise_source="")
frontend = LearnedFrontend(calib)
rng = numpy.random.default_rng(0)
image = cv2.GaussianBlur((rng.random((480, 640)) * 255).astype(numpy.uint8), (0, 0), 2.0)
first = frontend.process(image)
second = frontend.process(numpy.roll(image, 3, axis=1))  # shifted by 3 px
print(f"DISK + LightGlue + MAGSAC++ loaded on {frontend.device}: {first.num_detected} keypoints, "
      f"{second.num_tracked} of {len(first.ids)} tracks continued on a shifted copy")
assert first.num_detected > 0, "DISK found no keypoints on the test image"
PYEOF
fi

cat <<EOF2

Done. Next:
  cd $KOSHA
  bash scripts/run_benchmark.sh smoke     # 300 images of R_01_easy, checks every stage
  bash scripts/run_benchmark.sh small     # first 1000 images of R_01_easy vs ground truth
  bash scripts/run_benchmark.sh full      # R_01_easy R_02_easy R_03_easy complete vs ground truth
EOF2
