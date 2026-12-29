#!/usr/bin/env bash
# Builds $BUILD_ROOT/bin/kosha_dmvio: DM-VIO at a pinned commit with the patch
# of this folder, compiled without Pangolin together with the runner
# (kosha_dmvio.cpp). GTSAM is not an Ubuntu package and is built first, under
# $BUILD_ROOT/dmvio/deps.
#
# Environment (see kosha/docs/adapter_contract.md):
#   BUILD_ROOT  folder for the sources and builds of all systems (required)
#   JOBS        parallel compile jobs (default: number of processors)
#   KOSHA_DIR   the kosha/ folder (default: two levels above this script)
#   FORCE=1     remove the checkouts and the build folders and start again
#   DMVIO_BUILD_TYPE  CMake build type of DM-VIO (default Release)
#   GTSAM_COMMIT      another GTSAM revision (default: tag 4.2a6, see below)
# Running it again continues an interrupted build and does nothing when the
# binary is up to date.
set -euo pipefail

DMVIO_URL="https://github.com/lukasvst/dm-vio.git"
# master of lukasvst/dm-vio (last commit 2024-10-22): the revision whose
# sources were read for the adapter and that the patch is made against.
DMVIO_COMMIT="e306328098e08facbec1bfd45d22e19c77a3ccad"

GTSAM_URL="https://github.com/borglab/gtsam.git"
# Tag 4.2a6, the version DM-VIO's README asks for ("newer gtsam versions might
# not work").
GTSAM_COMMIT="${GTSAM_COMMIT:-fb3f42f7f67cfc7420b1f89bc361037fd7f57bd6}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${BUILD_ROOT:?set BUILD_ROOT to the folder for sources and builds}"
JOBS="${JOBS:-$(nproc)}"
KOSHA_DIR="${KOSHA_DIR:-$(cd "$HERE/../.." && pwd)}"
FORCE="${FORCE:-0}"
DMVIO_BUILD_TYPE="${DMVIO_BUILD_TYPE:-Release}"

SYSTEM_DIR="$BUILD_ROOT/dmvio"
SOURCE_DIR="$SYSTEM_DIR/dm-vio"
BUILD_DIR="$SYSTEM_DIR/build"
DEPS_DIR="$SYSTEM_DIR/deps"
GTSAM_SOURCE="$DEPS_DIR/gtsam"
GTSAM_BUILD="$DEPS_DIR/gtsam-build"
GTSAM_PREFIX="$DEPS_DIR/install"
GTSAM_STAMP="$DEPS_DIR/gtsam.stamp"
BIN_DIR="$BUILD_ROOT/bin"
BINARY="$BIN_DIR/kosha_dmvio"
STAMP="$SYSTEM_DIR/built.stamp"
PATCH_STAMP="$SYSTEM_DIR/patched.stamp"

log() { echo "[dmvio] $*"; }

# What the installed binary was built from.
patch_signature() {
  { echo "$DMVIO_COMMIT"; cat "$HERE"/patches/*.patch; } | sha256sum | cut -d' ' -f1
}
signature() {
  {
    echo "$DMVIO_COMMIT $GTSAM_COMMIT $DMVIO_BUILD_TYPE"
    cat "$HERE/CMakeLists.txt" "$HERE/kosha_dmvio.cpp" "$HERE/kosha_dmvio_hooks.h" \
        "$KOSHA_DIR/native/common/kosha_io.hpp" "$HERE"/patches/*.patch
  } | sha256sum | cut -d' ' -f1
}

if [ "$FORCE" = "1" ]; then
  log "FORCE=1: removing $SYSTEM_DIR (sources, GTSAM and build folders)"
  rm -rf "$SOURCE_DIR" "$BUILD_DIR" "$DEPS_DIR" "$STAMP" "$PATCH_STAMP"
fi

SIGNATURE="$(signature)"
if [ -x "$BINARY" ] && [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$SIGNATURE" ]; then
  log "up to date: $BINARY"
  exit 0
fi

mkdir -p "$SYSTEM_DIR" "$DEPS_DIR" "$BIN_DIR"

# Fetches one commit of a repository into a folder (no history).
fetch_commit() {  # url commit folder
  local url="$1" commit="$2" dir="$3"
  if [ -d "$dir/.git" ] && [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null || true)" = "$commit" ]; then
    return 0
  fi
  rm -rf "$dir"
  mkdir -p "$dir"
  git -C "$dir" init -q
  git -C "$dir" remote add origin "$url"
  if ! git -C "$dir" fetch -q --depth 1 origin "$commit"; then
    log "the server refused to send the single commit; fetching the whole repository"
    git -C "$dir" fetch -q origin
  fi
  git -C "$dir" -c advice.detachedHead=false checkout -q "$commit"
}

# CMake 4 refuses projects that ask for a CMake older than 3.5.
CMAKE_COMPAT=()
if [ "$(cmake --version | head -n1 | sed 's/[^0-9]*\([0-9]*\).*/\1/')" -ge 4 ]; then
  CMAKE_COMPAT=(-DCMAKE_POLICY_VERSION_MINIMUM=3.5)
fi

# ---- GTSAM -------------------------------------------------------------------
# The flags of DM-VIO's README (Pose3/Rot3 exponential map, system Eigen, no
# -march=native), without tests, examples, the unstable part and the wrappers.
# TBB is switched off: GTSAM then needs no particular TBB version, and DM-VIO
# does not use it. "-include cstdint" supplies the header that GCC 13 no longer
# includes indirectly.
if [ -f "$GTSAM_STAMP" ] && [ "$(cat "$GTSAM_STAMP")" = "$GTSAM_COMMIT" ] \
   && [ -f "$GTSAM_PREFIX/lib/cmake/GTSAM/GTSAMConfig.cmake" ]; then
  log "GTSAM is built: $GTSAM_PREFIX"
else
  log "fetching GTSAM $GTSAM_COMMIT"
  fetch_commit "$GTSAM_URL" "$GTSAM_COMMIT" "$GTSAM_SOURCE"
  log "configuring GTSAM"
  cmake -S "$GTSAM_SOURCE" -B "$GTSAM_BUILD" "${CMAKE_COMPAT[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$GTSAM_PREFIX" \
    -DCMAKE_CXX_FLAGS="-include cstdint -w" \
    -DGTSAM_POSE3_EXPMAP=ON \
    -DGTSAM_ROT3_EXPMAP=ON \
    -DGTSAM_USE_SYSTEM_EIGEN=ON \
    -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF \
    -DGTSAM_WITH_TBB=OFF \
    -DGTSAM_BUILD_TESTS=OFF \
    -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF \
    -DGTSAM_BUILD_UNSTABLE=OFF \
    -DGTSAM_BUILD_PYTHON=OFF \
    -DGTSAM_INSTALL_MATLAB_TOOLBOX=OFF \
    -DGTSAM_UNSTABLE_BUILD_PYTHON=OFF
  log "building GTSAM with $JOBS jobs (about 10 to 20 minutes on 8 cores)"
  cmake --build "$GTSAM_BUILD" -j "$JOBS"
  cmake --install "$GTSAM_BUILD" > "$DEPS_DIR/gtsam-install.log"
  echo "$GTSAM_COMMIT" > "$GTSAM_STAMP"
  log "GTSAM installed in $GTSAM_PREFIX"
fi

# ---- DM-VIO at the pinned commit, patched --------------------------------------
PATCH_SIGNATURE="$(patch_signature)"
if [ -d "$SOURCE_DIR/.git" ] && [ -f "$PATCH_STAMP" ] && [ "$(cat "$PATCH_STAMP")" = "$PATCH_SIGNATURE" ]; then
  log "DM-VIO sources are patched: $SOURCE_DIR"
else
  log "fetching DM-VIO $DMVIO_COMMIT"
  rm -f "$PATCH_STAMP"
  fetch_commit "$DMVIO_URL" "$DMVIO_COMMIT" "$SOURCE_DIR"
  # Back to the pinned state before the patches are applied (again).
  git -C "$SOURCE_DIR" checkout -q -- .
  for patch in "$HERE"/patches/*.patch; do
    log "applying $(basename "$patch")"
    git -C "$SOURCE_DIR" apply --whitespace=nowarn "$patch"
  done
  echo "$PATCH_SIGNATURE" > "$PATCH_STAMP"
fi

# ---- the runner ---------------------------------------------------------------
log "configuring kosha_dmvio ($DMVIO_BUILD_TYPE)"
cmake -S "$HERE" -B "$BUILD_DIR" "${CMAKE_COMPAT[@]}" \
  -DCMAKE_BUILD_TYPE="$DMVIO_BUILD_TYPE" \
  -DDMVIO_DIR="$SOURCE_DIR" \
  -DKOSHA_COMMON_DIR="$KOSHA_DIR/native/common" \
  -DGTSAM_DIR="$GTSAM_PREFIX/lib/cmake/GTSAM" \
  -DCMAKE_PREFIX_PATH="$GTSAM_PREFIX" \
  -DCMAKE_INSTALL_RPATH="$GTSAM_PREFIX/lib" \
  -DCMAKE_BUILD_RPATH="$GTSAM_PREFIX/lib"
log "building kosha_dmvio with $JOBS jobs"
cmake --build "$BUILD_DIR" -j "$JOBS"

# The binary keeps the path of libgtsam.so (build RPATH), so it runs from
# $BUILD_ROOT/bin without LD_LIBRARY_PATH.
install -m 755 "$BUILD_DIR/kosha_dmvio" "$BINARY"
echo "$SIGNATURE" > "$STAMP"
log "installed $BINARY"
