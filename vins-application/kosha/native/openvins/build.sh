#!/usr/bin/env bash
# Builds $BUILD_ROOT/bin/kosha_openvins: OpenVINS at a pinned commit, compiled
# without ROS together with the runner of this folder (main.cpp).
#
# Environment (see kosha/docs/adapter_contract.md):
#   BUILD_ROOT  folder for the sources and builds of all systems (required)
#   JOBS        parallel compile jobs (default: number of processors)
#   KOSHA_DIR   the kosha/ folder (default: two levels above this script)
#   FORCE=1     remove the checkout and the build folder and start again
# Running it again continues an interrupted build and does nothing when the
# binary is up to date.
set -euo pipefail

OPENVINS_URL="https://github.com/rpng/open_vins.git"
# master of rpng/open_vins on 2025-11-30. A commit of master and not the last
# release tag (v2.7), because this is the revision whose sources were read for
# the adapter; it has the Ceres 2.2 (Manifold) branch in ov_init.
OPENVINS_COMMIT="69488123ed9362dd44b6f28e7f4680abbff1442b"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${BUILD_ROOT:?set BUILD_ROOT to the folder for sources and builds}"
JOBS="${JOBS:-$(nproc)}"
KOSHA_DIR="${KOSHA_DIR:-$(cd "$HERE/../.." && pwd)}"
FORCE="${FORCE:-0}"

SYSTEM_DIR="$BUILD_ROOT/openvins"
SOURCE_DIR="$SYSTEM_DIR/open_vins"
BUILD_DIR="$SYSTEM_DIR/build"
BIN_DIR="$BUILD_ROOT/bin"
BINARY="$BIN_DIR/kosha_openvins"
STAMP="$SYSTEM_DIR/built.stamp"

log() { echo "[openvins] $*"; }

# What the installed binary was built from: the upstream commit and the files
# of this adapter.
signature() {
  {
    echo "$OPENVINS_COMMIT"
    cat "$HERE/CMakeLists.txt" "$HERE/main.cpp" "$HERE/kosha_pose.hpp" "$HERE/kosha_prelude.hpp" \
        "$HERE/test_pose.cpp" "$KOSHA_DIR/native/common/kosha_io.hpp"
    if compgen -G "$HERE/patches/*.patch" > /dev/null; then cat "$HERE"/patches/*.patch; fi
  } | sha256sum | cut -d' ' -f1
}

if [ "$FORCE" = "1" ]; then
  log "FORCE=1: removing $SOURCE_DIR and $BUILD_DIR"
  rm -rf "$SOURCE_DIR" "$BUILD_DIR" "$STAMP"
fi

SIGNATURE="$(signature)"
if [ -x "$BINARY" ] && [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$SIGNATURE" ]; then
  log "up to date: $BINARY"
  exit 0
fi

mkdir -p "$SYSTEM_DIR" "$BIN_DIR"

# ---- sources at the pinned commit -------------------------------------------
# Only this commit is fetched: the history of the repository holds several
# hundred megabytes of documentation images.
current_commit=""
if [ -d "$SOURCE_DIR/.git" ]; then
  current_commit="$(git -C "$SOURCE_DIR" rev-parse HEAD 2>/dev/null || true)"
fi
if [ "$current_commit" != "$OPENVINS_COMMIT" ]; then
  log "fetching $OPENVINS_URL at $OPENVINS_COMMIT"
  rm -rf "$SOURCE_DIR"
  mkdir -p "$SOURCE_DIR"
  git -C "$SOURCE_DIR" init -q
  git -C "$SOURCE_DIR" remote add origin "$OPENVINS_URL"
  if ! git -C "$SOURCE_DIR" fetch -q --depth 1 origin "$OPENVINS_COMMIT"; then
    log "shallow fetch of the commit failed, fetching the whole history"
    git -C "$SOURCE_DIR" fetch -q origin
  fi
  git -C "$SOURCE_DIR" checkout -q "$OPENVINS_COMMIT"
  rm -f "$SYSTEM_DIR/patched.stamp"
fi

# ---- patches (none are needed at this commit; kept for later pins) ----------
if compgen -G "$HERE/patches/*.patch" > /dev/null && [ ! -f "$SYSTEM_DIR/patched.stamp" ]; then
  git -C "$SOURCE_DIR" checkout -q -- .
  for patch in "$HERE"/patches/*.patch; do
    log "applying $(basename "$patch")"
    git -C "$SOURCE_DIR" apply "$patch"
  done
  touch "$SYSTEM_DIR/patched.stamp"
fi

# ---- build -------------------------------------------------------------------
log "configuring"
cmake -S "$HERE" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DOPENVINS_DIR="$SOURCE_DIR" \
  -DOPENVINS_COMMIT="$OPENVINS_COMMIT" \
  -DKOSHA_COMMON_DIR="$KOSHA_DIR/native/common"

log "compiling with $JOBS jobs"
cmake --build "$BUILD_DIR" -j "$JOBS"

log "testing the quaternion conversion"
"$BUILD_DIR/kosha_openvins_test_pose"

install -m 755 "$BUILD_DIR/kosha_openvins" "$BINARY"
echo "$SIGNATURE" > "$STAMP"
log "installed $BINARY"
