#!/usr/bin/env bash
# Builds $BUILD_ROOT/bin/kosha_orbslam2 (see README.md in this folder).
#
#   BUILD_ROOT  persistent folder of all systems (required)
#   JOBS        parallel compile jobs (default: number of processors)
#   KOSHA_DIR   the kosha/ folder (default: two levels above this script)
#   FORCE=1     throw away the checkout state and the build folder, rebuild
#   KOSHA_ORBSLAM2_VOCABULARY=0   do not unpack the ORB vocabulary (145 MB of
#               text, only read with --native-frontend)
#
# The script can be run again: finished steps are skipped, and CMake rebuilds
# only what changed.
set -euo pipefail

: "${BUILD_ROOT:?set BUILD_ROOT to the build folder}"
JOBS="${JOBS:-$(nproc)}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KOSHA_DIR="${KOSHA_DIR:-$(cd "$HERE/../.." && pwd)}"
NATIVE_DIR="$KOSHA_DIR/native/orbslam2"
FORCE="${FORCE:-0}"

UPSTREAM_URL="https://github.com/raulmur/ORB_SLAM2.git"
UPSTREAM_COMMIT="f2e6f51cdc8d067655d90a78c06261378e07e8f3"   # master, 2017-10-10

ROOT="$BUILD_ROOT/orbslam2"
SRC="$ROOT/ORB_SLAM2"
BUILD="$ROOT/build"
PATCH="$NATIVE_DIR/patches/kosha.patch"
STAMP="$ROOT/.kosha_patch_applied"
mkdir -p "$ROOT" "$BUILD_ROOT/bin"

# ---- 1. sources at the pinned commit ---------------------------------------
if [ ! -d "$SRC/.git" ]; then
  rm -rf "$SRC"
  git init -q "$SRC"
  git -C "$SRC" remote add origin "$UPSTREAM_URL"
fi
if ! git -C "$SRC" cat-file -e "$UPSTREAM_COMMIT^{commit}" 2>/dev/null; then
  echo "[orbslam2] fetching $UPSTREAM_URL at $UPSTREAM_COMMIT"
  git -C "$SRC" fetch -q --depth 1 origin "$UPSTREAM_COMMIT" \
    || git -C "$SRC" fetch -q origin
fi

# ---- 2. patch ----------------------------------------------------------------
# The stamp holds the checksum of the applied patch; a changed patch (or
# FORCE=1) restores the pinned sources and applies it again.
PATCH_SUM="$(sha256sum "$PATCH" | cut -d' ' -f1)"
if [ "$FORCE" = "1" ] || [ ! -f "$STAMP" ] || [ "$(cat "$STAMP")" != "$PATCH_SUM" ]; then
  echo "[orbslam2] checking out $UPSTREAM_COMMIT and applying $(basename "$PATCH")"
  rm -f "$STAMP"
  git -C "$SRC" -c advice.detachedHead=false checkout -q -f "$UPSTREAM_COMMIT"
  git -C "$SRC" apply --check "$PATCH"
  git -C "$SRC" apply "$PATCH"
  echo "$PATCH_SUM" > "$STAMP"
fi

# ---- 3. ORB vocabulary (ships inside the upstream repository) ---------------
if [ "${KOSHA_ORBSLAM2_VOCABULARY:-1}" != "0" ] && [ ! -s "$ROOT/ORBvoc.txt" ]; then
  echo "[orbslam2] unpacking the ORB vocabulary"
  rm -rf "$ROOT/voc_tmp"
  mkdir -p "$ROOT/voc_tmp"
  tar -xzf "$SRC/Vocabulary/ORBvoc.txt.tar.gz" -C "$ROOT/voc_tmp"
  mv "$ROOT/voc_tmp/ORBvoc.txt" "$ROOT/ORBvoc.txt"
  rm -rf "$ROOT/voc_tmp"
fi

# ---- 4. build ------------------------------------------------------------------
if [ "$FORCE" = "1" ]; then
  rm -rf "$BUILD"
fi
cmake -S "$NATIVE_DIR" -B "$BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DORB_SLAM2_DIR="$SRC" \
  ${KOSHA_CMAKE_ARGS:-}
cmake --build "$BUILD" -j "$JOBS"
install -m 755 "$BUILD/kosha_orbslam2" "$BUILD_ROOT/bin/kosha_orbslam2"
echo "[orbslam2] installed $BUILD_ROOT/bin/kosha_orbslam2"
