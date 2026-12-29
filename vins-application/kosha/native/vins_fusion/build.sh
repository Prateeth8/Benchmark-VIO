#!/usr/bin/env bash
# Builds $BUILD_ROOT/bin/kosha_vins_fusion.
#
# Environment (set by scripts/setup_runpod.sh):
#   BUILD_ROOT  persistent build folder of all systems
#   KOSHA_DIR   the kosha/ folder of this repository
#   JOBS        parallel compile jobs (default: number of processors)
#   FORCE=1     prepare the sources and build again from nothing
#
# Unlike the other systems nothing is cloned: the estimator sources are in
# this repository (vins_estimator/, camera_models/ next to kosha/; engcang's
# copy of VINS-Fusion, upstream commit named in README.md), so they are pinned
# by the commit of the repository. They are not edited in place: this script
# copies them to $BUILD_ROOT/vins_fusion/src, applies patches/*.patch there
# and replaces the ROS visualization by stub/visualization.{h,cpp}.
set -euo pipefail

: "${BUILD_ROOT:?set BUILD_ROOT}"
: "${KOSHA_DIR:?set KOSHA_DIR}"
JOBS="${JOBS:-$(nproc)}"
FORCE="${FORCE:-0}"

NATIVE="$(cd "$KOSHA_DIR/native/vins_fusion" && pwd)"
REPO="$(cd "$KOSHA_DIR/.." && pwd)"
SYS="$BUILD_ROOT/vins_fusion"
SRC="$SYS/src"
BUILD="$SYS/build"
BIN="$BUILD_ROOT/bin/kosha_vins_fusion"

for d in "$REPO/vins_estimator/src" "$REPO/camera_models/src" "$REPO/camera_models/include"; do
  if [ ! -d "$d" ]; then
    echo "build.sh: $d is missing; the VINS-Fusion sources belong to this repository" >&2
    exit 1
  fi
done
for tool in git cmake c++ sha256sum; do
  command -v "$tool" > /dev/null || { echo "build.sh: $tool is not installed (see apt.txt)" >&2; exit 1; }
done

mkdir -p "$SYS" "$BUILD_ROOT/bin"

# Everything the prepared source copy is made from, as one checksum.
source_stamp() {
  {
    (cd "$REPO" && find vins_estimator/src camera_models/src camera_models/include -type f -print0 \
        | LC_ALL=C sort -z | xargs -0 sha256sum)
    (cd "$NATIVE" && find patches stub -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum)
  } | sha256sum | cut -d' ' -f1
}
# Everything the binary is made from besides that copy.
runner_stamp() {
  {
    (cd "$NATIVE" && find kosha_vins_fusion.cpp CMakeLists.txt ros_shim -type f -print0 \
        | LC_ALL=C sort -z | xargs -0 sha256sum)
    sha256sum "$KOSHA_DIR/native/common/kosha_io.hpp"
  } | sha256sum | cut -d' ' -f1
}

if [ "$FORCE" = "1" ]; then
  rm -rf "$SRC" "$BUILD" "$SYS/source.stamp" "$SYS/binary.stamp"
fi

WANT_SOURCE="$(source_stamp)"
if [ ! -f "$SYS/source.stamp" ] || [ "$(cat "$SYS/source.stamp")" != "$WANT_SOURCE" ]; then
  echo "== vins_fusion: preparing the sources in $SRC"
  rm -rf "$SRC" "$SYS/source.stamp" "$SYS/binary.stamp"
  mkdir -p "$SRC/vins_estimator" "$SRC/camera_models"
  cp -r "$REPO/vins_estimator/src" "$SRC/vins_estimator/src"
  cp -r "$REPO/camera_models/src" "$SRC/camera_models/src"
  cp -r "$REPO/camera_models/include" "$SRC/camera_models/include"
  # A repository of its own, so that "git apply" takes the paths of the patch
  # from this folder even when BUILD_ROOT lies inside another checkout.
  git -C "$SRC" init -q
  for patch in "$NATIVE"/patches/*.patch; do
    echo "   applying $(basename "$patch")"
    git -C "$SRC" apply --whitespace=nowarn "$patch"
  done
  # ROS-free replacements; the files of the ROS node are removed so that
  # nothing can pick them up by accident.
  cp "$NATIVE/stub/visualization.h" "$NATIVE/stub/visualization.cpp" "$SRC/vins_estimator/src/utility/"
  rm -f "$SRC/vins_estimator/src/utility/CameraPoseVisualization.h" \
        "$SRC/vins_estimator/src/utility/CameraPoseVisualization.cpp" \
        "$SRC/vins_estimator/src/rosNodeTest.cpp"
  echo "$WANT_SOURCE" > "$SYS/source.stamp"
else
  echo "== vins_fusion: sources in $SRC are up to date"
fi

WANT_BINARY="$WANT_SOURCE-$(runner_stamp)"
if [ -x "$BIN" ] && [ -f "$SYS/binary.stamp" ] && [ "$(cat "$SYS/binary.stamp")" = "$WANT_BINARY" ]; then
  echo "== vins_fusion: $BIN is up to date (FORCE=1 rebuilds)"
  exit 0
fi

echo "== vins_fusion: configuring"
rm -f "$SYS/binary.stamp"
cmake -S "$NATIVE" -B "$BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DVINS_SRC="$SRC"
echo "== vins_fusion: compiling with $JOBS jobs"
cmake --build "$BUILD" --target kosha_vins_fusion -j "$JOBS"

install -m 755 "$BUILD/kosha_vins_fusion" "$BIN"
echo "$WANT_BINARY" > "$SYS/binary.stamp"
echo "== vins_fusion: installed $BIN"
