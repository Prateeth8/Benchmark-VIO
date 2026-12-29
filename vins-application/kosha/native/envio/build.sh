#!/usr/bin/env bash
# Builds $BUILD_ROOT/bin/kosha_envio: EnVIO at a pinned commit, patched
# (patches/), compiled without ROS together with the runner of this folder.
#
#   BUILD_ROOT=/path JOBS=8 KOSHA_DIR=/path/to/kosha bash build.sh
#
# Running it again does nothing if the sources, the patches and the pinned
# commit are unchanged; FORCE=1 rebuilds from a clean checkout.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KOSHA_DIR="${KOSHA_DIR:-$(cd "$HERE/../.." && pwd)}"
: "${BUILD_ROOT:?set BUILD_ROOT to the folder that holds the builds}"
JOBS="${JOBS:-$(nproc)}"
FORCE="${FORCE:-0}"

ENVIO_URL="https://github.com/lastflowers/envio.git"
ENVIO_COMMIT="15906141e57c85addb0b270a5b23013aa345e79b"   # master, 2023-05-02

NATIVE="$KOSHA_DIR/native/envio"
ROOT="$BUILD_ROOT/envio"
SRC="$ROOT/envio"
BUILD="$ROOT/build"
BIN="$BUILD_ROOT/bin/kosha_envio"
STAMP="$ROOT/build.stamp"
mkdir -p "$ROOT" "$BUILD_ROOT/bin"

# What the binary depends on: the pinned commit and every file of this adapter.
signature() {
  {
    echo "$ENVIO_COMMIT"
    find "$NATIVE" "$KOSHA_DIR/native/common" -type f \
      \( -name '*.cpp' -o -name '*.h' -o -name '*.hpp' -o -name '*.patch' -o -name 'CMakeLists.txt' \) \
      -print0 | sort -z | xargs -0 sha256sum
  } | sha256sum | cut -d' ' -f1
}
SIG="$(signature)"

if [ "$FORCE" != "1" ] && [ -x "$BIN" ] && [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$SIG" ]; then
  echo "envio: $BIN is up to date"
  exit 0
fi
if [ "$FORCE" = "1" ]; then
  rm -rf "$BUILD" "$STAMP"
fi

# --- upstream at the pinned commit ------------------------------------------
if [ ! -d "$SRC/.git" ]; then
  rm -rf "$SRC"
  git clone "$ENVIO_URL" "$SRC"
fi
if ! git -C "$SRC" cat-file -e "$ENVIO_COMMIT^{commit}" 2>/dev/null; then
  git -C "$SRC" fetch origin
fi
# A clean tree at the pinned commit, then the patches: the same result on
# every run, also after an interrupted one.
git -C "$SRC" -c advice.detachedHead=false checkout -q -f "$ENVIO_COMMIT"
git -C "$SRC" reset -q --hard "$ENVIO_COMMIT"
git -C "$SRC" clean -q -fd
for patch in "$NATIVE"/patches/*.patch; do
  echo "envio: applying $(basename "$patch")"
  git -C "$SRC" apply --whitespace=nowarn "$patch"
done

# --- build ------------------------------------------------------------------
cmake -S "$NATIVE" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DENVIO_DIR="$SRC" \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build "$BUILD" -j "$JOBS"
install -m 755 "$BUILD/kosha_envio" "$BIN"
echo "$SIG" > "$STAMP"
echo "envio: built $BIN"
