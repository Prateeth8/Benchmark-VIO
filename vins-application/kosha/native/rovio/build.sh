#!/usr/bin/env bash
# Builds $BUILD_ROOT/bin/kosha_rovio (see kosha/docs/adapter_contract.md).
#
# Environment: BUILD_ROOT, JOBS, KOSHA_DIR (given by scripts/setup_runpod.sh),
#   FORCE=1               rebuild from the patched sources
#   ROVIO_NMAXFEATURE=25  feature slots of the filter state (compile-time)
#   ROVIO_NCAM=1          cameras used by the filter: 1, or 2 (not tested)
# Sources: $BUILD_ROOT/rovio/{rovio,kindr}; build tree: $BUILD_ROOT/rovio/build.
set -euo pipefail

: "${BUILD_ROOT:?BUILD_ROOT is not set}"
KOSHA_DIR="${KOSHA_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
JOBS="${JOBS:-2}"
FORCE="${FORCE:-}"
ROVIO_NMAXFEATURE="${ROVIO_NMAXFEATURE:-25}"
ROVIO_NCAM="${ROVIO_NCAM:-1}"

# Pinned upstream commits.
ROVIO_URL=https://github.com/ethz-asl/rovio
ROVIO_COMMIT=34735c0bfd786d44f6d21d31c0776290f1f91185      # master, 2024-01-10
LWF_COMMIT=0c8517a5eb19a00a4f8d36dac4ffdc45dac6a363        # submodule lightweight_filtering (bitbucket.org/bloesch) of that commit
KINDR_URL=https://github.com/ANYbotics/kindr
KINDR_COMMIT=244644419fb3f79039d4c8f3ea9fbb2195e84665      # master (git describe: 1.2.0-70)

HERE="$KOSHA_DIR/native/rovio"
WORK="$BUILD_ROOT/rovio"
BIN="$BUILD_ROOT/bin/kosha_rovio"
STAMP="$WORK/built.stamp"
CONFIG="rovio=$ROVIO_COMMIT lwf=$LWF_COMMIT kindr=$KINDR_COMMIT nmax=$ROVIO_NMAXFEATURE ncam=$ROVIO_NCAM"
mkdir -p "$WORK" "$BUILD_ROOT/bin"

case "$ROVIO_NCAM" in 1|2) ;; *) echo "ROVIO_NCAM must be 1 or 2" >&2; exit 1 ;; esac

if [ -z "$FORCE" ] && [ -x "$BIN" ] && [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$CONFIG" ]; then
  echo "kosha_rovio is built already ($CONFIG); FORCE=1 rebuilds"
  exit 0
fi

# fetch_at URL DIR COMMIT: a checkout of exactly COMMIT (kept if it is there).
fetch_at() {
  local url="$1" dir="$2" commit="$3"
  if [ ! -d "$dir/.git" ]; then
    rm -rf "$dir"
    git clone "$url" "$dir"
  fi
  if [ "$(git -C "$dir" rev-parse HEAD)" != "$commit" ]; then
    git -C "$dir" cat-file -e "$commit^{commit}" 2>/dev/null || git -C "$dir" fetch origin
    git -C "$dir" checkout --force --detach "$commit"
  fi
}

# apply_patch DIR FILE: applies FILE unless DIR holds its result already.
apply_patch() {
  local dir="$1" file="$2"
  if git -C "$dir" apply --check "$file" 2>/dev/null; then
    git -C "$dir" apply "$file"
    echo "applied $(basename "$file")"
  elif git -C "$dir" apply --reverse --check "$file" 2>/dev/null; then
    echo "$(basename "$file") is applied already"
  else
    echo "cannot apply $file to $dir" >&2
    git -C "$dir" apply --check "$file" || true
    exit 1
  fi
}

echo "== sources"
fetch_at "$ROVIO_URL" "$WORK/rovio" "$ROVIO_COMMIT"
git -C "$WORK/rovio" submodule update --init lightweight_filtering
if [ "$(git -C "$WORK/rovio/lightweight_filtering" rev-parse HEAD)" != "$LWF_COMMIT" ]; then
  echo "lightweight_filtering is not at $LWF_COMMIT" >&2
  exit 1
fi
fetch_at "$KINDR_URL" "$WORK/kindr" "$KINDR_COMMIT"

echo "== patches"
apply_patch "$WORK/rovio" "$HERE/patches/0001-rovio-external-tracks.patch"
apply_patch "$WORK/rovio/lightweight_filtering" "$HERE/patches/0002-lightweight_filtering-template-keyword.patch"

echo "== build ($CONFIG, $JOBS workers)"
rm -f "$STAMP"
[ -n "$FORCE" ] && rm -rf "$WORK/build"
cmake -S "$HERE" -B "$WORK/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DROVIO_DIR="$WORK/rovio" \
  -DKINDR_DIR="$WORK/kindr" \
  -DKOSHA_COMMON_DIR="$KOSHA_DIR/native/common" \
  -DROVIO_NMAXFEATURE="$ROVIO_NMAXFEATURE" \
  -DROVIO_NCAM="$ROVIO_NCAM"
cmake --build "$WORK/build" -j "$JOBS"

install -m 755 "$WORK/build/kosha_rovio" "$BIN"
echo "$CONFIG" > "$STAMP"
echo "installed $BIN"
