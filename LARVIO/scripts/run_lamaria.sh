#!/usr/bin/env bash
# Run LARVIO + DISK/LightGlue/MAGSAC++ on LaMAria training sequences, one
# process per sequence, and print the comparison with the ground truth.
#
#   bash scripts/run_lamaria.sh                               R_01_easy R_02_easy R_03_easy
#   bash scripts/run_lamaria.sh R_01_easy R_02_easy           selected sequences
#   bash scripts/run_lamaria.sh R_01_easy --max-frames 1000   extra run_larvio.py options
#
# Arguments that do not start with "-" are sequence names; everything from the
# first option on is passed to run_larvio.py unchanged.
#
# Input:  $DATA_ROOT/<tag>/{cam0,imu0,calibration.json,gt/pose_gt.txt}
# Output: $OUTPUT_ROOT/<tag>/<run-name>/ (with run.log); run-name is the date
# and time unless RUN_NAME is set, so nothing is overwritten. A failing
# sequence does not stop the others.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
DATA_ROOT="${DATA_ROOT:-/workspace/prateeth/lamaria/data/training}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/workspace/prateeth/lamaria/benchmark-vio-out/larvio}"

TAGS=()
while [ $# -gt 0 ] && [[ "$1" != -* ]]; do
  TAGS+=("$1"); shift
done
EXTRA=("$@")
if [ ${#TAGS[@]} -eq 0 ]; then
  TAGS=(R_01_easy R_02_easy R_03_easy)
fi

cd "$ROOT"

# Stop once, before any sequence, if the setup was not done.
if [ ! -x "$PYTHON" ] || [ ! -x "${LARVIO_BIN:-$ROOT/build/larvio_tracks}" ]; then
  echo "The Python environment ($PYTHON) or the estimator" >&2
  echo "(${LARVIO_BIN:-$ROOT/build/larvio_tracks}) is missing." >&2
  echo "Set up once with:  bash $ROOT/scripts/setup_runpod.sh" >&2
  exit 1
fi

# One run name for all sequences, so every invocation gets its own folders:
#   $OUTPUT_ROOT/<tag>/<run-name>/
# Set RUN_NAME to choose it (e.g. RUN_NAME=pub20 bash scripts/run_lamaria.sh --set pub_frequency=20).
RUN_NAME="${RUN_NAME:-$(date +%Y%m%d_%H%M%S)}"
echo "run name: $RUN_NAME, results under: $OUTPUT_ROOT"

FAILED=()
for tag in "${TAGS[@]}"; do
  out="$OUTPUT_ROOT/$tag/$RUN_NAME"
  mkdir -p "$out"
  echo "=== $tag -> $out"
  "$PYTHON" run_larvio.py "$tag" --data-root "$DATA_ROOT" \
      --output-root "$OUTPUT_ROOT" --run-name "$RUN_NAME" \
      ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee "$out/run.log"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then
    FAILED+=("$tag")
  fi
done

echo
"$PYTHON" scripts/summarize_runs.py "$OUTPUT_ROOT" "$RUN_NAME" "${TAGS[@]}"

if [ ${#FAILED[@]} -gt 0 ]; then
  echo "FAILED: ${FAILED[*]}" >&2
  exit 1
fi
