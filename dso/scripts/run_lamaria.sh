#!/usr/bin/env bash
# Run the pipeline on LaMAria training sequences, one process per sequence, and
# compare the results with the ground truth.
#
#   bash scripts/run_lamaria.sh                               R_01_easy R_02_easy R_03_easy
#   bash scripts/run_lamaria.sh R_01_easy --max-frames 1000   the 1000-frame test
#   bash scripts/run_lamaria.sh R_01_easy R_02_easy           selected sequences
#   bash scripts/run_lamaria.sh R_01_easy --no-dso            extra run_dso.py options
#
# Arguments that do not start with "-" are sequence names; everything from the
# first option on is passed to run_dso.py unchanged.
#
# Input:  $DATA_ROOT/<tag>/{cam0,cam1,imu0,calibration.json,gt/pose_gt.txt}
# Output: $OUTPUT_ROOT/<tag>/<run-name>/ (with run.log); run-name is the date
# and time unless RUN_NAME is set, so nothing is overwritten. A failing
# sequence does not stop the others. At the end: a table of all sequences
# (scripts/compare_runs.py), also written to $OUTPUT_ROOT/comparison_<run-name>.md.
#
# BASALT_ROOT: results of Basalt-VIO-Kosha to put next to these, e.g.
#   BASALT_ROOT=/workspace/prateeth/lamaria/basalt-vio-out/version4
# (the newest run of each sequence there is taken).
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -z "${PYTHON:-}" ]; then
  PYTHON="$ROOT/../.venv/bin/python"; [ -x "$PYTHON" ] || PYTHON=python3
fi
DATA_ROOT="${DATA_ROOT:-/workspace/prateeth/lamaria/data/training}"
VERSION="${VERSION:-version1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/workspace/prateeth/lamaria/benchmark-vio-out/dso/$VERSION}"

TAGS=()
while [ $# -gt 0 ] && [[ "$1" != -* ]]; do
  TAGS+=("$1"); shift
done
EXTRA=("$@")
if [ ${#TAGS[@]} -eq 0 ]; then
  TAGS=(R_01_easy R_02_easy R_03_easy)
fi

cd "$ROOT"
RUN_NAME="${RUN_NAME:-$(date +%Y%m%d_%H%M%S)}"
echo "run name: $RUN_NAME, results under: $OUTPUT_ROOT"

FAILED=()
RUNS=()
for tag in "${TAGS[@]}"; do
  out="$OUTPUT_ROOT/$tag/$RUN_NAME"
  mkdir -p "$out"
  RUNS+=("$out")
  echo "=== $tag -> $out"
  "$PYTHON" run_dso.py "$tag" --data-root "$DATA_ROOT" \
      --output-root "$OUTPUT_ROOT" --run-name "$RUN_NAME" \
      ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee "$out/run.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || FAILED+=("$tag")
done

echo
COMPARE=("$PYTHON" scripts/compare_runs.py "${RUNS[@]}" --output "$OUTPUT_ROOT/comparison_$RUN_NAME.md")
if [ -n "${BASALT_ROOT:-}" ]; then COMPARE+=(--basalt-root "$BASALT_ROOT"); fi
"${COMPARE[@]}" || true

if [ ${#FAILED[@]} -gt 0 ]; then
  echo "FAILED: ${FAILED[*]}" >&2
  exit 1
fi
