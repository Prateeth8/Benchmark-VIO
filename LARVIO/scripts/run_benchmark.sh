#!/usr/bin/env bash
# The three runs of LARVIO + DISK/LightGlue/MAGSAC++ on the LaMAria easy
# sequences (R_01_easy, R_02_easy, R_03_easy), each compared with the ground
# truth:
#
#   bash scripts/run_benchmark.sh smoke    simple test: 300 frames of R_01_easy, every stage
#   bash scripts/run_benchmark.sh 1000     the first 1000 frames of the three sequences
#   bash scripts/run_benchmark.sh full     the complete sequences
#   bash scripts/run_benchmark.sh          all three in this order; stops at the first failure
#
# Other sequences:      SEQUENCES="R_01_easy R_04_medium" bash scripts/run_benchmark.sh full
# run_larvio.py options: EXTRA="--set pub_frequency=20" bash scripts/run_benchmark.sh 1000
#
# Results: $OUTPUT_ROOT/<sequence>/<stage>_<date_time>/ and, per stage, the
# table $OUTPUT_ROOT/summary_<stage>_<date_time>.csv.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGE="${1:-all}"
STAMP="$(date +%Y%m%d_%H%M%S)"
read -r -a TAGS <<< "${SEQUENCES:-R_01_easy R_02_easy R_03_easy}"
read -r -a EXTRA_ARGS <<< "${EXTRA:-}"

case "$STAGE" in
  smoke|1000|full|all) ;;
  *) echo "unknown stage '$STAGE' (smoke, 1000, full, all)" >&2; exit 1;;
esac

if [ "$STAGE" = smoke ] || [ "$STAGE" = all ]; then
  echo "##### simple test"
  bash "$ROOT/scripts/smoke_test.sh" "${TAGS[0]}" || exit 1
fi

if [ "$STAGE" = 1000 ] || [ "$STAGE" = all ]; then
  echo
  echo "##### 1000 frames: ${TAGS[*]}"
  RUN_NAME="frames1000_$STAMP" bash "$ROOT/scripts/run_lamaria.sh" "${TAGS[@]}" \
      --max-frames 1000 ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} || exit 1
fi

if [ "$STAGE" = full ] || [ "$STAGE" = all ]; then
  echo
  echo "##### complete sequences: ${TAGS[*]}"
  RUN_NAME="full_$STAMP" bash "$ROOT/scripts/run_lamaria.sh" "${TAGS[@]}" \
      ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} || exit 1
fi
