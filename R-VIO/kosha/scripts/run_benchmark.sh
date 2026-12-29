#!/usr/bin/env bash
# R-VIO with the DISK + LightGlue + MAGSAC++ front end on the LaMAria training
# sequences, in stages. A stage that fails stops the script, so GPU time is not
# spent on a broken setup.
#
#   bash scripts/run_benchmark.sh smoke      simple test: 300 images of R_01_easy end to end, outputs checked
#   bash scripts/run_benchmark.sh small      first 1000 images of R_01_easy, compared with the ground truth
#   bash scripts/run_benchmark.sh full       R_01_easy R_02_easy R_03_easy complete, compared with the ground truth
#   bash scripts/run_benchmark.sh all        the three stages in order
#   bash scripts/run_benchmark.sh full R_01_easy R_04_medium     other sequences
#
# Input:   $DATA_ROOT/<tag>/{cam0,imu0,calibration.json,gt/pose_gt.txt}
# Output:  $OUTPUT_ROOT/<tag>/<stage>_<date_time>/   (with run.log)
#          $OUTPUT_ROOT/summary_<stage>_<date_time>.csv
# Paths are set in scripts/pod_env.sh (DATA_ROOT, OUTPUT_ROOT, BUILD_DIR, VENV).
#
# Environment:
#   EXTRA="..."        options for run_rvio.py, e.g. EXTRA="--klt" or
#                      EXTRA="--init-velocity-sigma 0.5 --init-gravity-sigma 0.05"
#   SMOKE_FRAMES=300   SMALL_FRAMES=1000   STAMP=<date_time>
set -uo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/pod_env.sh"
SMOKE_FRAMES="${SMOKE_FRAMES:-300}"
SMALL_FRAMES="${SMALL_FRAMES:-1000}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
read -r -a EXTRA_ARGS <<< "${EXTRA:-}"

STAGE="${1:-all}"
[ $# -gt 0 ] && shift
TAGS=("$@")
[ ${#TAGS[@]} -eq 0 ] && TAGS=(R_01_easy R_02_easy R_03_easy)

stage() { echo; echo "################ $*"; }
stop() { echo; echo "STOPPED: $*" >&2; exit 1; }

case "$STAGE" in all|smoke|small|full) ;; *) stop "unknown stage '$STAGE' (all, smoke, small, full)";; esac
[ -x "$PYTHON" ] || stop "no Python environment at $VENV; run  bash scripts/setup_pod.sh"
[ -x "$BINARY" ] || stop "no rvio_offline at $BINARY; run  bash scripts/setup_pod.sh"
[ -d "$DATA_ROOT" ] || stop "DATA_ROOT $DATA_ROOT does not exist"
cd "$KOSHA"

# run_one TAG RUN_NAME MAX_FRAMES
run_one() {
  local tag="$1" name="$2" frames="$3"
  local out="$OUTPUT_ROOT/$tag/$name"
  [ -d "$DATA_ROOT/$tag" ] || { echo "sequence folder $DATA_ROOT/$tag does not exist" >&2; return 1; }
  mkdir -p "$out"
  "$PYTHON" run_rvio.py "$tag" --data-root "$DATA_ROOT" --output-root "$OUTPUT_ROOT" \
      --run-name "$name" --binary "$BINARY" --max-frames "$frames" \
      ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} 2>&1 | tee "$out/run.log"
  return "${PIPESTATUS[0]}"
}

summary() {  # summary RUN_NAME TAG...
  local name="$1"; shift
  "$PYTHON" scripts/summarize.py "$OUTPUT_ROOT" "$name" "$@" --csv "$OUTPUT_ROOT/summary_$name.csv"
}

if [ "$STAGE" = all ] || [ "$STAGE" = smoke ]; then
  stage "smoke: $SMOKE_FRAMES images of ${TAGS[0]}"
  run_one "${TAGS[0]}" "smoke_$STAMP" "$SMOKE_FRAMES" \
    || stop "the smoke run failed (log: $OUTPUT_ROOT/${TAGS[0]}/smoke_$STAMP/run.log); fix this before any longer run"
  "$PYTHON" scripts/check_run.py "$OUTPUT_ROOT/${TAGS[0]}/smoke_$STAMP" --frames "$SMOKE_FRAMES" \
    || stop "the smoke run produced unusable output"
  echo "SMOKE TEST PASSED"
fi

if [ "$STAGE" = all ] || [ "$STAGE" = small ]; then
  stage "small: first $SMALL_FRAMES images of ${TAGS[0]}"
  run_one "${TAGS[0]}" "small_$STAMP" "$SMALL_FRAMES" \
    || { summary "small_$STAMP" "${TAGS[0]}"; stop "the small run failed (log: $OUTPUT_ROOT/${TAGS[0]}/small_$STAMP/run.log)"; }
  "$PYTHON" scripts/check_run.py "$OUTPUT_ROOT/${TAGS[0]}/small_$STAMP" --frames "$SMALL_FRAMES" \
    || stop "the small run produced unusable output"
  summary "small_$STAMP" "${TAGS[0]}"
fi

if [ "$STAGE" = all ] || [ "$STAGE" = full ]; then
  stage "full: ${TAGS[*]}"
  FAILED=()
  for tag in "${TAGS[@]}"; do
    run_one "$tag" "full_$STAMP" 0 || FAILED+=("$tag")   # a failing sequence does not stop the others
  done
  summary "full_$STAMP" "${TAGS[@]}"
  [ ${#FAILED[@]} -eq 0 ] || stop "not ok: ${FAILED[*]}"
fi
echo
echo "done: stage '$STAGE' (results under $OUTPUT_ROOT)"
