#!/usr/bin/env bash
# Stereo MSCKF with the DISK + LightGlue + MAGSAC++ front end on the LaMAria
# training sequences, in stages. Each stage stops the script if it fails, so
# GPU time is not spent on a broken setup.
#
#   bash scripts/run_benchmark.sh smoke      simple test: unit tests, then 200 stereo pairs of R_01_easy end to end
#   bash scripts/run_benchmark.sh small      first 1000 stereo pairs of R_01_easy, compared with the ground truth
#   bash scripts/run_benchmark.sh full       R_01_easy R_02_easy R_03_easy complete, compared with the ground truth
#   bash scripts/run_benchmark.sh all        the three stages in order
#   bash scripts/run_benchmark.sh full R_01_easy R_04_medium     other sequences
#
# Input:   $DATA_ROOT/<tag>/{cam0,cam1,imu0,calibration.json,gt/pose_gt.txt}
# Output:  $OUTPUT_ROOT/disk_lightglue/<tag>/<stage>_<date_time>/{run,eval}, run.log
#          and $OUTPUT_ROOT/summary_<stage>_<date_time>.csv
# Paths are set in scripts/pod_env.sh (DATA_ROOT, OUTPUT_ROOT, VENV).
#
# Environment:
#   RUN_EXTRA="..."    options for run_msckf.py, e.g. "--features stereo", "--klt",
#                      "--set noise_feature=0.02" or "--imu-noise calibration"
#   SMOKE_FRAMES=200  SMALL_FRAMES=1000  STAMP=<date_time>
set -uo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/pod_env.sh"
FRONTEND=disk_lightglue
SMOKE_FRAMES="${SMOKE_FRAMES:-200}"
SMALL_FRAMES="${SMALL_FRAMES:-1000}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
read -r -a RUN_ARGS <<< "${RUN_EXTRA:-}"

STAGE="${1:-all}"
[ $# -gt 0 ] && shift
TAGS=("$@")
[ ${#TAGS[@]} -eq 0 ] && TAGS=(R_01_easy R_02_easy R_03_easy)

stage() { echo; echo "################ $*"; }
stop() { echo; echo "STOPPED: $*" >&2; exit 1; }

case "$STAGE" in all|smoke|small|full) ;; *) stop "unknown stage '$STAGE' (all, smoke, small, full)";; esac
[ -x "$PYTHON" ] || stop "no Python environment at $VENV; run  bash scripts/setup_runpod.sh"
cd "$ROOT"
"$PYTHON" -c "import pymsckf" 2>/dev/null || stop "the pymsckf module is not built; run  bash scripts/setup_runpod.sh native"
[ -d "$DATA_ROOT" ] || stop "DATA_ROOT $DATA_ROOT does not exist"

# run_one TAG RUN_NAME MAX_FRAMES: front end + filter, then the comparison with GT.
run_one() {
  local tag="$1" name="$2" frames="$3"
  local seq="$DATA_ROOT/$tag" out="$OUTPUT_ROOT/$FRONTEND/$tag/$name"
  [ -d "$seq" ] || { echo "sequence folder $seq does not exist" >&2; return 1; }
  [ -e "$out" ] && { echo "$out exists already" >&2; return 1; }
  mkdir -p "$out"
  {
    echo "=== $tag ($([ "$frames" -gt 0 ] && echo "first $frames stereo pairs" || echo "all stereo pairs")) -> $out"
    echo "--- 1 DISK + LightGlue + MAGSAC++ front end and MSCKF"
    local status=0
    "$PYTHON" run_msckf.py "$seq" "$out/run" --max-frames "$frames" --require-cuda \
        ${RUN_ARGS[@]+"${RUN_ARGS[@]}"} || status=1
    echo "--- 2 comparison with the ground truth"
    # also after a run that stopped early: the poses up to there are scored
    "$PYTHON" evaluate_gt.py "$out/run" --sequence "$seq" --out-dir "$out/eval" || status=1
    return "$status"
  } 2>&1 | tee "$out/run.log"
  return "${PIPESTATUS[0]}"
}

summary() {  # summary RUN_NAME
  "$PYTHON" summarize_runs.py "$OUTPUT_ROOT" "$1" --csv "$OUTPUT_ROOT/summary_$1.csv"
}

if [ "$STAGE" = all ] || [ "$STAGE" = smoke ]; then
  stage "smoke 1/3: unit tests (filter on a simulated sequence, geometry, evaluation)"
  "$PYTHON" -m unittest discover -s tests -v || stop "unit tests failed"
  stage "smoke 2/3: $SMOKE_FRAMES stereo pairs of ${TAGS[0]}"
  run_one "${TAGS[0]}" "smoke_$STAMP" "$SMOKE_FRAMES" || stop "the smoke run failed; fix this before any longer run"
  stage "smoke 3/3: outputs"
  "$PYTHON" check_run.py "$OUTPUT_ROOT/$FRONTEND/${TAGS[0]}/smoke_$STAMP" || stop "the smoke run produced unusable output"
  echo "SMOKE TEST PASSED"
fi

if [ "$STAGE" = all ] || [ "$STAGE" = small ]; then
  stage "small: first $SMALL_FRAMES stereo pairs of ${TAGS[0]}"
  run_one "${TAGS[0]}" "small_$STAMP" "$SMALL_FRAMES" || stop "the small run failed"
  "$PYTHON" check_run.py "$OUTPUT_ROOT/$FRONTEND/${TAGS[0]}/small_$STAMP" || stop "the small run produced unusable output"
  summary "small_$STAMP"
fi

if [ "$STAGE" = all ] || [ "$STAGE" = full ]; then
  stage "full: ${TAGS[*]}"
  FAILED=()
  for tag in "${TAGS[@]}"; do
    run_one "$tag" "full_$STAMP" 0 || FAILED+=("$tag")   # a failing sequence does not stop the others
  done
  summary "full_$STAMP"
  [ ${#FAILED[@]} -eq 0 ] || stop "failed sequences: ${FAILED[*]}"
fi
echo
echo "done: stage '$STAGE' (results under $OUTPUT_ROOT/$FRONTEND)"
