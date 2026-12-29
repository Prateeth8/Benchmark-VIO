#!/usr/bin/env bash
# AnchorFlow VIO with the DISK + LightGlue + MAGSAC++ front end on the LaMAria
# training sequences, in stages. Each stage stops the script if it fails, so
# GPU time is not spent on a broken setup.
#
#   bash scripts/run_benchmark.sh smoke      simple test: unit tests, then 200 images of R_01_easy end to end
#   bash scripts/run_benchmark.sh small      first 1000 images of R_01_easy, compared with the ground truth
#   bash scripts/run_benchmark.sh full       R_01_easy R_02_easy R_03_easy complete, compared with the ground truth
#   bash scripts/run_benchmark.sh all        the three stages in order
#   bash scripts/run_benchmark.sh full R_01_easy R_04_medium     other sequences
#
# Input:   $DATA_ROOT/<tag>/{cam0,imu0,calibration.json,gt/pose_gt.txt}
# Output:  $OUTPUT_ROOT/<front end>/<tag>/<stage>_<date_time>/{input,tracks,run,eval}, run.log
#          and $OUTPUT_ROOT/summary_<stage>_<date_time>.csv
# Paths are set in scripts/pod_env.sh (DATA_ROOT, OUTPUT_ROOT, RUNTIME, VENV).
#
# Environment:
#   FRONTEND=disk_lightglue   (default) tracks from scripts/make_tracks.py
#   FRONTEND=native_klt       AnchorFlow's own optical flow, same calibration: the reference
#   PREPARE_EXTRA="..."       options for prepare_lamaria_input.py, e.g.
#                             "--factory-imu configs/factory_imu/cc5c2f57.json --subtract-imu-timestamp-ns 4200000"
#   TRACKS_EXTRA="..."        options for make_tracks.py, e.g. "--klt" or "--max-detections 2048"
#   SMOKE_FRAMES=200  SMALL_FRAMES=1000  STAMP=<date_time>
set -uo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/pod_env.sh"
FRONTEND="${FRONTEND:-disk_lightglue}"
SMOKE_FRAMES="${SMOKE_FRAMES:-200}"
SMALL_FRAMES="${SMALL_FRAMES:-1000}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
read -r -a PREPARE_ARGS <<< "${PREPARE_EXTRA:-}"
read -r -a TRACKS_ARGS <<< "${TRACKS_EXTRA:-}"

STAGE="${1:-all}"
[ $# -gt 0 ] && shift
TAGS=("$@")
[ ${#TAGS[@]} -eq 0 ] && TAGS=(R_01_easy R_02_easy R_03_easy)

stage() { echo; echo "################ $*"; }
stop() { echo; echo "STOPPED: $*" >&2; exit 1; }

case "$STAGE" in all|smoke|small|full) ;; *) stop "unknown stage '$STAGE' (all, smoke, small, full)";; esac
case "$FRONTEND" in
  disk_lightglue) POLICY="$ROOT/configs/disk_lightglue.json";;
  native_klt) POLICY="$ROOT/configs/klt_reference.json";;
  *) stop "unknown FRONTEND '$FRONTEND' (disk_lightglue, native_klt)";;
esac
[ -x "$PYTHON" ] || stop "no Python environment at $VENV; run  bash scripts/setup_runpod.sh"
[ -f "$RUNTIME/manifest.json" ] || stop "no native runtime at $RUNTIME; run  bash scripts/setup_runpod.sh"
[ -d "$DATA_ROOT" ] || stop "DATA_ROOT $DATA_ROOT does not exist"
cd "$ROOT"

# run_one TAG RUN_NAME MAX_FRAMES: prepare, front end, estimator, evaluation.
run_one() {
  local tag="$1" name="$2" frames="$3"
  local seq="$DATA_ROOT/$tag" out="$OUTPUT_ROOT/$FRONTEND/$tag/$name"
  [ -d "$seq" ] || { echo "sequence folder $seq does not exist" >&2; return 1; }
  [ -e "$out" ] && { echo "$out exists already" >&2; return 1; }
  mkdir -p "$out"
  {
    echo "=== $tag ($FRONTEND, $([ "$frames" -gt 0 ] && echo "first $frames images" || echo "all images")) -> $out"
    echo "--- 1 prepare input"
    "$PYTHON" scripts/prepare_lamaria_input.py "$seq" "$out/input" --policy "$POLICY" \
        --max-frames "$frames" ${PREPARE_ARGS[@]+"${PREPARE_ARGS[@]}"} || return 1
    local tracks=()
    if [ "$FRONTEND" = disk_lightglue ]; then
      echo "--- 2 DISK + LightGlue + MAGSAC++ tracks"
      "$PYTHON" scripts/make_tracks.py "$out/input" "$out/tracks" ${TRACKS_ARGS[@]+"${TRACKS_ARGS[@]}"} || return 1
      tracks=(--tracks "$out/tracks")
    else
      echo "--- 2 (native optical flow: no track files)"
    fi
    echo "--- 3 estimator"
    "$PYTHON" scripts/run_sequence.py "$out/input" "$out/run" --runtime "$RUNTIME" --policy "$POLICY" \
        ${tracks[@]+"${tracks[@]}"} || { echo "native log (last lines):"; tail -n 25 "$out/run/native.log" 2>/dev/null; return 1; }
    cat "$out/run/coverage.json"
    echo "--- 4 comparison with the ground truth"
    "$PYTHON" scripts/evaluate_gt.py "$out/run" --sequence "$seq" --calib "$out/input/calib.json" \
        --out-dir "$out/eval" || return 1
  } 2>&1 | tee "$out/run.log"
  return "${PIPESTATUS[0]}"
}

summary() {  # summary RUN_NAME
  "$PYTHON" scripts/summarize_runs.py "$OUTPUT_ROOT" "$1" --csv "$OUTPUT_ROOT/summary_$1.csv"
}

if [ "$STAGE" = all ] || [ "$STAGE" = smoke ]; then
  stage "smoke 1/3: unit tests"
  "$PYTHON" -m unittest discover -s tests || stop "unit tests failed"
  stage "smoke 2/3: $SMOKE_FRAMES images of ${TAGS[0]}"
  run_one "${TAGS[0]}" "smoke_$STAMP" "$SMOKE_FRAMES" || stop "the smoke run failed; fix this before any longer run"
  stage "smoke 3/3: outputs"
  "$PYTHON" scripts/check_run.py "$OUTPUT_ROOT/$FRONTEND/${TAGS[0]}/smoke_$STAMP" || stop "the smoke run produced unusable output"
  echo "SMOKE TEST PASSED"
fi

if [ "$STAGE" = all ] || [ "$STAGE" = small ]; then
  stage "small: first $SMALL_FRAMES images of ${TAGS[0]}"
  run_one "${TAGS[0]}" "small_$STAMP" "$SMALL_FRAMES" || stop "the small run failed"
  "$PYTHON" scripts/check_run.py "$OUTPUT_ROOT/$FRONTEND/${TAGS[0]}/small_$STAMP" || stop "the small run produced unusable output"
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
