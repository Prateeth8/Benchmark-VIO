#!/usr/bin/env bash
# The DISK + LightGlue + MAGSAC++ front end with six estimators (OpenVINS,
# VINS-Fusion, ORB-SLAM2, ROVIO, EnVIO, DM-VIO) on the LaMAria training
# sequences, in stages.
#
#   bash scripts/run_benchmark.sh smoke      simple test: unit tests, then 200 images of R_01_easy through every estimator
#   bash scripts/run_benchmark.sh small      first 1000 images of R_01_easy, compared with the ground truth
#   bash scripts/run_benchmark.sh full       R_01_easy R_02_easy R_03_easy complete, compared with the ground truth
#   bash scripts/run_benchmark.sh all        the three stages in order (stops after a failed smoke test)
#   bash scripts/run_benchmark.sh full R_01_easy R_04_medium     other sequences
#
# Input:   $DATA_ROOT/<tag>/{cam0,cam1,imu0,calibration.json,gt/pose_gt.txt}
# Output:  $OUTPUT_ROOT/<tag>/<stage>_<date_time>/
#              input/  tracks/                      shared by all estimators
#              <system>/{run,eval}/                 estimator fed with the track files
#              <system>_native/{run,eval}/          estimator with its own front end (REFERENCE=1)
#              run.log
#          $OUTPUT_ROOT/summary_<stage>_<date_time>.csv
# Paths are set in scripts/pod_env.sh (DATA_ROOT, OUTPUT_ROOT, BUILD_ROOT, VENV).
#
# The front end runs once per sequence; every estimator reads the same track
# files. An estimator that fails does not stop the others.
#
# Environment:
#   SYSTEMS="openvins vins_fusion"   estimators to run (default: all six)
#   REFERENCE=1                      also run every estimator with its original front end
#   PREPARE_EXTRA="..."              options for prepare_sequence.py, e.g. "--imu-noise datasheet"
#                                    or "--imu-intrinsics /path/imu_intrinsics.json"
#   TRACKS_EXTRA="..."               options for make_tracks.py, e.g. "--max-detections 2048"
#   SET_<system>="k=v k=v"           options of one estimator, e.g. SET_dmvio="candidates=tracks"
#   SMOKE_FRAMES=200  SMALL_FRAMES=1000  STAMP=<date_time>  TIMEOUT_S=0
set -uo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/pod_env.sh" || exit 1
REFERENCE="${REFERENCE:-0}"
SMOKE_FRAMES="${SMOKE_FRAMES:-200}"
SMALL_FRAMES="${SMALL_FRAMES:-1000}"
TIMEOUT_S="${TIMEOUT_S:-0}"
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
[ -x "$PYTHON" ] || stop "no Python environment at $VENV; run  bash scripts/setup_runpod.sh"
[ -d "$DATA_ROOT" ] || stop "DATA_ROOT $DATA_ROOT does not exist"
cd "$ROOT" || exit 1

AVAILABLE=()
for s in $SYSTEMS; do
  if [ -x "$BIN_DIR/kosha_$s" ]; then
    AVAILABLE+=("$s")
  else
    echo "note: $BIN_DIR/kosha_$s is not built; $s is skipped (bash scripts/setup_runpod.sh native)"
  fi
done
[ ${#AVAILABLE[@]} -gt 0 ] || stop "no estimator is built; run  bash scripts/setup_runpod.sh native"

# estimate_one TAG OUT SYSTEM FRONTEND: run the estimator and compare with the GT.
estimate_one() {
  local tag="$1" out="$2" system="$3" frontend="$4"
  local dir="$out/$system" extra=() sets_var="SET_$system" sets=()
  if [ "$frontend" = native ]; then
    dir="$out/${system}_native"; extra=(--native-frontend)
  fi
  read -r -a sets <<< "${!sets_var:-}"
  local set_args=()
  for kv in ${sets[@]+"${sets[@]}"}; do set_args+=(--set "$kv"); done
  echo "--- $system ($frontend front end)"
  "$PYTHON" scripts/run_estimator.py "$system" --input "$out/input" --tracks "$out/tracks" \
      --run-dir "$dir/run" --bin-dir "$BIN_DIR" --timeout-s "$TIMEOUT_S" \
      ${extra[@]+"${extra[@]}"} ${set_args[@]+"${set_args[@]}"} || return 1
  if [ -f "$DATA_ROOT/$tag/gt/pose_gt.txt" ]; then
    "$PYTHON" scripts/evaluate_gt.py "$system" --input "$out/input" --run-dir "$dir/run" \
        --out-dir "$dir/eval" || return 1
  else
    echo "no ground truth in $DATA_ROOT/$tag/gt/pose_gt.txt: not compared"
  fi
}

# run_one TAG RUN_NAME MAX_FRAMES: prepare, front end, every estimator, evaluation.
# Returns 1 if the shared part failed, 2 if an estimator failed.
run_one() {
  local tag="$1" name="$2" frames="$3"
  local seq="$DATA_ROOT/$tag" out="$OUTPUT_ROOT/$tag/$name"
  [ -d "$seq" ] || { echo "sequence folder $seq does not exist" >&2; return 1; }
  [ -e "$out" ] && { echo "$out exists already" >&2; return 1; }
  mkdir -p "$out" || return 1
  {
    local status=0
    echo "=== $tag ($([ "$frames" -gt 0 ] && echo "first $frames images" || echo "all images")) -> $out"
    echo "--- 1 prepare input"
    "$PYTHON" scripts/prepare_sequence.py "$seq" "$out/input" --max-frames "$frames" \
        ${PREPARE_ARGS[@]+"${PREPARE_ARGS[@]}"} || exit 1
    echo "--- 2 DISK + LightGlue + MAGSAC++ tracks"
    "$PYTHON" scripts/make_tracks.py "$out/input" "$out/tracks" ${TRACKS_ARGS[@]+"${TRACKS_ARGS[@]}"} || exit 1
    "$PYTHON" scripts/check_tracks.py "$out/input" "$out/tracks" || exit 1
    echo "--- 3 estimators"
    local failed=()
    for s in "${AVAILABLE[@]}"; do
      estimate_one "$tag" "$out" "$s" disk_lightglue || failed+=("$s")
      if [ "$REFERENCE" = 1 ]; then
        estimate_one "$tag" "$out" "$s" native || failed+=("${s}_native")
      fi
    done
    if [ ${#failed[@]} -gt 0 ]; then
      echo "failed on $tag: ${failed[*]}"
      status=2
    fi
    exit "$status"
  } 2>&1 | tee "$out/run.log"
  return "${PIPESTATUS[0]}"
}

summary() {  # summary RUN_NAME
  "$PYTHON" scripts/summarize_runs.py "$OUTPUT_ROOT" "$1" --csv "$OUTPUT_ROOT/summary_$1.csv"
}

if [ "$STAGE" = all ] || [ "$STAGE" = smoke ]; then
  stage "smoke 1/2: unit tests"
  "$PYTHON" -m unittest discover -s tests || stop "unit tests failed"
  stage "smoke 2/2: $SMOKE_FRAMES images of ${TAGS[0]} through ${AVAILABLE[*]}"
  run_one "${TAGS[0]}" "smoke_$STAMP" "$SMOKE_FRAMES"; rc=$?
  summary "smoke_$STAMP"
  [ "$rc" -eq 0 ] || stop "the simple test failed (see above and $OUTPUT_ROOT/${TAGS[0]}/smoke_$STAMP/run.log); fix this before a longer run"
  echo "SMOKE TEST PASSED"
fi

if [ "$STAGE" = all ] || [ "$STAGE" = small ]; then
  stage "small: first $SMALL_FRAMES images of ${TAGS[0]}"
  run_one "${TAGS[0]}" "small_$STAMP" "$SMALL_FRAMES"; rc=$?
  summary "small_$STAMP"
  [ "$rc" -ne 1 ] || stop "the small run failed before the estimators"
  [ "$rc" -eq 0 ] || echo "note: at least one estimator failed in the small run (table above)"
fi

if [ "$STAGE" = all ] || [ "$STAGE" = full ]; then
  stage "full: ${TAGS[*]}"
  FAILED=()
  for tag in "${TAGS[@]}"; do
    run_one "$tag" "full_$STAMP" 0 || FAILED+=("$tag")   # a failing sequence does not stop the others
  done
  summary "full_$STAMP"
  [ ${#FAILED[@]} -eq 0 ] || stop "sequences with a failure: ${FAILED[*]}"
fi
echo
echo "done: stage '$STAGE' (results under $OUTPUT_ROOT)"
