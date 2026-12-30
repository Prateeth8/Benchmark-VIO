#!/usr/bin/env bash
# AirSLAM with the DISK + LightGlue + MAGSAC++ front end on LaMAria, in stages.
# A stage that fails stops the script, so GPU time is not spent on a broken
# setup.
#
#   bash scripts/run_lamaria_tests.sh            all stages in order
#   bash scripts/run_lamaria_tests.sh smoke      1  simple test: the networks, then 200 frames of R_01_easy;
#                                                   checks that the map starts, that most frames are
#                                                   tracked and that every output file is written
#   bash scripts/run_lamaria_tests.sh small      2  1000 frames of R_01_easy, compared with the ground truth
#   bash scripts/run_lamaria_tests.sh full       3  R_01_easy, R_02_easy, R_03_easy complete, compared
#                                                   with the ground truth
#
# Input:   $DATA_ROOT/<tag>/{cam0,cam1,imu0,calibration.json,gt/pose_gt.txt}
# Results: $OUTPUT_ROOT/<tag>/{smoke,small,full}_<time>/ and $OUTPUT_ROOT/summary_<run>.csv
#
# Environment variables:
#   VERSION       pipeline version, default 3 (see README_LAMARIA.md; 1 and 2 run the earlier versions)
#   DATA_ROOT     default /workspace/prateeth/lamaria/data/training
#   OUTPUT_ROOT   default /workspace/prateeth/lamaria/airslam-out/version3
#                 (version 1: /workspace/prateeth/lamaria/airslam-out/disk_lightglue)
#   SMOKE_FRAMES  default 200;  SMALL_FRAMES  default 1000
#   SEQUENCES     sequences of the full run, default "R_01_easy R_02_easy R_03_easy"
#   EXTRA         more options for lamaria/run_airslam.py, e.g.
#                 EXTRA="--set frontend.max_keypoints=2048" bash scripts/run_lamaria_tests.sh small
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$ROOT/.." && pwd)"
if [ -z "${VIRTUAL_ENV:-}" ] && [ -x "$REPO/.venv/bin/python" ]; then
  # shellcheck disable=SC1091
  source "$REPO/.venv/bin/activate"
fi
PYTHON="${PYTHON:-python}"
DATA_ROOT="${DATA_ROOT:-/workspace/prateeth/lamaria/data/training}"
VERSION="${VERSION:-3}"
if [ "$VERSION" = 1 ]; then
  OUTPUT_ROOT="${OUTPUT_ROOT:-/workspace/prateeth/lamaria/airslam-out/disk_lightglue}"
else
  OUTPUT_ROOT="${OUTPUT_ROOT:-/workspace/prateeth/lamaria/airslam-out/version$VERSION}"
fi
SMOKE_FRAMES="${SMOKE_FRAMES:-200}"
SMALL_FRAMES="${SMALL_FRAMES:-1000}"
read -r -a TAGS <<< "${SEQUENCES:-R_01_easy R_02_easy R_03_easy}"
read -r -a EXTRA_ARGS <<< "${EXTRA:-}"
STAMP="$(date +%Y%m%d_%H%M%S)"
STAGE="${1:-all}"
FIRST="${TAGS[0]}"

cd "$ROOT"
stage() { echo; echo "################ $*"; }
stop() { echo; echo "STOPPED: $*" >&2; exit 1; }
run() {  # run <run name> <options and sequences of run_airslam.py>
  local name="$1"; shift
  "$PYTHON" lamaria/run_airslam.py --pipeline-version "$VERSION" --data-root "$DATA_ROOT" --output-root "$OUTPUT_ROOT" \
    --run-name "$name" "$@" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
}

case "$STAGE" in all|smoke|small|full) ;; *) stop "unknown stage '$STAGE' (all, smoke, small, full)";; esac
[ -x "$ROOT/build/airslam_vo" ] || stop "build/airslam_vo is missing; run  bash scripts/setup_pod.sh"
[ -d "$DATA_ROOT/$FIRST" ] || stop "$DATA_ROOT/$FIRST does not exist (set DATA_ROOT)"

if [ "$STAGE" = all ] || [ "$STAGE" = smoke ]; then
  stage "1/3 simple test"
  echo "=== networks"
  PYTHONPATH="$ROOT/python" "$PYTHON" -m airslam_kornia.disk_lightglue \
    || stop "DISK + LightGlue do not run in this Python environment"
  if [ "$VERSION" -ge 3 ]; then
    PYTHONPATH="$ROOT/python" "$PYTHON" -m airslam_kornia.place_recognition \
      || stop "MixVPR does not load (weights: see the message above; EXTRA=\"--set frontend.vpr=0\" runs without it)"
  fi
  echo "=== $SMOKE_FRAMES frames of $FIRST"
  OUT="$OUTPUT_ROOT/$FIRST/smoke_$STAMP"
  run "smoke_$STAMP" "$FIRST" --max-frames "$SMOKE_FRAMES" --min-tracked 0.5 \
    || stop "the simple test failed (log: $OUT/run.log)"
  echo "=== outputs"
  for f in run.log camera.yaml vo_config.yaml trajectory_v0.txt frame_trajectory.txt stage_times.txt \
           keyframe_times.csv timing_report.txt estimate.txt metrics.csv trajectory_plot.png; do
    [ -s "$OUT/$f" ] || stop "$OUT/$f is missing or empty"
  done
  grep -q "KorniaFrontend: DISK + LightGlue are loaded" "$OUT/run.log" \
    || stop "the run did not use the DISK + LightGlue front end"
  grep -q "outlier rejection MAGSAC++" "$OUT/run.log" || stop "the run did not use MAGSAC++"
  grep -q "^magsac_inliers " "$OUT/stage_times.txt" || stop "MAGSAC++ never ran on a frame"
  if [ "$VERSION" != 1 ]; then
    grep -q "preprocessing: CLAHE" "$OUT/run.log" || stop "the run did not use the image preprocessing"
    grep -q "DenseStereo: rectified" "$OUT/run.log" || stop "dense stereo was not set up (see DenseStereo in run.log)"
    grep -q "^dense_stereo_points " "$OUT/stage_times.txt" || stop "dense stereo never ran"
  fi
  if [ "$VERSION" -ge 3 ]; then
    grep -q "keyframe lines: FastLineDetector" "$OUT/run.log" || stop "the run did not detect line segments"
    grep -q "^lines_detected " "$OUT/stage_times.txt" || stop "line detection never ran"
    case " ${EXTRA:-} " in
      *"frontend.vpr=0"*) ;;
      *) grep -q "Loop detector: MixVPR" "$OUT/run.log" || stop "the MixVPR loop detector did not start"
         [ -s "$OUT/loop_closures.csv" ] || stop "$OUT/loop_closures.csv is missing";;
    esac
  fi
  echo "simple test OK: $OUT"
fi

if [ "$STAGE" = all ] || [ "$STAGE" = small ]; then
  stage "2/3 $SMALL_FRAMES frames of $FIRST"
  run "small_$STAMP" "$FIRST" --max-frames "$SMALL_FRAMES" || stop "the $SMALL_FRAMES-frame run failed"
fi

if [ "$STAGE" = all ] || [ "$STAGE" = full ]; then
  stage "3/3 complete run: ${TAGS[*]}"
  run "full_$STAMP" "${TAGS[@]}" || stop "a sequence of the complete run failed"
fi
echo
echo "done: stage '$STAGE' (results under $OUTPUT_ROOT)"
