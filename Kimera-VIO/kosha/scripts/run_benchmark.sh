#!/usr/bin/env bash
# Kimera-VIO + Kosha front end on LaMAria: the three test stages.
#
#   bash scripts/run_benchmark.sh smoke                 200 frames of R_01_easy; checks every stage
#   bash scripts/run_benchmark.sh small                 1000 frames of R_01_easy, compared with GT
#   bash scripts/run_benchmark.sh full                  R_01_easy R_02_easy R_03_easy, complete, compared with GT
#   bash scripts/run_benchmark.sh all                   smoke, small, full; stops at the first failure
#   bash scripts/run_benchmark.sh full R_02_easy        selected sequences
#   bash scripts/run_benchmark.sh small -- --rig mono   extra run_kimera.py options after "--"
#
# Environment variables:
#   DATA_ROOT    default /workspace/prateeth/lamaria/data/training
#   OUTPUT_ROOT  default /workspace/prateeth/lamaria/benchmark-vio-out/kimera
#   RUN_NAME     folder name of the run (default: <stage>_<date>_<time>)
#   PYTHON       default: <repo>/Kimera-VIO/.venv/bin/python if it exists, else python3
#
# Output: $OUTPUT_ROOT/<tag>/<run-name>/ with run.log. A failing sequence
# does not stop the others.
set -uo pipefail

KOSHA="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KIMERA="$(cd "$KOSHA/.." && pwd)"
if [ -z "${PYTHON:-}" ]; then
  if [ -x "$KIMERA/.venv/bin/python" ]; then PYTHON="$KIMERA/.venv/bin/python"; else PYTHON=python3; fi
fi
export DATA_ROOT="${DATA_ROOT:-/workspace/prateeth/lamaria/data/training}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-/workspace/prateeth/lamaria/benchmark-vio-out/kimera}"
STAMP="$(date +%Y%m%d_%H%M%S)"

STAGE="${1:-}"
[ $# -gt 0 ] && shift
TAGS=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do TAGS+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
EXTRA=("$@")

cd "$KOSHA"
fail() { echo; echo "FAILED: $*" >&2; exit 1; }

run_one() {  # <tag> <run-name> [options]: one sequence, with run.log
  local tag="$1" name="$2"; shift 2
  local out="$OUTPUT_ROOT/$tag/$name"
  mkdir -p "$out"
  echo "=== $tag -> $out"
  "$PYTHON" run_kimera.py "$tag" --run-name "$name" "$@" ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee "$out/run.log"
  return "${PIPESTATUS[0]}"
}

summary() {  # <run-name> <tags...>
  local name="$1"; shift
  "$PYTHON" scripts/summarize.py --output-root "$OUTPUT_ROOT" --run-name "$name" "$@"
}

smoke() {
  local tag="${TAGS[0]:-R_01_easy}" name="${RUN_NAME:-smoke_$STAMP}"
  local out="$OUTPUT_ROOT/$tag/$name"
  echo "=== smoke 1/4: environment"
  "$PYTHON" - <<'PYEOF' || fail "Python environment (run scripts/setup_pod.sh)"
import cv2, kornia, numpy, scipy, torch
print("torch", torch.__version__, "cuda:", torch.cuda.is_available(), "| opencv", cv2.__version__)
assert hasattr(cv2, "USAC_MAGSAC"), "this OpenCV has no MAGSAC++ (need >= 4.5)"
PYEOF
  [ -x "${KIMERA_BIN:-$KIMERA/build/stereoVIOEuroc}" ] || fail "Kimera is not built (run scripts/setup_pod.sh)"
  echo "=== smoke 2/4: geometry, file formats, evaluation (no GPU)"
  local calib="$DATA_ROOT/$tag/calibration.json"
  if [ -f "$calib" ]; then
    "$PYTHON" scripts/self_test.py --calib "$calib" || fail "self test"
  else
    "$PYTHON" scripts/self_test.py || fail "self test"
  fi
  echo "=== smoke 3/4: 200 frames of $tag"
  run_one "$tag" "$name" --max-frames 200 || fail "run_kimera.py stopped with an error (log: $out/run.log, Kimera: $out/kimera.log)"
  echo "=== smoke 4/4: outputs"
  for f in estimate.txt trajectory_tum.txt states.csv frames.csv frontend_summary.json \
           run_config.json kimera.log kimera_logs/traj_vio.csv metrics.csv trajectory_plot.png; do
    [ -s "$out/$f" ] || fail "$f is missing or empty in $out"
  done
  "$PYTHON" - "$out" <<'PYEOF' || fail "output check (see above)"
import csv, json, sys
out = sys.argv[1]
ok = True
info = json.load(open(f"{out}/frontend_summary.json"))
log = open(f"{out}/kimera.log", errors="replace").read()
poses = [l for l in open(f"{out}/estimate.txt") if not l.startswith("#")]
print(f"front end: {info['tracks_median']:.0f} tracks per frame (median), "
      f"{info['tracked_median']:.0f} continued, age {info['track_age_median']:.0f} frames, "
      f"{info['stereo_used_median']:.0f} stereo matches, {info['ms_per_frame']:.0f} ms/frame on {info['device']}")
if info["tracks_median"] < 50: print("ERROR: fewer than 50 tracks per frame"); ok = False
if info["tracked_median"] < 20: print("ERROR: (almost) no track is continued from frame to frame"); ok = False
if info["frames_without_tracks"] > 0: print(f"ERROR: {info['frames_without_tracks']} frames without tracks"); ok = False
if json.load(open(f"{out}/run_config.json"))["options"]["rig"] == "stereo" and info["stereo_used_median"] < 3:
    print("WARNING: (almost) no stereo matches: Kimera runs on monocular measurements only")
if "ExternalTracks: reading feature tracks" not in log:
    print("ERROR: Kimera did not read the track files (kimera.log has no ExternalTracks line)"); ok = False
k = info["kimera"]
print(f"Kimera: {k['keyframes']} keyframe poses over {100 * k['time_covered']:.0f} % of the time span, "
      f"{k['wall_s']:.1f} s")
if len(poses) < 5: print("ERROR: fewer than 5 keyframe poses for 200 frames"); ok = False
if k["time_covered"] < 0.7: print("ERROR: the trajectory ends early"); ok = False
rows = {r[0]: r for r in csv.reader(open(f"{out}/metrics.csv")) if r}
print(f"ATE rmse {rows['ATE'][2]} m, RTE rmse {rows['RTE'][2]} m, RRE rmse {rows['RRE'][2]} deg "
      f"over {rows['evaluated_gt_poses'][1]} GT poses (200 frames: a sanity value, not a result)")
sys.exit(0 if ok else 1)
PYEOF
  echo
  echo "SMOKE TEST PASSED ($out)"
}

sequences() {  # <stage> <default tags...> : runs TAGS (or the defaults), prints the summary
  local stage="$1"; shift
  local tags=("${TAGS[@]+"${TAGS[@]}"}")
  [ ${#tags[@]} -eq 0 ] && tags=("$@")
  local name="${RUN_NAME:-${stage}_$STAMP}"
  local opts=()
  [ "$stage" = small ] && opts=(--max-frames 1000)
  local failed=()
  for tag in "${tags[@]}"; do
    run_one "$tag" "$name" ${opts[@]+"${opts[@]}"} || failed+=("$tag")
  done
  echo
  summary "$name" "${tags[@]}"
  if [ ${#failed[@]} -gt 0 ]; then
    echo "FAILED: ${failed[*]}" >&2
    return 1
  fi
}

case "$STAGE" in
  smoke) smoke ;;
  small) sequences small R_01_easy ;;
  full)  sequences full R_01_easy R_02_easy R_03_easy ;;
  all)   smoke && sequences small R_01_easy && sequences full R_01_easy R_02_easy R_03_easy ;;
  *)     sed -n '2,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
