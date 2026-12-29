#!/usr/bin/env bash
# PL-VIO + Kosha front end on LaMAria: the three test stages.
#
#   bash scripts/run_benchmark.sh smoke                 unit tests, then 300 images of R_01_easy; checks every stage
#   bash scripts/run_benchmark.sh small                 1000 images of R_01_easy, compared with GT
#   bash scripts/run_benchmark.sh full                  R_01_easy R_02_easy R_03_easy, complete, compared with GT
#   bash scripts/run_benchmark.sh all                   smoke, small, full; stops at the first failure
#   bash scripts/run_benchmark.sh full R_02_easy        selected sequences
#   bash scripts/run_benchmark.sh small -- --lines none       extra run_plvio.py options after "--"
#
# Environment variables:
#   DATA_ROOT    default /workspace/prateeth/lamaria/data/training
#   OUTPUT_ROOT  default /workspace/prateeth/lamaria/benchmark-vio-out/plvio
#   RUN_NAME     folder name of the run (default: <stage>_<date>_<time>)
#   BASELINE=1   small / full: also run PL-VIO with its own point tracker
#                (--frontend klt) and print both next to each other
#   PYTHON       default: <repo>/PL-VIO/.venv/bin/python if it exists, else python3
#
# Output: $OUTPUT_ROOT/<tag>/<run-name>/ with run.log. A failing sequence
# does not stop the others.
set -uo pipefail

KOSHA="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLVIO="$(cd "$KOSHA/.." && pwd)"
if [ -z "${PYTHON:-}" ]; then
  if [ -x "$PLVIO/.venv/bin/python" ]; then PYTHON="$PLVIO/.venv/bin/python"; else PYTHON=python3; fi
fi
export DATA_ROOT="${DATA_ROOT:-/workspace/prateeth/lamaria/data/training}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-/workspace/prateeth/lamaria/benchmark-vio-out/plvio}"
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
  "$PYTHON" run_plvio.py "$tag" --run-name "$name" "$@" ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee "$out/run.log"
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
assert hasattr(cv2, "line_descriptor"), "cv2.line_descriptor is missing (opencv-contrib-python-headless)"
PYEOF
  local bin
  bin="$("$PYTHON" -c "import run_plvio; print(run_plvio.default_binary())")"
  [ -x "$bin" ] || fail "plvio_offline is not built ($bin); run scripts/setup_pod.sh"
  echo "plvio_offline: $bin"

  echo "=== smoke 2/4: unit tests"
  "$PYTHON" tests/test_kosha.py || fail "unit tests"

  echo "=== smoke 3/4: 300 images of $tag"
  run_one "$tag" "$name" --max-frames 300
  local code=$?
  if [ "$code" -ne 0 ] && [ "$code" -ne 3 ]; then
    fail "run_plvio.py stopped with an error (log: $out/run.log)"
  fi

  echo "=== smoke 4/4: outputs"
  local files=(plvio_config.yaml frontend_frames.csv plvio_frames.csv plvio.log run_config.json run_summary.json)
  if [ "$code" -eq 0 ]; then
    files+=(estimate.txt trajectory_tum.txt)
    [ -f "$DATA_ROOT/$tag/gt/pose_gt.txt" ] && files+=(metrics.csv trajectory_plot.png)
  fi
  for f in "${files[@]}"; do
    [ -s "$out/$f" ] || fail "$f is missing or empty in $out"
  done
  "$PYTHON" - "$out" "$code" <<'PYEOF' || fail "output check (see above)"
import csv, json, sys
out, code = sys.argv[1], int(sys.argv[2])
s = json.load(open(f"{out}/run_summary.json"))
fe = s["front_end"]
ok = True
print(f"front end ({s['frontend']}): median {fe['points_median']:.0f} points per image, "
      f"{fe['tracked_median']:.0f} tracked, median track age {fe['track_age_median']:.0f} images")
if fe["tracked_median"] < 30: print("ERROR: (almost) no points are tracked between images"); ok = False
if s["frontend"] == "disk" and fe["magsac_frames"] < 0.8 * (fe["frames"] - 1):
    print("ERROR: MAGSAC++ ran on fewer than 80 % of the image pairs"); ok = False
if s["lines"] == "lsd":
    print(f"lines: median {fe['lines_median']:.0f} per image, {fe['lines_tracked_median']:.0f} tracked")
    if fe["lines_median"] < 1: print("ERROR: no line features"); ok = False
print(f"estimator: exit code {s.get('estimator_exit_code')}, {s.get('estimator_frames')} of "
      f"{s['frames']} images, {s.get('poses')} poses, {s.get('restarts')} restarts")
if s.get("estimator_exit_code") != 0: print("ERROR: plvio_offline did not exit cleanly"); ok = False
if s.get("estimator_frames", 0) < s["frames"] - 1:
    print("ERROR: the estimator did not process every image"); ok = False
if code == 3:
    print("NOTE: PL-VIO did not initialize within these 300 images (a monocular VIO needs "
          "enough motion to start): " + str(s.get("initialization_messages")) + ". Front end and "
          "estimator ran; the evaluation is checked by the 'small' stage.")
elif "metrics" in s:
    m = s["metrics"]
    print(f"ATE rmse {m['ATE']['rmse']:.3f} m, RTE rmse {m['RTE']['rmse']:.3f} m, RRE rmse "
          f"{m['RRE']['rmse']:.2f} deg over {s['evaluated_gt_poses']} GT poses "
          "(300 images: a sanity value, not a result)")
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
    if [ "${BASELINE:-0}" = 1 ]; then
      run_one "$tag" "${name}_baseline" ${opts[@]+"${opts[@]}"} --frontend klt || failed+=("$tag(baseline)")
    fi
  done
  echo
  summary "$name" "${tags[@]}"
  [ "${BASELINE:-0}" = 1 ] && summary "${name}_baseline" "${tags[@]}"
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
  *)     sed -n '2,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
