#!/usr/bin/env bash
# BAD SLAM + Kosha front end on LaMAria: the three test stages.
#
#   bash scripts/run_benchmark.sh smoke                 200 frames of R_01_easy; checks every stage
#   bash scripts/run_benchmark.sh small                 1000 frames of R_01_easy, compared with GT
#   bash scripts/run_benchmark.sh full                  R_01_easy R_02_easy R_03_easy, complete, compared with GT
#   bash scripts/run_benchmark.sh all                   smoke, small, full; stops at the first failure
#   bash scripts/run_benchmark.sh full R_02_easy        selected sequences
#   bash scripts/run_benchmark.sh small -- --frontend none     extra run_badslam.py options after "--"
#
# Environment variables:
#   DATA_ROOT    default /workspace/prateeth/lamaria/data/training
#   OUTPUT_ROOT  default /workspace/prateeth/lamaria/benchmark-vio-out/badslam
#   RUN_NAME     folder name of the run (default: <stage>_<date>_<time>)
#   BASELINE=1   small / full: also run BAD SLAM without the front end
#                (--frontend none) and print both next to each other
#   PYTHON       default: <repo>/badslam/.venv/bin/python if it exists, else python3
#
# Output: $OUTPUT_ROOT/<tag>/<run-name>/ with run.log. A failing sequence
# does not stop the others.
set -uo pipefail

KOSHA="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BADSLAM="$(cd "$KOSHA/.." && pwd)"
if [ -z "${PYTHON:-}" ]; then
  if [ -x "$BADSLAM/.venv/bin/python" ]; then PYTHON="$BADSLAM/.venv/bin/python"; else PYTHON=python3; fi
fi
export DATA_ROOT="${DATA_ROOT:-/workspace/prateeth/lamaria/data/training}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-/workspace/prateeth/lamaria/benchmark-vio-out/badslam}"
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
  "$PYTHON" run_badslam.py "$tag" --run-name "$name" "$@" ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee "$out/run.log"
  return "${PIPESTATUS[0]}"
}

summary() {  # <run-name> <tags...>
  local name="$1"; shift
  "$PYTHON" scripts/summarize.py --output-root "$OUTPUT_ROOT" --run-name "$name" "$@"
}

smoke() {
  local tag="${TAGS[0]:-R_01_easy}" name="${RUN_NAME:-smoke_$STAMP}"
  local out="$OUTPUT_ROOT/$tag/$name"
  echo "=== smoke 1/3: environment"
  "$PYTHON" - <<'PYEOF' || fail "Python environment (run scripts/setup_pod.sh)"
import cv2, kornia, numpy, scipy, torch
print("torch", torch.__version__, "cuda:", torch.cuda.is_available(), "| opencv", cv2.__version__)
assert hasattr(cv2, "USAC_MAGSAC"), "this OpenCV has no MAGSAC++ (need >= 4.5)"
PYEOF
  echo "=== smoke 2/3: 200 frames of $tag"
  run_one "$tag" "$name" --max-frames 200 || fail "run_badslam.py stopped with an error (log: $out/run.log)"
  echo "=== smoke 3/3: outputs"
  for f in estimate.txt trajectory_tum.txt badslam_poses.txt badslam.log frames.csv \
           frontend_summary.json run_config.json metrics.csv trajectory_plot.png; do
    [ -s "$out/$f" ] || fail "$f is missing or empty in $out"
  done
  "$PYTHON" - "$out" <<'PYEOF' || fail "output check (see above)"
import csv, json, re, sys
out = sys.argv[1]
ok = True
poses = [l for l in open(f"{out}/estimate.txt") if not l.startswith("#")]
info = json.load(open(f"{out}/frontend_summary.json"))
log = open(f"{out}/badslam.log", errors="replace").read()
cfg = json.load(open(f"{out}/run_config.json"))["options"]
print(f"poses: {len(poses)} of {info['frames']} frames")
if len(poses) != info["frames"]: print("ERROR: BAD SLAM did not return a pose for every frame"); ok = False
print(f"stereo depth: median {100 * info['depth_valid_fraction_median']:.1f} % of the pixels, "
      f"median depth {info['depth_median_m']:.2f} m")
if not info["depth_valid_fraction_median"] > 0.005: print("ERROR: (almost) no stereo depth"); ok = False
if cfg["frontend"] != "none":
    pairs = info["frames"] - 1
    print(f"front end: {info['frontend_metric']} metric poses, {info['frontend_scale_carried']} scale "
          f"carried over, {info['frontend_none']} none of {pairs}; median {info['matches_median']:.0f} "
          f"matches, {info['inliers_median']:.0f} inliers")
    if info["inliers_median"] < 50: print("ERROR: the front end finds (almost) no inlier matches"); ok = False
    if info["frontend_metric"] + info["frontend_scale_carried"] < 0.8 * pairs:
        print("ERROR: the front end gives a pose on fewer than 80 % of the frames"); ok = False
    m = re.search(r"Front end: pose used on (\d+) frames.*", log)
    print("badslam: " + (m.group(0) if m else "front-end usage NOT REPORTED"))
    if not m or int(m.group(1)) < 0.8 * pairs:
        print("ERROR: BAD SLAM did not use the front-end poses"); ok = False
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
    if [ "${BASELINE:-0}" = 1 ]; then
      run_one "$tag" "${name}_baseline" ${opts[@]+"${opts[@]}"} --frontend none || failed+=("$tag(baseline)")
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
