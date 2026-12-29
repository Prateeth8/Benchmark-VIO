#!/usr/bin/env bash
# OKVIS + Kosha front end (DISK + LightGlue + MAGSAC++) on LaMAria: the three test stages.
#
#   bash scripts/run_benchmark.sh smoke                 200 frames of R_01_easy; checks every stage
#   bash scripts/run_benchmark.sh small                 1000 frames of R_01_easy, compared with GT
#   bash scripts/run_benchmark.sh full                  R_01_easy R_02_easy R_03_easy, complete, compared with GT
#   bash scripts/run_benchmark.sh all                   smoke, small, full; stops at the first failure
#   bash scripts/run_benchmark.sh full R_02_easy        selected sequences
#   bash scripts/run_benchmark.sh small -- --imu-noise okvis     extra run_okvis.py options after "--"
#
# Environment variables:
#   DATA_ROOT    default /workspace/prateeth/lamaria/data/training
#   OUTPUT_ROOT  default /workspace/prateeth/lamaria/benchmark-vio-out/okvis
#   RUN_NAME     folder name of the run (default: <stage>_<date>_<time>)
#   PYTHON       default: <repo>/okvis/.venv/bin/python if it exists, else python3
#
# Output: $OUTPUT_ROOT/<tag>/<run-name>/ with run.log. The tracks of the front
# end are kept in $OUTPUT_ROOT/<tag>/_tracks and reused by later runs with the
# same front-end options. A failing sequence does not stop the others.
set -uo pipefail

KOSHA="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OKVIS="$(cd "$KOSHA/.." && pwd)"
if [ -z "${PYTHON:-}" ]; then
  if [ -x "$OKVIS/.venv/bin/python" ]; then PYTHON="$OKVIS/.venv/bin/python"; else PYTHON=python3; fi
fi
export DATA_ROOT="${DATA_ROOT:-/workspace/prateeth/lamaria/data/training}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-/workspace/prateeth/lamaria/benchmark-vio-out/okvis}"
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
  "$PYTHON" run_okvis.py "$tag" --run-name "$name" "$@" ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee "$out/run.log"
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
  [ -x "${OKVIS_BIN:-$OKVIS/build/okvis_app_kosha}" ] \
    || fail "okvis_app_kosha is not built (run scripts/setup_pod.sh)"
  echo "=== smoke 2/3: 200 frames of $tag"
  run_one "$tag" "$name" --max-frames 200 || fail "run_okvis.py stopped with an error (log: $out/run.log)"
  echo "=== smoke 3/3: outputs"
  for f in estimate.txt trajectory_tum.txt states.csv okvis.log okvis_config.yaml frames.csv \
           frontend_summary.json run_config.json metrics.csv trajectory_plot.png; do
    [ -s "$out/$f" ] || fail "$f is missing or empty in $out"
  done
  "$PYTHON" - "$out" <<'PYEOF' || fail "output check (see above)"
import csv, json, re, sys
out = sys.argv[1]
ok = True
poses = [l for l in open(f"{out}/estimate.txt") if not l.startswith("#")]
info = json.load(open(f"{out}/frontend_summary.json"))
log = open(f"{out}/okvis.log", errors="replace").read()
frames = 200
print(f"poses: {len(poses)} of {frames} frames")
if len(poses) < 0.9 * frames: print("ERROR: OKVIS returned a pose for fewer than 90 % of the frames"); ok = False
print(f"front end per frame (median): {info['cam0_tracks_median']:.0f} tracks in cam0, "
      f"{info['tracked_median']:.0f} continued ({info['klt_median']:.0f} by optical flow), "
      f"{info['stereo_median']:.0f} also in cam1, track age {info['track_age_median']:.0f} frames")
if info["tracked_median"] < 30: print("ERROR: tracking is nearly empty"); ok = False
if not info["track_age_median"] >= 3: print("ERROR: tracks live for fewer than 3 frames"); ok = False
if info["stereo_median"] < 1: print("WARNING: (almost) no track is matched in cam1; OKVIS runs on cam0 and the IMU")
stats = re.findall(r"external tracks: .*", log)
for line in stats[-2:]: print("okvis: " + line)
if not stats: print("ERROR: OKVIS did not report the external tracks (wrong program or no frames?)"); ok = False
m = re.search(r"with landmark ([\d.]+)", stats[-1]) if stats else None
if m and float(m.group(1)) < 20: print("ERROR: fewer than 20 tracks per frame became landmarks in OKVIS"); ok = False
if "Initialized!" not in log: print("WARNING: OKVIS did not report its initialisation in 200 frames (little motion?)")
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
  *)     sed -n '2,18p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
