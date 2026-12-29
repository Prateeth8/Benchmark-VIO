#!/usr/bin/env bash
# OKVIS2 + Kosha front end on LaMAria: the three test stages.
#
#   bash scripts/run_benchmark.sh smoke                 200 frames of R_01_easy; checks every stage
#   bash scripts/run_benchmark.sh small                 1000 frames of R_01_easy, compared with GT
#   bash scripts/run_benchmark.sh full                  R_01_easy R_02_easy R_03_easy, complete, compared with GT
#   bash scripts/run_benchmark.sh all                   smoke, small, full; stops at the first failure
#   bash scripts/run_benchmark.sh full R_02_easy        selected sequences
#   bash scripts/run_benchmark.sh small -- --anchors 0  extra run_okvis2.py options after "--"
#
# Environment variables:
#   DATA_ROOT    default /workspace/prateeth/lamaria/data/training
#   OUTPUT_ROOT  default /workspace/prateeth/lamaria/benchmark-vio-out/okvis2
#   RUN_NAME     folder name of the run (default: <stage>_<date>_<time>)
#   BASELINE=1   small / full: also run OKVIS2 with its own BRISK front end
#                (--frontend brisk) and print both next to each other
#   PYTHON       default: <repo>/okvis2/.venv/bin/python if it exists, else python3
#
# Output: $OUTPUT_ROOT/<tag>/<run-name>/ with run.log. A failing sequence
# does not stop the others.
set -uo pipefail

KOSHA="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OKVIS="$(cd "$KOSHA/.." && pwd)"
if [ -z "${PYTHON:-}" ]; then
  if [ -x "$OKVIS/.venv/bin/python" ]; then PYTHON="$OKVIS/.venv/bin/python"; else PYTHON=python3; fi
fi
export DATA_ROOT="${DATA_ROOT:-/workspace/prateeth/lamaria/data/training}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-/workspace/prateeth/lamaria/benchmark-vio-out/okvis2}"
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
  "$PYTHON" run_okvis2.py "$tag" --run-name "$name" "$@" ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee "$out/run.log"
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
  echo "=== smoke 2/4: track bookkeeping and the tracks file"
  "$PYTHON" scripts/selftest.py || fail "self test (see above)"
  echo "=== smoke 3/4: 200 frames of $tag"
  run_one "$tag" "$name" --max-frames 200 || fail "run_okvis2.py stopped with an error (log: $out/run.log)"
  echo "=== smoke 4/4: outputs"
  for f in tracks.bin frontend_stats.csv frontend_summary.json okvis2_config.yaml okvis2.log \
           okvis2_trajectory.csv okvis2_frames.csv estimate.txt trajectory_tum.txt states.csv \
           run_config.json metrics.csv trajectory_plot.png; do
    [ -s "$out/$f" ] || fail "$f is missing or empty in $out"
  done
  "$PYTHON" - "$out" <<'PYEOF' || fail "output check (see above)"
import csv, json, re, sys
out = sys.argv[1]
ok = True
fs = json.load(open(f"{out}/frontend_summary.json"))
log = open(f"{out}/okvis2.log", errors="replace").read()
poses = [l for l in open(f"{out}/estimate.txt") if not l.startswith("#")]

print(f"front end: {fs['frames']} frames, {fs['observations']} keypoints in {fs['tracks']} tracks; "
      f"per frame (median) cam0 {fs['tracked0_median']:.0f} of {fs['detected0_median']:.0f} keypoints "
      f"continue a track, track length median {fs['track_length_median']:.0f} frames")
if fs["tracked0_median"] < 50:
    print("ERROR: the front end continues (almost) no tracks from frame to frame"); ok = False
if fs["duplicates_removed"]:
    print(f"ERROR: {fs['duplicates_removed']} keypoints shared a track id with another keypoint "
          "of their image"); ok = False
if "stereo_median" in fs:
    print(f"stereo: {fs['stereo_median']:.0f} matches per frame consistent with the rig, "
          f"{fs['tracks_in_all_cameras']} tracks seen by both cameras")
    if fs["tracks_in_all_cameras"] == 0:
        print("WARNING: no track is seen by both cameras (calibration of the rig?)")

# OKVIS2 must have read exactly what the front end wrote
m = re.search(r"Kosha front end: (\d+) frames, (\d+) keypoints", log)
if not m:
    print("ERROR: OKVIS2 did not report the tracks file"); ok = False
elif (int(m.group(1)), int(m.group(2))) != (fs["frames"], fs["observations"]):
    print(f"ERROR: OKVIS2 read {m.group(1)} frames / {m.group(2)} keypoints, the front end "
          f"wrote {fs['frames']} / {fs['observations']}"); ok = False
else:
    print(f"okvis2: read {m.group(1)} frames, {m.group(2)} keypoints from the tracks file")
missing = len(re.findall(r"no external tracks for the frame", log))
if missing:
    print(f"ERROR: OKVIS2 found no tracks for {missing} images (timestamps differ?)"); ok = False

print(f"poses: {len(poses)} for {fs['frames']} frames")
if len(poses) < 0.8 * fs["frames"]:
    print("ERROR: OKVIS2 estimated a pose for fewer than 80 % of the frames"); ok = False
rows = [r for r in csv.DictReader(open(f"{out}/okvis2_frames.csv"))]
lost = sum(r["tracking_quality"] == "2" for r in rows)
landmarks = sorted(int(r["landmarks"]) for r in rows)
print(f"tracking: lost on {lost} of {len(rows)} frames, median "
      f"{landmarks[len(landmarks) // 2] if landmarks else 0} landmarks")
if rows and lost > 0.2 * len(rows):
    print("ERROR: tracking lost on more than 20 % of the frames"); ok = False
if landmarks and landmarks[len(landmarks) // 2] < 30:
    print("ERROR: (almost) no landmarks: OKVIS2 does not associate the keypoints"); ok = False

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
      run_one "$tag" "${name}_baseline" ${opts[@]+"${opts[@]}"} --frontend brisk || failed+=("$tag(baseline)")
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
