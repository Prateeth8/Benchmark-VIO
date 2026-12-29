#!/usr/bin/env bash
# A few minutes' check of every stage before a long run.
#
#   bash scripts/smoke_test.sh              first 300 frames of R_01_easy
#   bash scripts/smoke_test.sh R_03_easy    another sequence
#
# 1. The GTSAM back end alone on simulated data (no dataset, no GPU, no DSO):
#    gravity, IMU preintegration, stereo triangulation, DSO's scale-free
#    relative poses, a loop closure.
# 2. MixVPR: downloads the weights if needed, loads them, computes descriptors.
# 3. 300 frames of the sequence with the loop-candidate thresholds lowered so
#    far that candidates are certain to appear, so that the loop closure code
#    runs too. (The loop closures of this run are meaningless; only "did it
#    run" counts.)
# 4. Checks that every output file was written and that each stage did its
#    part: tracks, stereo matches, DSO tracking on the DISK keypoints, DSO
#    relative poses in the graph, landmarks from the stereo head, an error
#    against the ground truth that is not absurd.
#
# Options for run_dso.py can be added with EXTRA, e.g.
#   EXTRA="--dso-points hybrid" bash scripts/smoke_test.sh
#   EXTRA="--no-dso" bash scripts/smoke_test.sh         (before pydso is built)
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -z "${PYTHON:-}" ]; then
  PYTHON="$ROOT/../.venv/bin/python"; [ -x "$PYTHON" ] || PYTHON=python3
fi
DATA_ROOT="${DATA_ROOT:-/workspace/prateeth/lamaria/data/training}"
VERSION="${VERSION:-version1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/workspace/prateeth/lamaria/benchmark-vio-out/dso/$VERSION}"
TAG="${1:-R_01_easy}"
FRAMES="${FRAMES:-300}"
RUN_NAME="smoke_$(date +%Y%m%d_%H%M%S)"
OUT="$OUTPUT_ROOT/$TAG/$RUN_NAME"

cd "$ROOT"
fail() { echo; echo "SMOKE TEST FAILED: $*" >&2; exit 1; }
read -r -a EXTRA_ARGS <<< "${EXTRA:-}"
USE_DSO=1
case " ${EXTRA:-} " in *" --no-dso "*) USE_DSO=0;; esac
USE_LOOPS=1
case " ${EXTRA:-} " in *" --no-loops "*) USE_LOOPS=0;; esac

echo "=== 1/4 GTSAM back end on simulated data"
"$PYTHON" tests/test_backend_synthetic.py || fail "the back end fails on simulated data (see above)"

echo "=== 2/4 MixVPR weights and model"
if [ "$USE_LOOPS" = 1 ]; then
  "$PYTHON" -m kosha_dso.place_recognition || fail "MixVPR (see the message above)"
else
  echo "skipped (--no-loops)"
fi

echo "=== 3/4 $FRAMES frames of $TAG -> $OUT"
[ -d "$DATA_ROOT/$TAG" ] || fail "$DATA_ROOT/$TAG does not exist (set DATA_ROOT)"
mkdir -p "$OUT"
"$PYTHON" run_dso.py "$TAG" --data-root "$DATA_ROOT" --output-root "$OUTPUT_ROOT" \
    --run-name "$RUN_NAME" --max-frames "$FRAMES" --video-seconds 5 \
    --kf-window 3 --loop-min-time-gap-s 3 --loop-similarity=-1 --loop-min-inliers 1 \
    --loop-min-pnp-inliers 6 ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
    2>&1 | tee "$OUT/run.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || fail "run_dso.py stopped with an error (log: $OUT/run.log)"

echo "=== 4/4 outputs"
FILES="estimate.txt estimate_online.txt trajectory_tum.txt states.csv keyframe_states.csv
       frame_stats.csv reconstruction.ply summary.json run_config.json basalt_calib.json
       tracking_video.mp4"
[ -f "$DATA_ROOT/$TAG/gt/pose_gt.txt" ] && FILES="$FILES metrics.csv metrics_online.csv trajectory_plot.png"
[ "$USE_LOOPS" = 1 ] && FILES="$FILES keyframes.csv loop_candidates.csv loops.csv"
[ "$USE_DSO" = 1 ] && FILES="$FILES dso_trajectory.txt"
for f in $FILES; do
  [ -s "$OUT/$f" ] || fail "$f is missing or empty in $OUT"
done
"$PYTHON" - "$OUT" "$FRAMES" "$USE_DSO" "$USE_LOOPS" <<'PYEOF' || fail "output check (see above)"
import csv, json, sys
out, frames, use_dso, use_loops = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1", sys.argv[4] == "1"
stats = list(csv.DictReader(open(f"{out}/frame_stats.csv")))
summary = json.load(open(f"{out}/summary.json"))
ok = True
def check(cond, text):
    global ok
    print(("  ok    " if cond else "  FAIL  ") + text)
    ok = ok and bool(cond)

def med(col, rows=stats):
    v = sorted(float(r[col]) for r in rows if r[col] != "")
    return v[len(v) // 2] if v else float("nan")

check(len(stats) == frames, f"{len(stats)} frames processed (expected {frames})")
check(med("tracked", stats[1:]) >= 30, f"tracked points per frame: median {med('tracked', stats[1:]):.0f}")
check(med("track_age") >= 5, f"median track age {med('track_age'):.0f} frames")
check(med("stereo") >= 5, f"stereo matches per frame: median {med('stereo'):.0f}")
kfs = [r for r in stats if r["backend_keyframe"] == "1"]
check(len(kfs) >= frames // 10, f"{len(kfs)} back-end keyframes")
check(med("landmarks", kfs[5:]) >= 30, f"landmarks in the window: median {med('landmarks', kfs[5:]):.0f}")
check(summary["landmarks_stereo"] > 0,
      f"landmarks from the stereo head: {summary['landmarks_stereo']}, over time: {summary['landmarks_mono']}")
print(f"  window optimization: median {med('optimize_ms', kfs):.0f} ms per keyframe; "
      f"speed {summary['fps']} frames per second")
if use_dso:
    tracked = sum(r["dso_tracked"] == "1" for r in stats)
    check(tracked >= 0.5 * frames, f"DSO tracked {tracked} of {frames} frames "
          f"({summary['dso_keyframes']} keyframes, {summary['dso_restarts']} restarts)")
    log = open(f"{out}/run.log", errors="replace").read()
    import re
    m = re.search(r"new points on DISK keypoints (\d+), by its own selector (\d+)", log)
    if m:
        check(int(m.group(1)) > 0, f"DSO points on DISK keypoints: {m.group(1)}, by its selector: {m.group(2)}")
    m = re.search(r"DSO relative poses: (\d+) from DSO, (\d+) in the graph", log)
    check(bool(m) and int(m.group(2)) > 0, m.group(0) if m else "DSO relative poses: not reported")
if use_loops:
    cands = list(csv.DictReader(open(f"{out}/loop_candidates.csv")))
    loops = list(csv.DictReader(open(f"{out}/loops.csv")))
    check(len(cands) > 0, f"{len(cands)} loop candidates retrieved, {len(loops)} reached the pose computation")
for name in ("metrics", "metrics_online", "metrics_dso"):
    m = summary["metrics"].get(name)
    if m:
        print(f"  {name}: ATE rmse {m['ATE']['rmse']:.3f} m, rotation {m['APE_rotation']['rmse']:.2f} deg "
              f"({m['alignment']}, scale {m['scale']:.3f}, {m['gt_poses']} GT poses)")
m = summary["metrics"].get("metrics_online")
if m:
    # 300 frames are 15 s of walking: anything near this is a broken estimate
    check(m["ATE"]["rmse"] < 2.0, "online trajectory within 2 m of the ground truth")
sys.exit(0 if ok else 1)
PYEOF

echo
echo "SMOKE TEST PASSED ($OUT)"
