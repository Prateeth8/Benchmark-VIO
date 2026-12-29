#!/usr/bin/env bash
# Simple test of every stage before a long run (about a minute).
#
#   bash scripts/smoke_test.sh              first 300 frames of R_01_easy
#   bash scripts/smoke_test.sh R_03_easy    another sequence
#
# 1. The tests that need no data (track feed, track file, configuration).
# 2. A short run: DISK + LightGlue + MAGSAC++ -> tracks -> LARVIO -> comparison
#    with the ground truth.
# 3. Checks that every output file was written, that tracking is not empty,
#    that MAGSAC++ estimated a model on most frame pairs, that the filter
#    initialized and that its poses are finite.
#
# The accuracy of 300 frames says little; this test only answers "does every
# stage run here". Options for run_larvio.py can be added with EXTRA, e.g.
#   EXTRA="--no-preprocess" bash scripts/smoke_test.sh
#   FRAMES=600 bash scripts/smoke_test.sh
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
DATA_ROOT="${DATA_ROOT:-/workspace/prateeth/lamaria/data/training}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/workspace/prateeth/lamaria/benchmark-vio-out/larvio}"
TAG="${1:-R_01_easy}"
FRAMES="${FRAMES:-300}"
RUN_NAME="smoke_$(date +%Y%m%d_%H%M%S)"
OUT="$OUTPUT_ROOT/$TAG/$RUN_NAME"

cd "$ROOT"
fail() { echo; echo "SMOKE TEST FAILED: $*" >&2; exit 1; }

[ -x "$PYTHON" ] && [ -x "$ROOT/build/larvio_tracks" ] \
  || fail "not set up; run  bash $ROOT/scripts/setup_runpod.sh"
[ -d "$DATA_ROOT/$TAG/cam0" ] || fail "no sequence at $DATA_ROOT/$TAG (set DATA_ROOT)"

read -r -a EXTRA_ARGS <<< "${EXTRA:-}"

echo "=== 1/3 tests without data"
"$ROOT/build/test_track_feed" "$ROOT/build" || fail "track feed test"
"$PYTHON" tests/test_frontend_io.py || fail "front-end file tests"

echo "=== 2/3 $FRAMES frames of $TAG -> $OUT"
mkdir -p "$OUT"
"$PYTHON" run_larvio.py "$TAG" --data-root "$DATA_ROOT" --output-root "$OUTPUT_ROOT" \
    --run-name "$RUN_NAME" --max-frames "$FRAMES" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
    2>&1 | tee "$OUT/run.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || fail "run_larvio.py stopped with an error (log: $OUT/run.log)"

echo "=== 3/3 outputs"
for f in tracks.bin frame_stats.csv larvio_config.yaml estimate.txt trajectory_tum.txt \
         states.csv backend.log metrics.csv metrics_sim3.csv trajectory_plot.png \
         summary.json run_config.json; do
  [ -s "$OUT/$f" ] || fail "$f is missing or empty in $OUT"
done
"$PYTHON" - "$OUT" "$FRAMES" <<'PYEOF' || fail "output check (see above)"
import csv, json, math, sys
out, frames = sys.argv[1], int(sys.argv[2])
stats = list(csv.DictReader(open(f"{out}/frame_stats.csv")))
states = list(csv.DictReader(open(f"{out}/states.csv")))
summary = json.load(open(f"{out}/summary.json"))
ok = True

tracked = sorted(int(r["tracked"]) for r in stats[1:])
median_tracked = tracked[len(tracked) // 2]
ages = sorted(float(r["track_age"]) for r in stats if r["track_age"])
age = ages[len(ages) // 2] if ages else float("nan")
fe = summary["frontend"]
print(f"front end: {len(stats)} frames at {fe['fps']:.1f} fps, tracked points per frame: "
      f"median {median_tracked}, min {tracked[0]}; median track age {age:.0f} frames")
if len(stats) != frames: print(f"ERROR: expected {frames} frames"); ok = False
if median_tracked < 30: print("ERROR: tracking is nearly empty"); ok = False
if not age >= 3: print("ERROR: tracks live for fewer than 3 frames"); ok = False
if fe["magsac_frames"] < 0.5 * (len(stats) - 1):
    print("ERROR: MAGSAC++ estimated a model on fewer than half of the frame pairs"); ok = False

es = summary["estimator"]
feats = sorted(int(r["features"]) for r in states)
print(f"estimator: {es['poses']} poses, first pose {es['initialization_delay_s']:.1f}s after the "
      f"first image, features per message: median {feats[len(feats) // 2]}, "
      f"path length {es['path_length_m']:.1f} m")
if es["poses"] < 10: print("ERROR: fewer than 10 poses"); ok = False
if es["state_became_non_finite"]: print("ERROR: the filter state became non-finite"); ok = False
last = states[-1]
if not all(math.isfinite(float(last[k])) for k in ("px", "py", "pz", "qw", "vx", "bgx", "bax", "td")):
    print("ERROR: the last state is not finite"); ok = False
speed = max(math.sqrt(sum(float(r[k]) ** 2 for k in ("vx", "vy", "vz"))) for r in states)
print(f"largest estimated speed: {speed:.2f} m/s, camera-IMU time offset at the end: "
      f"{1000.0 * float(last['td']):.2f} ms")
if speed > 20.0: print("ERROR: implausible speed (the filter diverged)"); ok = False

ev = summary.get("evaluation")
if ev is None:
    print("ERROR: no evaluation against the ground truth"); ok = False
else:
    m = ev["metrics"]
    print(f"vs ground truth ({ev['gt_sensor']} frame, {ev['evaluated_gt_poses']} poses): "
          f"ATE rmse {m['ATE']['rmse']:.3f} m, rotation rmse {m['APE_rotation']['rmse']:.2f} deg, "
          f"sim3 scale {ev['sim3_scale']:.3f}")
    if not math.isfinite(m["ATE"]["rmse"]): print("ERROR: ATE is not finite"); ok = False
sys.exit(0 if ok else 1)
PYEOF

echo
echo "SMOKE TEST PASSED ($OUT)"
