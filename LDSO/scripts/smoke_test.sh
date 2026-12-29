#!/usr/bin/env bash
# Simple test: does every stage run on this machine? About two minutes.
#
#   bash scripts/smoke_test.sh              first 200 frames of R_01_easy
#   bash scripts/smoke_test.sh R_03_easy    another sequence
#
# 1. The CPU-only tests (synthetic stereo + IMU data): back end, loop closure,
#    pose graph and the run script.
# 2. 200 frames of the sequence, with the loop-closure thresholds lowered so
#    far that candidates are certain to appear, so that LightGlue + MAGSAC++ +
#    PnP of the loop closure run too. (The loops of this run are meaningless;
#    only "did it run" counts.)
# 3. Checks: every output file was written, every frame got a pose, landmarks
#    were triangulated from the stereo head, the back end did not restart.
#
# EXTRA adds run_ldso.py options, e.g.  EXTRA="--klt" bash scripts/smoke_test.sh
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -z "${PYTHON:-}" ]; then
  PYTHON="$ROOT/../.venv/bin/python"; [ -x "$PYTHON" ] || PYTHON=python3
fi
DATA_ROOT="${DATA_ROOT:-/workspace/prateeth/lamaria/data/training}"
VERSION="${VERSION:-version1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/workspace/prateeth/lamaria/benchmark-vio-out/ldso/$VERSION}"
TAG="${1:-R_01_easy}"
FRAMES="${FRAMES:-200}"
RUN_NAME="smoke_$(date +%Y%m%d_%H%M%S)"
OUT="$OUTPUT_ROOT/$TAG/$RUN_NAME"
read -r -a EXTRA_ARGS <<< "${EXTRA:-}"

cd "$ROOT"
fail() { echo; echo "SMOKE TEST FAILED: $*" >&2; exit 1; }

echo "=== 1/3 CPU tests (synthetic data)"
"$PYTHON" -m pytest tests -q -p no:cacheprovider || fail "the CPU tests"

echo "=== 2/3 $FRAMES frames of $TAG -> $OUT"
[ -d "$DATA_ROOT/$TAG" ] || fail "$DATA_ROOT/$TAG does not exist (set DATA_ROOT)"
mkdir -p "$OUT"
"$PYTHON" run_ldso.py "$TAG" --data-root "$DATA_ROOT" --output-root "$OUTPUT_ROOT" \
    --run-name "$RUN_NAME" --max-frames "$FRAMES" \
    --loop-min-time-gap-s 2 --loop-min-kf-gap 15 --loop-radius-m 50 \
    --loop-min-verified 15 --loop-min-inliers 8 \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} 2>&1 | tee "$OUT/run.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || fail "run_ldso.py stopped with an error (log: $OUT/run.log)"

echo "=== 3/3 outputs"
"$PYTHON" - "$OUT" "$FRAMES" <<'PYEOF' || fail "output checks (see above)"
import json, sys
from pathlib import Path

out, frames = Path(sys.argv[1]), int(sys.argv[2])
problems = []
names = ["estimate.txt", "estimate_vio.txt", "trajectory_tum.txt", "states.csv", "loops.csv",
         "frame_stats.csv", "reconstruction.ply", "run_config.json", "summary.json"]
has_gt = (out / "metrics.csv").exists()
if has_gt:
    names += ["metrics_vio.csv", "trajectory_plot.png"]
for name in names:
    if not (out / name).is_file() or (out / name).stat().st_size == 0:
        problems.append(f"{name} is missing or empty")
if not problems:
    s = json.loads((out / "summary.json").read_text())
    poses = len((out / "estimate.txt").read_text().splitlines())
    print(f"poses {poses} of {frames} frames, keyframes {s['keyframes']}, landmarks "
          f"{s['landmarks']} ({s['stereo_landmarks']} from the stereo head), loop candidates "
          f"{s['loop_candidates']}, loops {s['loops']}, window restarts {s['resets']}")
    if poses < frames - 5:
        problems.append(f"only {poses} poses for {frames} frames")
    if s["landmarks"] < 100:
        problems.append(f"only {s['landmarks']} landmarks were created")
    if s["stereo_landmarks"] == 0:
        problems.append("no landmark was triangulated from the stereo head")
    if s["resets"] > 0:
        problems.append(f"the back end restarted its window {s['resets']} times")
    if s["loop_candidates"] == 0:
        problems.append("the loop closure matched no candidate (it did not run)")
    if has_gt:
        print(f"ATE rmse {s['ATE']:.3f} m (smoother only {s['ATE_vio']:.3f} m), RTE "
              f"{s['RTE']:.3f} m, rotation {s['APE_rotation']:.2f} deg, GT frame {s['gt_sensor']}")
        if not s["ATE_vio"] < 1.0:
            problems.append(f"ATE of the smoother is {s['ATE_vio']:.2f} m after {frames} frames")
    else:
        print("no ground truth found: accuracy was not checked")
for p in problems:
    print("PROBLEM:", p)
sys.exit(1 if problems else 0)
PYEOF

echo
echo "SMOKE TEST OK ($OUT)"
