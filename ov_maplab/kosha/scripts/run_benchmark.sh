#!/usr/bin/env bash
# ov_maplab (OpenVINS) + Kosha front end on LaMAria: the three test stages.
#
#   bash scripts/run_benchmark.sh smoke                 300 frames of R_01_easy; checks every stage
#   bash scripts/run_benchmark.sh small                 1000 frames of R_01_easy, compared with GT
#   bash scripts/run_benchmark.sh full                  R_01_easy R_02_easy R_03_easy, complete, compared with GT
#   bash scripts/run_benchmark.sh all                   smoke, small, full; stops at the first failure
#   bash scripts/run_benchmark.sh full R_02_easy        selected sequences
#   bash scripts/run_benchmark.sh small -- --ov-set max_slam=75     extra run_ovmaplab.py options after "--"
#
# Environment variables:
#   DATA_ROOT    default /workspace/prateeth/lamaria/data/training
#   OUTPUT_ROOT  default /workspace/prateeth/lamaria/benchmark-vio-out/ov_maplab
#   RUN_NAME     folder name of the run (default: <stage>_<date>_<time>)
#   PYTHON       default: <repo>/ov_maplab/.venv/bin/python if it exists, else python3
#
# Output: $OUTPUT_ROOT/<tag>/<run-name>/ with run.log. A failing sequence
# does not stop the others.
set -uo pipefail

KOSHA="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OVMAPLAB="$(cd "$KOSHA/.." && pwd)"
if [ -z "${PYTHON:-}" ]; then
  if [ -x "$OVMAPLAB/.venv/bin/python" ]; then PYTHON="$OVMAPLAB/.venv/bin/python"; else PYTHON=python3; fi
fi
export DATA_ROOT="${DATA_ROOT:-/workspace/prateeth/lamaria/data/training}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-/workspace/prateeth/lamaria/benchmark-vio-out/ov_maplab}"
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
  "$PYTHON" run_ovmaplab.py "$tag" --run-name "$name" "$@" ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee "$out/run.log"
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
  [ -x "${KOSHA_OV_BINARY:-$KOSHA/bin/kosha_serial_msckf}" ] \
    || fail "the estimator is not built (run scripts/setup_pod.sh)"
  echo "=== smoke 2/3: 300 frames of $tag"
  run_one "$tag" "$name" --max-frames 300 || fail "run_ovmaplab.py stopped with an error (log: $out/run.log)"
  echo "=== smoke 3/3: outputs"
  for f in tracks.bin frames.csv frontend_summary.json run_config.json imu.csv backend.log \
           backend_summary.txt estimate.txt states.csv trajectory_tum.txt metrics.csv trajectory_plot.png \
           openvins_config/estimator_config.yaml openvins_config/kalibr_imu_chain.yaml \
           openvins_config/kalibr_imucam_chain.yaml; do
    [ -s "$out/$f" ] || fail "$f is missing or empty in $out"
  done
  "$PYTHON" - "$out" <<'PYEOF' || fail "output check (see above)"
import csv, json, sys
out = sys.argv[1]
ok = True
info = json.load(open(f"{out}/frontend_summary.json"))
back = info["backend"]
poses = [l for l in open(f"{out}/estimate.txt") if not l.startswith("#")]
frames = info["frames"]
print(f"front end: {info['frontend_fps']:.1f} frames/s; cam0 per frame (median): "
      f"{info['cam0_detected_median']:.0f} keypoints, {info['cam0_matched_median']:.0f} LightGlue matches, "
      f"{info['cam0_tracked_median']:.0f} MAGSAC++ inliers, {info['cam0_tracks_median']:.0f} tracks")
if info["cam0_tracked_median"] < 50: print("ERROR: (almost) no tracks are continued in cam0"); ok = False
if info["cameras"] > 1:
    print(f"cam1 per frame (median): {info['cam1_tracked_median']:.0f} continued, "
          f"{info['cam1_tracks_median']:.0f} tracks; stereo: {info['stereo_verified_per_frame_median']:.0f} "
          f"verified pairs, {info['stereo_per_frame_median']:.0f} common tracks")
    if info["cam1_tracked_median"] < 50: print("ERROR: (almost) no tracks are continued in cam1"); ok = False
    if info["stereo_per_frame_median"] < 1:
        print("WARNING: no stereo tracks (the cameras overlap little; the metric scale then comes "
              "from the IMU alone)")
print(f"track length: mean {info['track_length_mean']:.1f}, median {info['track_length_median']:.0f}, "
      f"90 % {info['track_length_p90']:.0f} frames")
if info["track_length_p90"] < 4: print("ERROR: tracks are too short for the filter (90 % under 4 frames)"); ok = False
init = int(back.get("init_frame", -1))
print(f"estimator: {len(poses)} poses of {frames} frames, initialized at frame {init}, "
      f"{back.get('zero_velocity_updates')} zero-velocity updates, path {float(back.get('path_length_m', 0)):.2f} m")
if init < 0: print("ERROR: the estimator did not initialize (see backend.log)"); ok = False
if len(poses) < 0.5 * frames: print("ERROR: poses for fewer than half of the frames"); ok = False
if back.get("diverged") == "1": print("ERROR: the estimate diverged"); ok = False
if int(back.get("frames_without_tracks", 0)) > 0: print("ERROR: frames without tracks in the estimator"); ok = False
rows = {r[0]: r for r in csv.reader(open(f"{out}/metrics.csv")) if r}
print(f"ATE rmse {rows['ATE'][2]} m, RTE rmse {rows['RTE'][2]} m, RRE rmse {rows['RRE'][2]} deg "
      f"over {rows['evaluated_gt_poses'][1]} GT poses (300 frames: a sanity value, not a result)")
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
