#!/usr/bin/env bash
# OpenVIO + DISK / LightGlue / MAGSAC++ on LaMAria, in three stages:
#
#   bash scripts/run_benchmark.sh smoke    400 frames of R_01_easy; checks every stage and stops
#                                          with a message at the first one that does not work
#   bash scripts/run_benchmark.sh small    the first 1000 frames of R_01_easy against the ground truth
#   bash scripts/run_benchmark.sh full     R_01_easy, R_02_easy, R_03_easy complete, against the ground truth
#   bash scripts/run_benchmark.sh all      smoke, then small, then full
#
# Other sequences:        TAGS="R_02_easy R_03_easy" bash scripts/run_benchmark.sh small
# With the baseline:      BASELINE=1 bash scripts/run_benchmark.sh full
#                         (also runs OpenVIO's own optical-flow tracker, same configuration, for comparison)
# Options of run_openvio.py: EXTRA="--stereo none --no-klt" bash scripts/run_benchmark.sh small
#
# Input:  $DATA_ROOT/<tag>/{cam0,cam1,imu0,calibration.json,gt/pose_gt.txt}
# Output: $OUTPUT_ROOT/<tag>/<stage>_<date_time>/  (with run.log); RUN_NAME replaces <stage>_<date_time>.
set -uo pipefail

KOSHA="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OPENVIO="$(cd "$KOSHA/.." && pwd)"
WORKSPACE="${WORKSPACE:-/workspace/prateeth}"
export DATA_ROOT="${DATA_ROOT:-$WORKSPACE/lamaria/data/training}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$WORKSPACE/lamaria/benchmark-vio-out/openvio}"
VENV="${VENV:-$OPENVIO/.venv}"
PYTHON="${PYTHON:-$VENV/bin/python}"
STAGE="${1:-}"
STAMP="$(date +%Y%m%d_%H%M%S)"
read -r -a EXTRA_ARGS <<< "${EXTRA:-}"
read -r -a TAGS <<< "${TAGS:-}"

cd "$KOSHA"
fail() { echo; echo "FAILED: $*" >&2; exit 1; }

preflight() {
  [ -x "$PYTHON" ] || fail "no Python environment at $VENV; run: bash $KOSHA/scripts/setup_pod.sh"
  [ -x "${OPENVIO_BIN:-$OPENVIO/build/bin/vio}" ] || fail "OpenVIO is not built; run: bash $KOSHA/scripts/setup_pod.sh"
  [ -d "$DATA_ROOT" ] || fail "DATA_ROOT=$DATA_ROOT does not exist"
}

run_one() {  # <tag> <run-name> [run_openvio.py options]
  local tag="$1" name="$2"; shift 2
  local out="$OUTPUT_ROOT/$tag/$name"
  mkdir -p "$out"
  echo "=== $tag -> $out"
  "$PYTHON" run_openvio.py "$tag" --run-name "$name" "$@" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} 2>&1 | tee "$out/run.log"
  return "${PIPESTATUS[0]}"
}

smoke() {
  local tag="${TAGS[0]:-R_01_easy}" name="${RUN_NAME:-smoke_$STAMP}"
  local out="$OUTPUT_ROOT/$tag/$name"
  run_one "$tag" "$name" --max-frames 400 --require-cuda \
    || echo "(run_openvio.py reported a failure; the checks below say what is missing)"
  for f in openvio_config.yaml tracks.json frame_stats.csv openvio.log frames.csv trajectory_tum.txt \
           estimate.txt metrics.csv trajectory_plot.png run_info.json; do
    [ -s "$out/$f" ] || fail "$f is missing or empty in $out (log: $out/run.log)"
  done
  "$PYTHON" - "$out" <<'PYEOF' || fail "smoke test checks (see above; log: $out/run.log)"
import csv, json, sys
out = sys.argv[1]
info = json.load(open(f"{out}/run_info.json"))
front, vio, res = info["frontend"], info["openvio"], info["result"]
stats = list(csv.DictReader(open(f"{out}/frame_stats.csv")))
ok = True

def check(condition, message):
    global ok
    if not condition:
        print("ERROR: " + message)
        ok = False

# --- front end
tracks = sorted(int(r["tracks"]) for r in stats[1:])
median_tracks = tracks[len(tracks) // 2]
m = front["mean_per_frame"]
age = front["median_track_age_frames"]
print(f"front end: {len(stats)} frames, {front['device']}, {front['frames_per_s']:.1f} fps; tracks per frame: "
      f"median {median_tracks}; {m['lightglue_matches']:.0f} LightGlue matches, {m['optical_flow']:.1f} by "
      f"optical flow; median track age {age} frames")
check(len(stats) == 400, "expected 400 frames")
check(median_tracks >= 30, "the front end gives (almost) no tracks")
check(m["lightglue_matches"] >= 30, "LightGlue matches (almost) nothing between consecutive images")
check(age is not None and age >= 5, "tracks live for fewer than 5 frames")
stereo = info["options"]["stereo"] != "none"
if stereo:
    print(f"stereo per frame: LightGlue {m['stereo_lightglue']:.1f}, added by dense stereo {m['stereo_dense']:.1f}; "
          f"stereo: {front['stereo']}")
    check(m["stereo_lightglue"] + m["stereo_dense"] >= 1.0, "(almost) no camera-1 matches")
    if front["stereo_agree_frames"] >= 20:
        print(f"dense stereo vs LightGlue: median difference {front['stereo_agree_px_median']:.2f} px "
              f"over {front['stereo_agree_frames']} frames")
        check(front["stereo_agree_px_median"] <= 2.0, "dense stereo disagrees with LightGlue (geometry?)")

# --- OpenVIO
init, ext = vio["initialized_image"], vio["external_tracks"] or {}
print(f"OpenVIO: exit code {vio['returncode']}, initialized at image {init} ({vio.get('initialization', '-')}), "
      f"{res['poses']} poses; tracks: {ext}")
check(vio["returncode"] == 0, "vio did not finish: " + str(vio["stopped"] or "see openvio.log"))
check(init is not None, "the estimator never initialized (see 'Initialized' / the initializer lines in openvio.log)")
check(bool(ext) and ext.get("used", 0) > 0, "vio did not use the track files")
if ext:
    check(ext.get("used", 0) >= 0.8 * ext.get("camera0", 0),
          "vio dropped more than 20 % of the tracks (image border? grid cap?)")
    if stereo and m["stereo_lightglue"] + m["stereo_dense"] >= 1.0:
        check(ext.get("camera1_used", 0) >= 0.5 * ext.get("camera1", 0),
              "vio rejected more than half of the camera-1 pixels (stereo extrinsics? epipolar threshold?)")
if init is not None:
    check(res["poses"] >= 0.9 * (res["frames"] - init - 1), "poses are missing after the initialization")

# --- evaluation
if "metrics" in res:
    mt = res["metrics"]
    print(f"ATE rmse {mt['ATE']['rmse']:.3f} m, RTE rmse {mt['RTE']['rmse']:.3f} m, APE rotation rmse "
          f"{mt['APE_rotation']['rmse']:.2f} deg, RRE rmse {mt['RRE']['rmse']:.2f} deg over "
          f"{res['evaluated_gt_poses']} GT poses, GT sensor {res['gt_sensor']} "
          f"(400 frames: a sanity value, not a result)")
    check(mt["RTE"]["rmse"] < 1.0, "the relative translation error over 1 s is above 1 m: the estimate diverged")
else:
    check(False, "no comparison with the ground truth: " + res.get("evaluation_error", "no --gt"))
sys.exit(0 if ok else 1)
PYEOF
  echo
  echo "SMOKE TEST PASSED ($out)"
}

sequences() {  # <stage> <default tags...>
  local stage="$1"; shift
  local tags=("${TAGS[@]+"${TAGS[@]}"}")
  [ ${#tags[@]} -eq 0 ] && tags=("$@")
  local name="${RUN_NAME:-${stage}_$STAMP}"
  local opts=()
  [ "$stage" = small ] && opts=(--max-frames 1000)
  local names="$name" failed=()
  for tag in "${tags[@]}"; do
    run_one "$tag" "$name" ${opts[@]+"${opts[@]}"} || failed+=("$tag")
    if [ "${BASELINE:-0}" = 1 ]; then
      run_one "$tag" "${name}_klt" ${opts[@]+"${opts[@]}"} --frontend klt || failed+=("$tag(klt)")
    fi
  done
  [ "${BASELINE:-0}" = 1 ] && names="$name,${name}_klt"
  echo
  "$PYTHON" scripts/summarize.py "$OUTPUT_ROOT" "$names" "${tags[@]}"
  if [ ${#failed[@]} -gt 0 ]; then
    echo "FAILED: ${failed[*]}" >&2
    return 1
  fi
}

case "$STAGE" in
  smoke) preflight; smoke ;;
  small) preflight; sequences small R_01_easy ;;
  full)  preflight; sequences full R_01_easy R_02_easy R_03_easy ;;
  all)   preflight; smoke && sequences small R_01_easy && sequences full R_01_easy R_02_easy R_03_easy ;;
  *)     sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
