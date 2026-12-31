#!/usr/bin/env bash
# OpenVIO with six front ends on LaMAria, TUM-VI, EuRoC and Ego4D.
#
#   bash scripts/run_benchmark.sh smoke      400 frames of LaMAria R_01_easy with every front end; checks the
#                                            outputs of each and says which front ends work
#   bash scripts/run_benchmark.sh small      the first 1000 frames of LaMAria R_01_easy with every front end
#   bash scripts/run_benchmark.sh lamaria    R_01_easy, R_03_easy                      every front end, complete
#   bash scripts/run_benchmark.sh tumvi      corridor1 ... corridor6                   (read from the bags)
#   bash scripts/run_benchmark.sh euroc      MH_01 ... MH_05                           (read from machine_hall.zip)
#   bash scripts/run_benchmark.sh euroc_calib  the EuRoC calibration sequences with IMU (calibration_datasets.zip)
# TUM-VI and EuRoC need no preparation: a run extracts its sequence (images to the local disk, $DATA_CACHE,
# default /root/openvio/data) the first time and reuses it for the other front ends.
#   bash scripts/run_benchmark.sh ego4d      every prepared Ego4D clip                 (prepare_data.py ego4d ...)
#   bash scripts/run_benchmark.sh all        lamaria, tumvi, euroc, euroc_calib, ego4d, one after the other
#
# Front ends: klt (a), disk (b), eloftr (c), disk_magsac (d), eloftr_oanet (e), disk_raft (f).
#   FRONTENDS="klt disk_magsac" bash scripts/run_benchmark.sh tumvi      chosen front ends
#   SEQUENCES="corridor1" bash scripts/run_benchmark.sh tumvi            chosen sequences
#   EXTRA="--stereo none" bash scripts/run_benchmark.sh euroc            options of run_openvio.py
#   RUN_NAME=paper1 bash scripts/run_benchmark.sh all                    name of the result folder (default
#                                                                        <stage>_<date_time>); the same name again
#                                                                        adds to / replaces runs in that folder
#
# Output: $OUTPUT_ROOT/<run-name>/<dataset>/<sequence>/<frontend>/ and, per run name, logs/, summary.md, summary.csv.
# A front end or sequence that fails does not stop the others; the failures are listed at the end.
set -uo pipefail

KOSHA="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OPENVIO="$(cd "$KOSHA/.." && pwd)"
export OUTPUT_ROOT="${OUTPUT_ROOT:-/workspace/prateeth/benchmark-vio-out/openvio}"
VENV="${VENV:-/root/openvio/venv}"
PYTHON="${PYTHON:-$VENV/bin/python}"
STAGE="${1:-}"
STAMP="$(date +%Y%m%d_%H%M%S)"
NAME="${RUN_NAME:-${STAGE}_$STAMP}"
read -r -a FRONTEND_LIST <<< "${FRONTENDS:-klt disk eloftr disk_magsac eloftr_oanet disk_raft}"
read -r -a EXTRA_ARGS <<< "${EXTRA:-}"
read -r -a SEQUENCE_LIST <<< "${SEQUENCES:-}"
FAILED=()
SKIPPED=()

cd "$KOSHA"
fail() { echo; echo "FAILED: $*" >&2; exit 1; }

preflight() {
  [ -x "$PYTHON" ] || fail "no Python environment at $VENV; run: bash $KOSHA/scripts/setup_pod.sh"
  [ -x "${OPENVIO_BIN:-$OPENVIO/build/bin/vio}" ] || fail "OpenVIO is not built; run: bash $KOSHA/scripts/setup_pod.sh"
  mkdir -p "$OUTPUT_ROOT/$NAME/logs"
}

run() {  # <dataset> <frontend> [run_openvio.py options]: all (chosen) sequences of the dataset
  local dataset="$1" frontend="$2"; shift 2
  local log="$OUTPUT_ROOT/$NAME/logs/${dataset}_${frontend}.log"
  echo "=== $dataset / $frontend -> $OUTPUT_ROOT/$NAME/$dataset (log: $log)"
  "$PYTHON" run_openvio.py --dataset "$dataset" ${SEQUENCE_LIST[@]+"${SEQUENCE_LIST[@]}"} \
      --frontend "$frontend" --run-name "$NAME" "$@" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} 2>&1 | tee "$log"
  local status="${PIPESTATUS[0]}"
  [ "$status" -eq 0 ] || FAILED+=("$dataset/$frontend")
  return "$status"
}

dataset_runs() {  # <dataset> [options]
  local dataset="$1"; shift
  # a dataset whose source is not there (no zip, no prepared Ego4D clip) is skipped, not failed
  if ! "$PYTHON" -c "import sys; from kosha_openvio import datasets; sys.exit(0 if datasets.sequences('$dataset') else 3)"; then
    echo "=== $dataset: no sequences found, skipped"
    SKIPPED+=("$dataset")
    return 0
  fi
  for frontend in "${FRONTEND_LIST[@]}"; do
    run "$dataset" "$frontend" "$@"
  done
}

finish() {
  echo
  "$PYTHON" scripts/summarize.py "$OUTPUT_ROOT/$NAME" || true
  [ ${#SKIPPED[@]} -eq 0 ] || echo "SKIPPED (no sequences found): ${SKIPPED[*]}"
  if [ ${#FAILED[@]} -gt 0 ]; then
    echo "FAILED (dataset/front end; see $OUTPUT_ROOT/$NAME/logs): ${FAILED[*]}" >&2
    exit 1
  fi
}

smoke() {
  SEQUENCE_LIST=("${SEQUENCE_LIST[@]:-R_01_easy}")
  local passed=() broken=()
  for frontend in "${FRONTEND_LIST[@]}"; do
    local require=(--require-cuda)
    [ "$frontend" = klt ] && require=()
    run lamaria "$frontend" --max-frames 400 ${require[@]+"${require[@]}"} \
      || echo "(run_openvio.py reported a failure; the checks below say what is missing)"
    local out="$OUTPUT_ROOT/$NAME/lamaria/${SEQUENCE_LIST[0]}/$frontend"
    if "$PYTHON" - "$out" "$frontend" <<'PYEOF'
import csv, json, os, sys
out, frontend = sys.argv[1], sys.argv[2]
ok = True

def check(condition, message):
    global ok
    if not condition:
        print("ERROR: " + message)
        ok = False

files = ["openvio_config.yaml", "openvio.log", "frames.csv", "trajectory_tum.txt", "estimate.txt", "metrics.csv",
         "trajectory_plot.png", "reconstruction.ply", "imu_report.csv", "imu_bias_plot.png", "latency.csv",
         "run_info.json"] + (["tracks.json", "frame_stats.csv"] if frontend != "klt" else [])
for name in files:
    check(os.path.isfile(f"{out}/{name}") and os.path.getsize(f"{out}/{name}") > 0, f"{name} is missing or empty")
if not os.path.isfile(f"{out}/run_info.json"):
    sys.exit(1)
info = json.load(open(f"{out}/run_info.json"))
front, vio, res = info.get("frontend") or {}, info.get("openvio") or {}, info.get("result") or {}

if frontend != "klt" and front.get("mean_per_frame"):
    m = front["mean_per_frame"]
    age = front["median_track_age_frames"]
    stats = list(csv.DictReader(open(f"{out}/frame_stats.csv")))
    print(f"front end: {front['description']}; {len(stats)} frames on {front['device']}, "
          f"{front['frames_per_s']:.1f} fps; tracks per frame {m['tracks']:.0f} ({m['tracked']:.0f} continued, "
          f"{m['new']:.0f} new), median track age {age} frames; stereo: {front['stereo']}")
    if front.get("matcher"): print("matcher: " + front["matcher"])
    if front.get("outlier_rejection"): print(front["outlier_rejection"])
    check(len(stats) == 400, "expected 400 frames")
    check(m["tracks"] >= 30, "the front end gives (almost) no tracks")
    check(m["tracked"] >= 20, "(almost) no track continues from one image to the next")
    check(age is not None and age >= 5, "tracks live for fewer than 5 frames")
    if info["options"]["stereo"] != "none":
        check(m["stereo_lightglue"] + m["stereo_dense"] >= 1.0, "(almost) no camera-1 matches")
elif frontend != "klt":
    check(False, "the front end did not finish (see the log)")

if vio:
    init, ext = vio.get("initialized_image"), vio.get("external_tracks") or {}
    print(f"OpenVIO: exit code {vio.get('returncode')}, initialized at image {init}, {res.get('poses')} poses, "
          f"{vio.get('map_points')} map points; stage times [ms] {vio.get('stage_ms')}; tracks {ext}")
    check(vio.get("returncode") == 0, "vio did not finish: " + str(vio.get("stopped") or "see openvio.log"))
    check(init is not None, "the estimator never initialized (see openvio.log)")
    check(bool(vio.get("stage_ms")), "vio printed no stage times")
    check((vio.get("map_points") or 0) > 0, "reconstruction.ply has no points")
    if frontend != "klt":
        check(ext.get("used", 0) > 0, "vio did not use the track files")
        check(ext.get("used", 0) >= 0.8 * ext.get("camera0", 0), "vio dropped more than 20 % of the tracks")
        if ext.get("camera1", 0) > 400:
            check(ext.get("camera1_used", 0) >= 0.5 * ext["camera1"],
                  "vio rejected more than half of the camera-1 pixels (stereo extrinsics? epipolar threshold?)")
    if init is not None and res:
        check(res["poses"] >= 0.9 * (res["frames"] - init - 1), "poses are missing after the initialization")
else:
    check(False, "vio did not run")

if "metrics" in res:
    mt = res["metrics"]
    print(f"ATE rmse {mt['ATE']['rmse']:.3f} m, RTE rmse {mt['RTE']['rmse']:.3f} m, APE rotation rmse "
          f"{mt['APE_rotation']['rmse']:.2f} deg, RRE rmse {mt['RRE']['rmse']:.2f} deg over "
          f"{res['evaluated_gt_poses']} GT poses, GT sensor {res['gt_sensor']} (400 frames: a sanity value)")
    check(mt["RTE"]["rmse"] < 1.0, "the relative translation error over 1 s is above 1 m: the estimate diverged")
else:
    check(False, "no comparison with the ground truth: " + str(res.get("evaluation_error", "no result")))
if info.get("imu"):
    print(f"IMU report: gyro bias {info['imu']['gyro_bias_norm']['last']:.4f} deg/s, accel bias "
          f"{info['imu']['accel_bias_norm']['last']:.4f} m/s^2, time offset "
          f"{info['imu']['time_offset_ms']['last']:.3f} ms, corrections {info['imu']['corrections']}")
sys.exit(0 if ok else 1)
PYEOF
    then passed+=("$frontend"); echo "--- smoke test of $frontend: PASSED"
    else broken+=("$frontend"); echo "--- smoke test of $frontend: FAILED (log: $OUTPUT_ROOT/$NAME/logs/lamaria_$frontend.log)"
    fi
  done
  echo
  "$PYTHON" scripts/summarize.py "$OUTPUT_ROOT/$NAME" || true
  echo "smoke test passed: ${passed[*]:-none}"
  if [ ${#broken[@]} -gt 0 ]; then
    echo "smoke test FAILED: ${broken[*]}" >&2
    exit 1
  fi
  echo "SMOKE TEST PASSED ($OUTPUT_ROOT/$NAME)"
}

case "$STAGE" in
  smoke) preflight; smoke ;;
  small) preflight; SEQUENCE_LIST=("${SEQUENCE_LIST[@]:-R_01_easy}"); dataset_runs lamaria --max-frames 1000; finish ;;
  lamaria|tumvi|euroc|euroc_calib|ego4d) preflight; dataset_runs "$STAGE"; finish ;;
  all)
    preflight
    [ ${#SEQUENCE_LIST[@]} -eq 0 ] || fail "SEQUENCES applies to one dataset, not to 'all'"
    for dataset in lamaria tumvi euroc euroc_calib ego4d; do dataset_runs "$dataset"; done
    finish ;;
  *) sed -n '2,25p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
