#!/usr/bin/env bash
# OpenVINS baseline (unmodified estimator, its own KLT tracker) on LaMAria.
#
#   bash scripts/run_benchmark.sh smoke      400 frames of R_01_easy; checks that every output is there
#   bash scripts/run_benchmark.sh lamaria    R_01_easy and R_03_easy, complete, against the ground truth
#   bash scripts/run_benchmark.sh euroc      EuRoC machine hall MH_01 ... MH_05 (unpacked from machine_hall.zip)
#   bash scripts/run_benchmark.sh tumvi      TUM-VI: the corridor and room bags that are there
#   bash scripts/run_benchmark.sh monado     Monado SLAM datasets (Valve Index): the three short MIO sequences
#                                            (SEQUENCES="MIO01 MIO02 ..." for others), unpacked from their zips
#   bash scripts/run_benchmark.sh kosha      a Kosha recording: segment seg0 of its existing VIO (SEQUENCES="seg0 seg1")
#
#   SEQUENCES="R_01_easy" bash scripts/run_benchmark.sh lamaria     chosen sequences
#   EXTRA="--cameras 1" bash scripts/run_benchmark.sh lamaria       options of run_openvins.py
#   RUN_NAME=baseline1 bash scripts/run_benchmark.sh lamaria        name of the result folder
#   FRONTEND=disk bash scripts/run_benchmark.sh smoke|lamaria|euroc|tumvi   DISK + LightGlue tracks in place of KLT (GPU)
#   FRONTEND=disk_magsac bash scripts/run_benchmark.sh lamaria      the same with MAGSAC++ outlier rejection (custom2)
#   JOBS=4 FRONTEND=disk bash scripts/run_benchmark.sh tumvi        4 sequences at a time (one log per sequence;
#                                                                   the latency / utilization numbers are then shared)
#
# Output: $OUTPUT_ROOT/<run-name>/lamaria/<sequence>/baseline/ and, per run name, logs/, summary.md, summary.csv
# (OUTPUT_ROOT default /workspace/prateeth/benchmark-vio-out/openvins).
set -uo pipefail

KOSHA="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OPENVINS="$(cd "$KOSHA/.." && pwd)"
export OUTPUT_ROOT="${OUTPUT_ROOT:-/workspace/prateeth/benchmark-vio-out/openvins}"
VENV="${VENV:-/root/openvins/venv}"
PYTHON="${PYTHON:-$VENV/bin/python}"
STAGE="${1:-}"
NAME="${RUN_NAME:-${STAGE}_$(date +%Y%m%d_%H%M%S)}"
read -r -a EXTRA_ARGS <<< "${EXTRA:-}"
read -r -a SEQUENCE_LIST <<< "${SEQUENCES:-}"

cd "$KOSHA"
fail() { echo; echo "FAILED: $*" >&2; exit 1; }

preflight() {
  [ -x "$PYTHON" ] || fail "no Python environment at $VENV; run: bash $KOSHA/scripts/setup_pod.sh"
  [ -x "${OPENVINS_BIN:-$OPENVINS/build_kosha/kosha_serial_msckf}" ] || fail "OpenVINS is not built; run: bash $KOSHA/scripts/setup_pod.sh"
  mkdir -p "$OUTPUT_ROOT/$NAME/logs"
}

DATASET=lamaria
FRONTEND="${FRONTEND:-klt}"
VARIANT=baseline; [ "$FRONTEND" = klt ] || VARIANT="$FRONTEND"
run() {  # [run_openvins.py options]
  local log="$OUTPUT_ROOT/$NAME/logs/${DATASET}_${VARIANT}.log"
  echo "=== $DATASET / OpenVINS $VARIANT -> $OUTPUT_ROOT/$NAME/$DATASET (log: $log)"
  "$PYTHON" run_openvins.py ${SEQUENCE_LIST[@]+"${SEQUENCE_LIST[@]}"} --dataset "$DATASET" --frontend "$FRONTEND" --run-name "$NAME" "$@" \
      ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} 2>&1 | tee "$log"
  return "${PIPESTATUS[0]}"
}

run_parallel() {  # one run_openvins.py per sequence, $JOBS at a time; progress of each on the terminal
  local seqs=(${SEQUENCE_LIST[@]+"${SEQUENCE_LIST[@]}"}) pids=() started=() failed=0 seq pid waited
  local logs="$OUTPUT_ROOT/$NAME/logs"
  if [ "${#seqs[@]}" -eq 0 ]; then
    read -r -a seqs <<< "$("$PYTHON" run_openvins.py --dataset "$DATASET" --list)"
  fi
  [ "${#seqs[@]}" -gt 0 ] || return 1
  echo "=== $DATASET / OpenVINS $VARIANT, $JOBS at a time: ${seqs[*]}"
  echo "    logs: $logs/${DATASET}_${VARIANT}_<sequence>.log"

  alive() {  # number of started runs that are still running
    local n=0 p
    for p in ${pids[@]+"${pids[@]}"}; do
      if kill -0 "$p" 2>/dev/null; then n=$((n + 1)); fi
    done
    echo "$n"
  }
  progress() {  # the last line of the log of every started sequence
    local i state
    echo "--- $(date +%H:%M:%S)"
    for i in "${!started[@]}"; do
      state="done   "; if kill -0 "${pids[$i]}" 2>/dev/null; then state="running"; fi
      printf '  %-10s %s  %s\n' "${started[$i]}" "$state" \
        "$(tail -n 1 "$logs/${DATASET}_${VARIANT}_${started[$i]}.log" 2>/dev/null | cut -c1-160)"
    done
  }
  pause() {  # 5 s; the progress every 30 s
    sleep 5
    waited=$((waited + 5))
    if [ $((waited % 30)) -eq 0 ]; then progress; fi
  }

  waited=0
  for seq in "${seqs[@]}"; do
    while [ "$(alive)" -ge "$JOBS" ]; do pause; done
    echo "--- start $seq"
    "$PYTHON" run_openvins.py "$seq" --dataset "$DATASET" --frontend "$FRONTEND" --run-name "$NAME" \
        ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} > "$logs/${DATASET}_${VARIANT}_${seq}.log" 2>&1 &
    pids+=("$!")
    started+=("$seq")
  done
  while [ "$(alive)" -gt 0 ]; do pause; done
  progress
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  return "$failed"
}

smoke() {
  SEQUENCE_LIST=("${SEQUENCE_LIST[@]:-R_01_easy}")
  run --max-frames 400 || echo "(run_openvins.py reported a failure; the checks below say what is missing)"
  local out="$OUTPUT_ROOT/$NAME/lamaria/${SEQUENCE_LIST[0]}/$VARIANT"
  "$PYTHON" - "$out" <<'PYEOF' || fail "smoke test checks (see above; log: $OUTPUT_ROOT/$NAME/logs/lamaria_$VARIANT.log, estimator: $out/openvins.log)"
import json, os, sys
out = sys.argv[1]
ok = True

def check(condition, message):
    global ok
    if not condition:
        print("ERROR: " + message)
        ok = False

for name in ["config/estimator_config.yaml", "openvins.log", "frames.csv", "timing.txt", "estimate.txt",
             "trajectory_tum.txt", "metrics.csv", "trajectory_plot.png", "reconstruction.ply", "imu_report.csv",
             "imu_bias_plot.png", "latency.csv", "run_info.json"]:
    check(os.path.isfile(f"{out}/{name}") and os.path.getsize(f"{out}/{name}") > 0, f"{name} is missing or empty")
if not os.path.isfile(f"{out}/run_info.json"):
    sys.exit(1)
info = json.load(open(f"{out}/run_info.json"))
est, res = info.get("openvio") or {}, info.get("result") or {}
if est:
    init = est.get("initialized_image")
    print(f"OpenVINS: exit code {est.get('returncode')}, initialized at image {init}, {res.get('poses')} poses, "
          f"{est.get('map_points')} map points; stage times [ms] {est.get('stage_ms')}; {est.get('summary')}")
    check(est.get("returncode") == 0, "the estimator did not finish: " + str(est.get("stopped") or "see openvins.log"))
    check(init is not None, "the estimator never initialized (see the [init] lines in openvins.log)")
    check((est.get("map_points") or 0) > 0, "reconstruction.ply has no points")
    if init is not None and res:
        check(res["poses"] >= 0.8 * (res["frames"] - init - 1), "poses are missing after the initialization")
else:
    check(False, "the estimator did not run")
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
  echo
  "$PYTHON" scripts/summarize.py "$OUTPUT_ROOT/$NAME" || true
  echo "SMOKE TEST PASSED ($OUTPUT_ROOT/$NAME)"
}

case "$STAGE" in
  smoke) preflight; smoke ;;
  lamaria|euroc|tumvi|kosha|monado)
    DATASET="$STAGE"
    preflight
    status=0
    if [ "${JOBS:-1}" -gt 1 ]; then run_parallel || status=1; else run || status=1; fi
    echo
    "$PYTHON" scripts/summarize.py "$OUTPUT_ROOT/$NAME" || true
    [ "$status" -eq 0 ] || fail "a sequence did not finish (logs: $OUTPUT_ROOT/$NAME/logs/)" ;;
  *) sed -n '2,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
