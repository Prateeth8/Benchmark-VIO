#!/usr/bin/env python3
"""Tables of all runs of one name: <output-root>/<run-name>/<dataset>/<sequence>/<frontend>/run_info.json.

    python scripts/summarize.py <output-root>/<run-name>

Writes summary.csv (one line per run, every number) and summary.md (three
tables: trajectory errors, IMU biases and corrections, latency and
utilization) into that folder and prints summary.md.

Errors: ATE [m] and APE rotation [deg] after SE(3) alignment (unless --align
sim3 was given), RTE [m] and RRE [deg] over 1 s; rmse / mean / median.
"""

import csv
import json
import sys
from pathlib import Path

FRONTENDS = ["baseline", "disk", "disk_magsac", "disk_ransac", "eloftr"]
LETTER = {"baseline": "a", "disk": "b", "disk_magsac": "c", "disk_ransac": "d", "eloftr": "e"}
METRICS = [("ATE", "m"), ("RTE", "m"), ("APE_rotation", "deg"), ("RRE", "deg")]


def norm(values):
    return sum(float(v) ** 2 for v in values) ** 0.5 if values else None


def load(path: Path) -> dict:
    info = json.loads(path.read_text())
    res, vio = info.get("result") or {}, info.get("openvio") or {}
    front, imu = info.get("frontend") or {}, info.get("imu") or {}
    row = {
        "dataset": info.get("dataset", path.parents[2].name),
        "sequence": info.get("sequence", path.parents[1].name),
        "frontend": info.get("frontend_key", path.parent.name),
        "status": "ok",
        "frames": res.get("frames"), "poses": res.get("poses"),
        "covered_percent": 100.0 * res["covered_fraction"] if "covered_fraction" in res else None,
        "initialized_image": vio.get("initialized_image"),
        "evaluated_gt_poses": res.get("evaluated_gt_poses"), "gt_sensor": res.get("gt_sensor"),
        "map_points": vio.get("map_points"),
    }
    if not res:
        row["status"] = "failed: " + str((vio.get("stopped") or {}).get("reason") or "no trajectory")
    elif vio.get("returncode") != 0:
        row["status"] = "vio did not finish"
    elif "metrics" not in res:
        row["status"] = "no ground truth" if "evaluation_error" not in res else "no GT overlap"
    for name, _ in METRICS:
        for stat in ("rmse", "mean", "median"):
            row[f"{name}_{stat}"] = ((res.get("metrics") or {}).get(name) or {}).get(stat)
    for key in ("gyro_bias_norm", "accel_bias_norm", "time_offset_ms"):
        for stat in ("last", "mean", "std", "change"):
            row[f"{key}_{stat}"] = (imu.get(key) or {}).get(stat)
    corr = imu.get("corrections") or {}
    row["extrinsic_rotation_correction_deg"] = norm(corr.get("extrinsic_rotation_deg"))
    row["extrinsic_translation_correction_cm"] = norm(corr.get("extrinsic_translation_cm"))
    frames = res.get("frames") or (front.get("frames")) or 0
    fe_ms = sum((front.get("mean_stage_ms") or {}).values()) or None
    vio_ms = 1000.0 * vio["wall_s"] / frames if vio.get("wall_s") and frames else None
    row["frontend_ms_per_frame"], row["openvio_ms_per_frame"] = fe_ms, vio_ms
    row["total_ms_per_frame"] = (fe_ms or 0.0) + vio_ms if vio_ms is not None else None
    fu, vu = front.get("utilization") or {}, vio.get("utilization") or {}
    row["frontend_cpu_cores"], row["frontend_gpu_percent"] = fu.get("cpu_cores_mean"), fu.get("gpu_util_mean")
    row["frontend_gpu_memory_mb"] = fu.get("gpu_mem_max_mb")
    row["openvio_cpu_cores"] = vu.get("cpu_cores_mean")
    row["cpu_cores_available"] = (info.get("machine") or {}).get("cpu_count")
    row["gpu"] = (info.get("machine") or {}).get("gpu")
    return row


def fmt(value, digits=3):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    root = Path(sys.argv[1])
    paths = sorted(root.glob("*/*/*/run_info.json"))
    if not paths:
        raise SystemExit(f"no run_info.json under {root}/<dataset>/<sequence>/<frontend>/")
    rows = [load(p) for p in paths]
    order = {f: i for i, f in enumerate(FRONTENDS)}
    rows.sort(key=lambda r: (r["dataset"], r["sequence"], order.get(r["frontend"], 99)))

    with open(root / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def label(r):
        return {"baseline": "a) OpenVINS baseline", "disk": "b) OpenVINS + DISK + LightGlue",
                "disk_magsac": "c) OpenVINS + DISK + LightGlue + MAGSAC++",
                "disk_ransac": "d) OpenVINS + DISK + LightGlue + RANSAC",
                "eloftr": "e) OpenVINS + Efficient LoFTR"}.get(r["frontend"], r["frontend"])

    text = [f"# OpenVINS benchmark: {root.name}", ""]
    text += ["## Trajectory errors (rmse / mean / median)", ""]
    text.append(table(
        ["dataset", "sequence", "front end", "status", "poses / frames", "covered", "ATE [m]", "RTE [m]",
         "APE-R [deg]", "RRE [deg]", "GT poses"],
        [[r["dataset"], r["sequence"], label(r), r["status"], f"{fmt(r['poses'])} / {fmt(r['frames'])}",
          fmt(r["covered_percent"], 1) + " %"]
         + [" / ".join(fmt(r[f"{m}_{s}"]) for s in ("rmse", "mean", "median")) for m, _ in METRICS]
         + [fmt(r["evaluated_gt_poses"])] for r in rows]))
    text += ["", "## IMU biases and online corrections", ""]
    text.append(table(
        ["dataset", "sequence", "front end", "gyro bias [deg/s] last (change)", "accel bias [m/s^2] last (change)",
         "time offset [ms]", "extrinsic rotation [deg]", "extrinsic translation [cm]", "map points"],
        [[r["dataset"], r["sequence"], label(r),
          f"{fmt(r['gyro_bias_norm_last'], 4)} ({fmt(r['gyro_bias_norm_change'], 4)})",
          f"{fmt(r['accel_bias_norm_last'], 4)} ({fmt(r['accel_bias_norm_change'], 4)})",
          fmt(r["time_offset_ms_last"]), fmt(r["extrinsic_rotation_correction_deg"], 4),
          fmt(r["extrinsic_translation_correction_cm"], 4), fmt(r["map_points"])] for r in rows]))
    text += ["", "## Latency and utilization (per frame; the per-module table of a run is its latency.csv)", ""]
    text.append(table(
        ["dataset", "sequence", "front end", "front end [ms]", "OpenVINS [ms]", "total [ms]", "fps",
         "front end CPU cores", "front end GPU [%]", "GPU memory [MB]", "OpenVINS CPU cores", "cores available"],
        [[r["dataset"], r["sequence"], label(r), fmt(r["frontend_ms_per_frame"], 1),
          fmt(r["openvio_ms_per_frame"], 1), fmt(r["total_ms_per_frame"], 1),
          fmt(1000.0 / r["total_ms_per_frame"], 1) if r["total_ms_per_frame"] else "-",
          fmt(r["frontend_cpu_cores"], 2), fmt(r["frontend_gpu_percent"], 0), fmt(r["frontend_gpu_memory_mb"], 0),
          fmt(r["openvio_cpu_cores"], 2), fmt(r["cpu_cores_available"])] for r in rows]))
    gpus = sorted({r["gpu"] for r in rows if r["gpu"]})
    text += ["", "GPU: " + (", ".join(gpus) if gpus else "-"), ""]
    (root / "summary.md").write_text("\n".join(text))
    print("\n".join(text))
    print(f"written: {root / 'summary.md'}, {root / 'summary.csv'}")


if __name__ == "__main__":
    main()
