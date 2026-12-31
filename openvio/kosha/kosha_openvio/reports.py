"""Reports of a run besides the trajectory errors:

  * IMU biases and online corrections (imu_report.csv, imu_bias_plot.png):
    the gyroscope and accelerometer bias OpenVIO estimates over the run
    (frames.csv), and what it corrected in the calibration: the camera-IMU
    time offset and the camera-IMU extrinsics (the "Calibration:" line of
    openvio.log; they move because OpenVIO estimates them online).
  * latency.csv: time per frame of every module, its share of the total, and
    the utilization of the machine while the front end and the estimator ran
    (CPU cores in use by this process and its children, GPU utilization and
    memory from nvidia-smi).
"""

from __future__ import annotations

import csv
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


# ---------------------------------------------------------- utilization ------


class ResourceMonitor:
    """Samples, in a background thread, the CPU time of this process and its
    children (psutil) and the GPU (nvidia-smi) while a stage runs.

        with ResourceMonitor() as m: ...work...
        m.summary() -> cpu_cores_mean/max, gpu_util_mean/max [%], gpu_mem_max_mb, samples
    """

    def __init__(self, interval_s: float = 1.0, gpu: bool = True):
        self.interval = float(interval_s)
        self.use_gpu = gpu
        self.cpu: List[float] = []
        self.gpu_util: List[float] = []
        self.gpu_mem: List[float] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._times: Dict[int, float] = {}
        self._wall = 0.0

    def _cpu_seconds(self) -> Dict[int, float]:
        import psutil

        out = {}
        me = psutil.Process()
        for proc in [me] + me.children(recursive=True):
            try:
                t = proc.cpu_times()
                out[proc.pid] = t.user + t.system
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return out

    def _sample_gpu(self) -> None:
        try:
            text = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5).stdout
            util, mem = text.strip().splitlines()[0].split(",")[:2]
            self.gpu_util.append(float(util))
            self.gpu_mem.append(float(mem))
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            self.use_gpu = False  # no GPU or no nvidia-smi: stop asking

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                now, times = time.perf_counter(), self._cpu_seconds()
            except Exception:  # psutil missing or failing must not stop a run
                return
            # CPU seconds used since the last sample by the processes alive at both samples
            used = sum(t - self._times[pid] for pid, t in times.items() if pid in self._times)
            used += sum(t for pid, t in times.items() if pid not in self._times)  # a child started in between
            dt = now - self._wall
            if dt > 0:
                self.cpu.append(max(used, 0.0) / dt)
            self._times, self._wall = times, now
            if self.use_gpu:
                self._sample_gpu()

    def __enter__(self) -> "ResourceMonitor":
        try:
            self._times, self._wall = self._cpu_seconds(), time.perf_counter()
        except Exception as exc:
            print(f"note: no CPU utilization ({exc})")
            return self
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)

    def summary(self) -> dict:
        def stat(values, fn):
            return float(fn(values)) if values else None

        return {
            "cpu_cores_mean": stat(self.cpu, np.mean), "cpu_cores_max": stat(self.cpu, np.max),
            "gpu_util_mean": stat(self.gpu_util, np.mean), "gpu_util_max": stat(self.gpu_util, np.max),
            "gpu_mem_max_mb": stat(self.gpu_mem, np.max), "samples": len(self.cpu),
        }


def machine() -> dict:
    """CPUs this process may use and the GPU, for the latency table."""
    info = {"cpu_count": None, "gpu": None}
    try:
        import os

        info["cpu_count"] = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        pass
    # a pod sees the machine's cores but may use only its vCPU quota (cgroup)
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max" and info["cpu_count"]:
            info["cpu_count"] = max(1, min(info["cpu_count"], int(int(quota) / int(period))))
    except (OSError, ValueError):
        try:
            quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
            period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
            if quota > 0 and period > 0 and info["cpu_count"]:
                info["cpu_count"] = max(1, min(info["cpu_count"], int(quota / period)))
        except (OSError, ValueError):
            pass
    try:
        text = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=5).stdout.strip()
        info["gpu"] = text.splitlines()[0] if text else None
    except (OSError, subprocess.SubprocessError):
        pass
    return info


# -------------------------------------------------------------- latency ------


def write_latency(path: Path, frames: int, frontend_stages_ms: Dict[str, float],
                  vio_stages_ms: Dict[str, float], vio_wall_s: float,
                  frontend_use: Optional[dict], vio_use: Optional[dict], cpu_count) -> List[dict]:
    """latency.csv: one row per module. `frontend_stages_ms` and
    `vio_stages_ms` are milliseconds per frame. The estimator's row "other"
    is its wall time not covered by the stages (reading and decoding images,
    IMU, track files, output)."""
    frames = max(int(frames), 1)
    rows = []

    def add(phase, module, ms, use):
        rows.append({"phase": phase, "module": module, "ms_per_frame": ms, "use": use})

    for name, ms in frontend_stages_ms.items():
        add("front end (Python, GPU)", name, ms, frontend_use)
    vio_total = 1000.0 * vio_wall_s / frames
    for name, ms in vio_stages_ms.items():
        add("OpenVIO (C++, CPU)", name, ms, vio_use)
    if vio_wall_s > 0:
        add("OpenVIO (C++, CPU)", "other (image decoding, files)", max(vio_total - sum(vio_stages_ms.values()), 0.0),
            vio_use)
    total = sum(r["ms_per_frame"] for r in rows)

    def cell(value, digits=1):
        return "" if value is None else f"{value:.{digits}f}"

    out = []
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["phase", "module", "ms_per_frame", "share_percent", "cpu_cores_used_mean", "cpu_cores_used_max",
                    "cpu_cores_available", "cpu_utilization_percent", "gpu_utilization_mean_percent",
                    "gpu_utilization_max_percent", "gpu_memory_max_mb"])

        def write(phase, module, ms, use):
            use = use or {}
            cores = use.get("cpu_cores_mean")
            row = [phase, module, f"{ms:.2f}", f"{100.0 * ms / total:.1f}" if total > 0 else "",
                   cell(cores, 2), cell(use.get("cpu_cores_max"), 2), cpu_count or "",
                   cell(100.0 * cores / cpu_count if cores is not None and cpu_count else None),
                   cell(use.get("gpu_util_mean")), cell(use.get("gpu_util_max")), cell(use.get("gpu_mem_max_mb"), 0)]
            w.writerow(row)
            out.append(row)

        for r in rows:
            write(r["phase"], r["module"], r["ms_per_frame"], None)
        # utilization is measured per phase, not per module
        fe = sum(r["ms_per_frame"] for r in rows if r["phase"].startswith("front end"))
        vo = sum(r["ms_per_frame"] for r in rows if r["phase"].startswith("OpenVIO"))
        if fe > 0:
            write("front end (Python, GPU)", "ALL MODULES", fe, frontend_use)
        if vo > 0:
            write("OpenVIO (C++, CPU)", "ALL MODULES", vo, vio_use)
        write("total", "front end + OpenVIO", total, None)
        w.writerow([])
        w.writerow(["frames", frames])
        w.writerow(["frames_per_second_sequential", f"{1000.0 / total:.2f}" if total > 0 else ""])
        w.writerow(["note", "ms_per_frame: mean wall time per frame; utilization: sampled once a second while the "
                            "phase ran (CPU cores used by this process and its children; GPU of the whole card)"])
    return out


def print_latency(rows: List[list]) -> None:
    print("latency [ms per frame], share, CPU cores used (mean), GPU utilization (mean):")
    for r in rows:
        use = (f"  cpu {r[4]} cores" if r[4] else "") + (f"  gpu {r[8]} %" if r[8] else "")
        print(f"  {r[0]:26s} {r[1]:32s} {float(r[2]):8.2f}  {r[3]:>5s} %{use}")


# ------------------------------------------------------------------ IMU ------


def parse_calibration_line(log_text: str) -> dict:
    """The last "Calibration: ..." line of openvio.log: time offset [s],
    extrinsic rotation [deg] and translation [cm] relative to the configuration."""
    out = {}
    lines = re.findall(r"Calibration: (.*)", log_text)
    if not lines:
        return out
    line = lines[-1]
    m = re.search(r"time_offset=(\S+)", line)
    if m:
        out["time_offset_s"] = float(m.group(1))
    for key in ("extrinsic_rotation_deg", "extrinsic_translation_cm"):
        m = re.search(key + r"=(\S+)", line)
        if m:
            try:
                out[key] = [float(v) for v in m.group(1).split(",")]
            except ValueError:
                pass
    return out


def imu_report(frames_csv: Path, log_path: Path, out_dir: Path) -> Optional[dict]:
    """imu_report.csv and imu_bias_plot.png from frames.csv and openvio.log.
    Returns the numbers, or None when the estimator wrote no state."""
    rows = []
    if frames_csv.is_file():
        with open(frames_csv, newline="") as f:
            for r in csv.DictReader(f):
                try:
                    rows.append([float(r[k]) for k in ("time", "bgx", "bgy", "bgz", "bax", "bay", "baz",
                                                         "time_offset")])
                except (KeyError, TypeError, ValueError):
                    continue
    if len(rows) < 2:
        return None
    a = np.asarray(rows, dtype=np.float64)
    t = a[:, 0] - a[0, 0]
    bg, ba, off = np.degrees(a[:, 1:4]), a[:, 4:7], 1e3 * a[:, 7]
    calib = parse_calibration_line(log_path.read_text(errors="replace")) if log_path.is_file() else {}

    def stats(v):
        return {"first": float(v[0]), "last": float(v[-1]), "mean": float(v.mean()), "std": float(v.std()),
                "min": float(v.min()), "max": float(v.max()), "change": float(v[-1] - v[0])}

    report = {"duration_s": float(t[-1]), "states": int(len(a))}
    table = []
    for name, unit, values in (("gyro_bias", "deg/s", bg), ("accel_bias", "m/s^2", ba)):
        for axis, column in zip("xyz", values.T):
            report[f"{name}_{axis}"] = stats(column)
            table.append((f"{name}_{axis}", unit, stats(column)))
        norm = np.linalg.norm(values, axis=1)
        report[f"{name}_norm"] = stats(norm)
        table.append((f"{name}_norm", unit, stats(norm)))
    report["time_offset_ms"] = stats(off)
    table.append(("camera_imu_time_offset", "ms", stats(off)))
    report["corrections"] = calib

    with open(out_dir / "imu_report.csv", "w", newline="") as f:
        w = csv.writer(f)
        cols = ["first", "last", "mean", "std", "min", "max", "change"]
        w.writerow(["quantity", "unit"] + cols)
        for name, unit, s in table:
            w.writerow([name, unit] + [f"{s[c]:.6f}" for c in cols])
        w.writerow([])
        w.writerow(["correction", "unit", "value", "description"])
        w.writerow(["time_offset", "ms", f"{off[-1]:.4f}",
                    "camera exposure minus image time stamp on the IMU clock, estimated online (configured: 0)"])
        if "extrinsic_rotation_deg" in calib:
            r = calib["extrinsic_rotation_deg"]
            w.writerow(["extrinsic_rotation", "deg", f"{float(np.linalg.norm(r)):.5f}",
                        "rotation of the camera-IMU extrinsics away from the calibration (" +
                        " ".join(f"{v:.5f}" for v in r) + ")"])
        if "extrinsic_translation_cm" in calib:
            p = calib["extrinsic_translation_cm"]
            w.writerow(["extrinsic_translation", "cm", f"{float(np.linalg.norm(p)):.5f}",
                        "translation of the camera-IMU extrinsics away from the calibration (" +
                        " ".join(f"{v:.5f}" for v in p) + ")"])
        w.writerow(["states", "", len(a), "images with an estimator state"])

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 1, figsize=(11, 9), dpi=130, sharex=True)
        for axis, column, color in zip("xyz", bg.T, ("#257de0", "#f47230", "#2ca25f")):
            axes[0].plot(t, column, color=color, lw=1.2, label=axis)
        for axis, column, color in zip("xyz", ba.T, ("#257de0", "#f47230", "#2ca25f")):
            axes[1].plot(t, column, color=color, lw=1.2, label=axis)
        axes[2].plot(t, off, color="#191919", lw=1.2)
        axes[0].set_ylabel("gyroscope bias [deg/s]")
        axes[1].set_ylabel("accelerometer bias [m/s$^2$]")
        axes[2].set_ylabel("camera-IMU time offset [ms]")
        axes[2].set_xlabel("time since the first state [s]")
        for ax in axes:
            ax.grid(True, color="#e6e6e6", lw=0.8)
        axes[0].legend(frameon=False, ncol=3, loc="upper right")
        fig.suptitle("IMU biases and time offset estimated by OpenVIO", x=0.02, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(out_dir / "imu_bias_plot.png")
        plt.close(fig)
    except Exception as exc:  # a plot must not cost the numbers
        print(f"note: imu_bias_plot.png was not written ({exc})")
    return report


def parse_stage_times(log_text: str) -> Dict[str, float]:
    """The "Stage times [ms per image]: ..." line of openvio.log."""
    lines = re.findall(r"Stage times \[ms per image\]: (.*)", log_text)
    if not lines:
        return {}
    out = {}
    for key, value in re.findall(r"(\w+)=([-+0-9.eE]+)", lines[-1]):
        if key != "images":
            out[key] = float(value)
    return out
