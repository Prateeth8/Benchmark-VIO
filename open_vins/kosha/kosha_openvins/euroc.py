"""EuRoC MAV sequences straight from the downloaded archive.

machine_hall.zip holds one zip per sequence (MH_01_easy.zip, ...). A sequence
is unpacked once, when a run needs it, into $DATA_CACHE/euroc/<sequence>
(default /root/openvins/data, the pod's local disk: much faster to read than
the network volume): cam0, cam1, imu0 and the ground truth, and only the
first --max-frames images when given. It is reused when it holds enough
frames.
"""

from __future__ import annotations

import os
import shutil
import time
import zipfile
from pathlib import Path
from typing import List

SEQUENCES = ["MH_01_easy", "MH_02_easy", "MH_03_medium", "MH_04_difficult", "MH_05_difficult"]
PARTS = ("cam0", "cam1", "imu0", "state_groundtruth_estimate0")
MARKER = "prepared.txt"


def archive() -> Path:
    return Path(os.environ.get("EUROC_ZIPS", "/workspace/prateeth/Euroc-Mav-Hall")) / "machine_hall.zip"


def cache(sequence: str) -> Path:
    return Path(os.environ.get("DATA_CACHE", "/root/openvins/data")) / "euroc" / sequence


def members() -> List[str]:
    """Names of the sequences in the archive (reads its directory only)."""
    with zipfile.ZipFile(archive()) as outer:
        return sorted(Path(n).stem for n in outer.namelist() if n.lower().endswith(".zip"))


def _is_enough(folder: Path, max_frames: int) -> bool:
    marker = folder / MARKER
    if not marker.is_file():
        return False
    have = None
    for line in marker.read_text().splitlines():
        if line.startswith("frames_limit:"):
            have = int(line.split(":", 1)[1])
    return have is not None and (have == 0 or (max_frames > 0 and have >= max_frames))


def ensure(sequence: str, max_frames: int = 0) -> Path:
    """The folder of a sequence (it has mav0/), unpacked from the archive when it is not in the cache."""
    out = cache(sequence)
    if _is_enough(out, max_frames):
        print(f"euroc {sequence}: using {out}")
        return out
    source = archive()
    if not source.is_file():
        raise FileNotFoundError(f"{source} not found (set EUROC_ZIPS to the folder of machine_hall.zip)")
    started = time.perf_counter()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    print(f"euroc {sequence}: unpacking from {source}"
          + (f" (first {max_frames} frames)" if max_frames > 0 else "") + f" -> {out}", flush=True)
    with zipfile.ZipFile(source) as outer:
        member = next((n for n in outer.namelist()
                       if n.lower().endswith(".zip") and Path(n).stem == sequence), None)
        if member is None:
            raise FileNotFoundError(f"{source} has no {sequence}.zip (it has: {members()})")
        # the inner zip is copied to the local disk first: zipfile needs to seek in it
        tmp = out.parent / f".{sequence}.zip"
        with outer.open(member) as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst, length=64 * 1024 * 1024)
    try:
        with zipfile.ZipFile(tmp) as z:
            wanted, images = [], {}
            for n in z.namelist():
                if n.endswith("/") or "mav0/" not in n:
                    continue
                rel = n[n.index("mav0/") + 5:]
                part = rel.split("/", 1)[0]
                if part not in PARTS:
                    continue  # leica0, pointcloud0, ...
                if part in ("cam0", "cam1") and "/data/" in rel:
                    images.setdefault(part, []).append(n)
                else:
                    wanted.append(n)
            for files in images.values():
                files.sort()
                wanted += files[:max_frames] if max_frames > 0 else files
            for n in wanted:
                target = out / n[n.index("mav0/"):]
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(n) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
    finally:
        tmp.unlink(missing_ok=True)
    counts = {p: len(v[:max_frames] if max_frames > 0 else v) for p, v in images.items()}
    (out / MARKER).write_text(f"source: {source}:{member}\nframes_limit: {max_frames}\nimages: {counts}\n")
    print(f"euroc {sequence}: {counts} images in {time.perf_counter() - started:.0f} s", flush=True)
    return out
