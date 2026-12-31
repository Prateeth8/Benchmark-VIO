"""The datasets of the benchmark and how each becomes an ASL folder
(cam0, cam1, imu0 with data.csv, the layout dataset.EurocDataset reads).

    dataset      sequences                           source on the pod
    lamaria      R_01_easy, R_03_easy                $LAMARIA_ROOT/<tag>            (ASL folders, used in place)
    tumvi        corridor1 ... corridor6             $TUMVI_BAGS/dataset-corridor<i>_512_16.bag
    euroc        MH_01_easy ... MH_05_difficult      $EUROC_ZIPS/machine_hall.zip
    euroc_calib  the calibration sequences with IMU  $EUROC_ZIPS/calibration_datasets.zip
    ego4d        every prepared clip                 video + IMU csv given to prepare_data.py

TUM-VI and EuRoC sequences are extracted from the bag / zip by `resolve` when a
run needs them (prepare.py), into the cache $DATA_CACHE on the pod's local
disk; there is no separate preparation step. A conversion made earlier under
$PREPARED_ROOT is used when it is there. Ego4D clips are made by
prepare_data.py ego4d (they need a video and an IMU file named by hand).

Calibration: LaMAria has a calibration.json per sequence (calibration.py);
EuRoC and TUM-VI use the configurations OpenVIO ships, which hold the
datasets' own calibration; an Ego4D clip needs an OpenVIO configuration
written by hand (Ego4D has no camera or camera-IMU calibration).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

KOSHA = Path(__file__).resolve().parent.parent
OPENVIO = KOSHA.parent

DEFAULT_ROOTS = {
    "LAMARIA_ROOT": "/workspace/prateeth/lamaria/data/training",
    "TUMVI_BAGS": "/workspace/prateeth/tum-vi-v1-data",
    "EUROC_ZIPS": "/workspace/prateeth/Euroc-Mav-Hall",
    "EGO4D_ROOT": "/workspace/prateeth/ego4d",
    "PREPARED_ROOT": "/workspace/prateeth/benchmark-vio-data",
    "DATA_CACHE": "/root/openvio/data",
}

DATASETS = ("lamaria", "tumvi", "euroc", "euroc_calib", "ego4d")
LAMARIA_SEQUENCES = ["R_01_easy", "R_03_easy"]
TUMVI_SEQUENCES = [f"corridor{i}" for i in range(1, 7)]
EUROC_SEQUENCES = ["MH_01_easy", "MH_02_easy", "MH_03_medium", "MH_04_difficult", "MH_05_difficult"]


def root(name: str) -> Path:
    return Path(os.environ.get(name, DEFAULT_ROOTS[name]))


def prepared(dataset: str, sequence: str = "") -> Path:
    return root("PREPARED_ROOT") / dataset / sequence


def cache(dataset: str, sequence: str = "") -> Path:
    return root("DATA_CACHE") / dataset / sequence


class SkipSequence(Exception):
    """The sequence cannot be run at all (e.g. a calibration sequence without IMU)."""


def tumvi_bag(sequence: str) -> Path:
    return root("TUMVI_BAGS") / f"dataset-{sequence}_512_16.bag"


@dataclass
class SequenceSpec:
    dataset: str
    name: str
    path: Path  # folder with cam0, (cam1,) imu0, or a parent of it (mav0/)
    config: Optional[Path]  # complete OpenVIO configuration; None: written from `calib`
    calib: Optional[Path]  # LaMAria calibration.json
    gt: Optional[Path]
    gt_format: str = "auto"  # tum / euroc / auto (evaluation.load_trajectory)
    note: str = ""


def _has_asl(path: Path) -> bool:
    return bool(path.is_dir() and (list(path.glob("cam0")) or list(path.glob("*/cam0")) or list(path.glob("*/*/cam0"))))


def _asl_root(path: Path) -> Optional[Path]:
    for pattern in ("cam0", "*/cam0", "*/*/cam0"):
        hits = sorted(path.glob(pattern))
        if hits:
            return hits[0].parent
    return None


def sequences(dataset: str) -> List[str]:
    """The sequences of a dataset that the benchmark runs."""
    if dataset == "lamaria":
        return list(LAMARIA_SEQUENCES)
    if dataset == "tumvi":
        return list(TUMVI_SEQUENCES)
    if dataset == "euroc":
        return list(EUROC_SEQUENCES)
    if dataset == "euroc_calib":
        from . import prepare

        return prepare.euroc_members(dataset)  # the sequence archives in calibration_datasets.zip
    if dataset == "ego4d":
        found = []
        for base in (prepared(dataset), cache(dataset)):
            for d in sorted(base.iterdir()) if base.is_dir() else []:
                asl = _asl_root(d) if d.is_dir() else None
                if asl is not None and (asl / "imu0" / "data.csv").is_file() and (d / "openvio.yaml").is_file() \
                        and d.name not in found:
                    found.append(d.name)
        return found
    raise ValueError(f"unknown dataset {dataset!r} (one of {DATASETS})")


def resolve(dataset: str, name: str, max_frames: int = 0, refresh: bool = False) -> SequenceSpec:
    """Where a sequence is and what it comes with. A TUM-VI or EuRoC
    sequence is extracted from its bag / zip first when it is not in the cache
    with at least `max_frames` frames (0: the whole sequence)."""
    if dataset == "lamaria":
        seq = root("LAMARIA_ROOT") / name
        if not _has_asl(seq):
            raise FileNotFoundError(f"LaMAria sequence {seq} not found (LAMARIA_ROOT)")
        gt = seq / "gt" / "pose_gt.txt"
        return SequenceSpec(dataset, name, seq, None, seq / "calibration.json",
                            gt if gt.is_file() else None, "auto")

    if dataset == "ego4d":
        seq = next((d for d in (prepared(dataset, name), cache(dataset, name)) if _has_asl(d)), None)
        if seq is None:
            raise FileNotFoundError(
                f"ego4d clip {name} is not there. Run:\n"
                f"  python {KOSHA / 'prepare_data.py'} ego4d --video ... --imu ... --name {name}")
    else:
        from . import prepare

        seq = prepare.ensure(dataset, name, max_frames, refresh)
    asl = _asl_root(seq)
    if asl is None:
        raise FileNotFoundError(f"{seq} has no cam0 folder")
    if not (asl / "imu0" / "data.csv").is_file():
        raise SkipSequence(f"{dataset} {name} has no IMU data (a camera-only calibration sequence): "
                           "a visual-inertial run is not possible")
    if dataset == "tumvi":
        gt = seq / "gt" / "pose_gt.txt"
        return SequenceSpec(dataset, name, seq, OPENVIO / "config" / "tum_vi_stereo.yaml", None,
                            gt if gt.is_file() else None, "tum",
                            "ground truth: motion capture, at the start and the end of a corridor sequence only")
    if dataset in ("euroc", "euroc_calib"):
        gt = asl / "state_groundtruth_estimate0" / "data.csv"
        return SequenceSpec(dataset, name, seq, OPENVIO / "config" / "euroc_stereo.yaml", None,
                            gt if gt.is_file() else None, "euroc",
                            "" if gt.is_file() else "no ground truth in this sequence: no error metrics")
    if dataset == "ego4d":
        config = seq / "openvio.yaml"
        if not config.is_file():
            raise FileNotFoundError(
                f"{config} is missing. Ego4D has no calibration: copy "
                f"{KOSHA / 'configs' / 'ego4d_template.yaml'} there and fill in the camera intrinsics and "
                "rig.imu_from_camera (see the README, 'Ego4D').")
        gt = seq / "gt" / "pose_gt.txt"
        return SequenceSpec(dataset, name, seq, config, None, gt if gt.is_file() else None, "tum",
                            "Ego4D has no ground-truth trajectory: no error metrics")
    raise ValueError(f"unknown dataset {dataset!r} (one of {DATASETS})")
