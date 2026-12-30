"""DISK keypoints and LightGlue matching from kornia, for AirSLAM.

AirSLAM (C++) calls two functions of ``Frontend`` through an embedded Python
interpreter:

    detect(image)                 -> keypoints (N,2), scores (N,), descriptors (N,128)
    match(k0, d0, k1, d1, w, h)   -> index0 (M,), index1 (M,), scores (M,)

The networks and their settings are the ones of the DISK front end of
Basalt-VIO-Kosha (kosha_vio/frontend.py). MAGSAC++ runs on the C++ side
(core/src/point_matcher.cc, OpenCV).

This module must not import cv2: the process already holds the OpenCV that
AirSLAM is linked to, and a second copy from a Python wheel can clash with it.

Check outside AirSLAM that the networks load and run on this machine:

    python -m airslam_kornia.disk_lightglue
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import kornia.feature as KF

DEFAULTS: Dict[str, Any] = {
    "device": "auto",
    # DISK detector
    "disk_weights": "depth",
    "max_keypoints": 1024,
    "detection_window": 5,
    "score_threshold": 0.0,
    "border": 4,  # discard detections closer than this to the image border
    "amp": True,  # mixed precision for DISK on CUDA
    # LightGlue matcher
    "lg_filter_threshold": 0.1,
    "lg_depth_confidence": 0.95,
    "lg_width_confidence": 0.99,
    # MixVPR place recognition (version 3)
    "vpr": False,
    "vpr_weights": "",  # empty: python/weights/mixvpr_resnet50_4096.ckpt, downloaded if missing
    "vpr_rotate_deg": 0,  # rotate the image upright first (multiple of 90)
}


def _load_pretrained(build):
    """Build a kornia model with pretrained weights.

    The official DISK checkpoint is stored in PyTorch's pre-1.6 format, which
    newer PyTorch refuses to read with ``weights_only=True`` (what recent
    kornia versions request). If the normal load fails, retry with a full
    unpickle. The files come from the kornia / DISK authors' own repositories.
    """
    try:
        return build()
    except Exception as first_error:  # kornia wraps the unpickling error
        if "weights_only" not in str(first_error):
            raise
        original = torch.load

        def legacy_load(*args, **kwargs):
            kwargs["weights_only"] = False
            return original(*args, **kwargs)

        torch.load = legacy_load
        try:
            return build()
        finally:
            torch.load = original


class Frontend:
    descriptor_dim = 128

    def __init__(self, options: Optional[Dict[str, Any]] = None):
        cfg = dict(DEFAULTS)
        unknown = sorted(set(options or {}) - set(cfg))
        if unknown:
            raise ValueError(f"unknown front-end options: {unknown}")
        cfg.update(options or {})
        self.cfg = cfg

        device = str(cfg["device"])
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                f"device {device} was requested, but PyTorch sees no CUDA device "
                f"(torch {torch.__version__})"
            )

        # the same results on every run
        torch.manual_seed(0)

        self.disk = _load_pretrained(
            lambda: KF.DISK.from_pretrained(str(cfg["disk_weights"]))
        )
        self.disk = self.disk.to(self.device).eval()
        self.matcher = (
            _load_pretrained(
                lambda: KF.LightGlue(
                    "disk",
                    filter_threshold=float(cfg["lg_filter_threshold"]),
                    depth_confidence=float(cfg["lg_depth_confidence"]),
                    width_confidence=float(cfg["lg_width_confidence"]),
                )
            )
            .to(self.device)
            .eval()
        )
        print(
            f"airslam_kornia: DISK ({cfg['disk_weights']}) + LightGlue on {self.device}, "
            f"torch {torch.__version__}, up to {cfg['max_keypoints']} keypoints",
            flush=True,
        )

        self.place = None
        self.place_dim = 0
        if cfg["vpr"]:
            from .place_recognition import PlaceDescriptor

            self.place = PlaceDescriptor(
                str(cfg["vpr_weights"]) or None, self.device, int(cfg["vpr_rotate_deg"])
            )
            self.place_dim = int(self.place.dim)
            print(f"airslam_kornia: MixVPR on {self.device}, descriptor {self.place_dim}-d",
                  flush=True)

    # ---------------------------------------------------- place recognition --

    @torch.inference_mode()
    def describe_place(self, image: np.ndarray) -> np.ndarray:
        """image: (H,W) uint8 gray -> MixVPR descriptor (D,) float32, unit norm."""
        if self.place is None:
            raise RuntimeError("place recognition is off (frontend.vpr)")
        tensor = torch.from_numpy(np.ascontiguousarray(image)).to(self.device)
        gray = tensor.float().div_(255.0)[None, None]
        return np.ascontiguousarray(self.place.describe(gray), dtype=np.float32)

    # ------------------------------------------------------------ detection --

    @torch.inference_mode()
    def detect(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """image: (H,W) uint8 gray. Returns float32 arrays: keypoints (N,2) as
        x, y in pixels, detection scores (N,) and descriptors (N,128)."""
        cfg = self.cfg
        if image.ndim != 2:
            raise ValueError(f"expected a gray image (H,W), got shape {image.shape}")
        h, w = image.shape
        tensor = torch.from_numpy(np.ascontiguousarray(image)).to(self.device)
        gray = tensor.float().div_(255.0)[None, None]
        rgb = gray.repeat(1, 3, 1, 1)

        use_amp = bool(cfg["amp"]) and self.device.type == "cuda"
        with torch.autocast(device_type=self.device.type, enabled=use_amp):
            f = self.disk(
                rgb,
                n=int(cfg["max_keypoints"]),
                window_size=int(cfg["detection_window"]),
                score_threshold=float(cfg["score_threshold"]),
                pad_if_not_divisible=True,
            )[0]

        k = f.keypoints.float()
        d = f.descriptors.float()
        s = f.detection_scores.float()
        b = int(cfg["border"])
        keep = (
            (k[:, 0] >= b)
            & (k[:, 0] <= w - 1 - b)
            & (k[:, 1] >= b)
            & (k[:, 1] <= h - 1 - b)
        )
        k, d, s = k[keep], d[keep], s[keep]
        return (
            np.ascontiguousarray(k.cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(s.cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(d.cpu().numpy(), dtype=np.float32),
        )

    # ------------------------------------------------------------- matching --

    @torch.inference_mode()
    def match(
        self,
        keypoints0: np.ndarray,
        descriptors0: np.ndarray,
        keypoints1: np.ndarray,
        descriptors1: np.ndarray,
        width: int,
        height: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """LightGlue on two sets of DISK features (keypoints in pixels).
        Returns the matched pairs: index into set 0 (int32), index into set 1
        (int32) and the matching score in [0, 1] (float32)."""
        empty = (
            np.zeros(0, np.int32),
            np.zeros(0, np.int32),
            np.zeros(0, np.float32),
        )
        if len(keypoints0) == 0 or len(keypoints1) == 0:
            return empty

        def to_device(a: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(self.device)

        size = torch.tensor([[float(width), float(height)]], device=self.device)
        out = self.matcher(
            {
                "image0": {
                    "keypoints": to_device(keypoints0)[None],
                    "descriptors": to_device(descriptors0)[None],
                    "image_size": size,
                },
                "image1": {
                    "keypoints": to_device(keypoints1)[None],
                    "descriptors": to_device(descriptors1)[None],
                    "image_size": size,
                },
            }
        )
        matches0 = out["matches0"][0]
        scores0 = out["matching_scores0"][0]
        index0 = torch.nonzero(matches0 >= 0, as_tuple=False)[:, 0]
        if index0.numel() == 0:
            return empty
        return (
            np.ascontiguousarray(index0.cpu().numpy(), dtype=np.int32),
            np.ascontiguousarray(matches0[index0].cpu().numpy(), dtype=np.int32),
            np.ascontiguousarray(scores0[index0].float().cpu().numpy(), dtype=np.float32),
        )


# ----------------------------------------------------------------- self test --


def _test_image(height: int, width: int, seed: int = 0) -> np.ndarray:
    """A textured image: random blocks of several sizes, slightly blurred."""
    rng = np.random.default_rng(seed)
    image = np.zeros((height, width), dtype=np.float32)
    for cell in (8, 16, 32, 64):
        blocks = rng.random((height // cell + 1, width // cell + 1), dtype=np.float32)
        image += np.kron(blocks, np.ones((cell, cell), np.float32))[:height, :width]
    image = (image + np.roll(image, 1, 0) + np.roll(image, 1, 1)) / 3.0
    image -= image.min()
    return (255.0 * image / image.max()).astype(np.uint8)


def self_test(device: str = "auto", shift: Tuple[int, int] = (17, 9)) -> bool:
    """Detect on an image and on a shifted copy and match the two: most
    matches must move by the shift."""
    frontend = Frontend({"device": device})
    height, width = 480, 640
    big = _test_image(height + 64, width + 64)
    dx, dy = shift
    image0 = np.ascontiguousarray(big[32:32 + height, 32:32 + width])
    image1 = np.ascontiguousarray(big[32 - dy:32 - dy + height, 32 - dx:32 - dx + width])

    t0 = time.perf_counter()
    k0, s0, d0 = frontend.detect(image0)
    k1, s1, d1 = frontend.detect(image1)
    t1 = time.perf_counter()
    i0, i1, scores = frontend.match(k0, d0, k1, d1, width, height)
    t2 = time.perf_counter()

    print(f"detections: {len(k0)} and {len(k1)}, descriptors {d0.shape[1]} values, "
          f"{1e3 * (t1 - t0) / 2:.0f} ms per image (first call, includes start-up)")
    print(f"matches: {len(i0)}, {1e3 * (t2 - t1):.0f} ms")
    if len(i0) < 50:
        print("FAILED: fewer than 50 matches")
        return False
    error = np.linalg.norm(k1[i1] - k0[i0] - np.array([dx, dy], np.float32), axis=1)
    good = float((error < 2.0).mean())
    print(f"matches within 2 px of the true shift ({dx}, {dy}): {100 * good:.1f} %, "
          f"median error {np.median(error):.2f} px")
    if d0.shape[1] != Frontend.descriptor_dim or good < 0.9:
        print("FAILED")
        return False
    print("airslam_kornia self test OK")
    return True


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="auto")
    sys.exit(0 if self_test(parser.parse_args().device) else 1)
