"""Keypoint detectors with their LightGlue matchers, behind one interface.

    backend.detect(image)                 image (1,1,H,W) float in [0,1] on backend.device
        -> keypoints (N,2) pixels (x, y), descriptors (N,D), scores (N,)   torch tensors
    backend.match(k0, d0, k1, d1, size)   size: (width, height)
        -> index of the match in image 1 for every keypoint of image 0 (-1: none),
           confidence of that match                                        numpy arrays

``xfeat``   XFeat (Potje et al., CVPR 2024) with LighterGlue, the LightGlue
            trained for XFeat by its authors; both from
            github.com/verlab/accelerated_features through torch.hub.
``aliked``  ALIKED (Zhao et al., 2023) with LightGlue, both from the reference
            implementation github.com/cvg/LightGlue (package ``lightglue``).
``disk``    DISK with LightGlue through kornia: the first front end.
"""

from __future__ import annotations

import os
import sys
from typing import Tuple

import numpy as np
import torch

BACKENDS = ("xfeat", "aliked", "disk")


def load_pretrained(build):
    """Build a model with pretrained weights.

    Some official checkpoints (DISK) are stored in PyTorch's pre-1.6 format,
    which newer PyTorch refuses to read with ``weights_only=True``. If the
    normal load fails for that reason, retry with a full unpickle. The files
    come from the authors' own repositories.
    """
    try:
        return build()
    except Exception as first_error:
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


def _inside(k: torch.Tensor, w: int, h: int, border: int) -> torch.Tensor:
    return (
        (k[:, 0] >= border) & (k[:, 0] <= w - 1 - border)
        & (k[:, 1] >= border) & (k[:, 1] <= h - 1 - border)
    )


def _matches_to_numpy(out) -> Tuple[np.ndarray, np.ndarray]:
    m = out["matches0"][0].detach().cpu().numpy().astype(np.int64)
    if "matching_scores0" in out:
        s = out["matching_scores0"][0].detach().float().cpu().numpy().astype(np.float64)
    else:
        s = (m >= 0).astype(np.float64)
    return m, s


def _no_matches(n: int) -> Tuple[np.ndarray, np.ndarray]:
    return np.full(n, -1, dtype=np.int64), np.zeros(n, dtype=np.float64)


class _Backend:
    name = ""

    def __init__(self, device=None, max_detections: int = 1024, border: int = 4):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.max_detections = int(max_detections)
        self.border = int(border)

    def _size(self, size) -> torch.Tensor:
        return torch.tensor([[float(size[0]), float(size[1])]], device=self.device)


class XFeatBackend(_Backend):
    name = "XFeat + LighterGlue"
    REPO = "verlab/accelerated_features"

    def __init__(self, device=None, max_detections: int = 1024, border: int = 4,
                 detection_threshold: float = 0.05, min_conf: float = 0.1):
        super().__init__(device, max_detections, border)
        self.min_conf = float(min_conf)
        self.xfeat = torch.hub.load(
            self.REPO, "XFeat", pretrained=True, top_k=self.max_detections,
            detection_threshold=detection_threshold, trust_repo=True)
        # XFeat chooses its own device (CUDA when available)
        self.device = torch.device(self.xfeat.dev)
        # LighterGlue lives in the same repository (modules/lighterglue.py);
        # torch.hub takes the repository off sys.path again after loading.
        repo_dir = os.path.join(torch.hub.get_dir(), self.REPO.replace("/", "_") + "_main")
        if os.path.isdir(repo_dir) and repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)
        from modules.lighterglue import LighterGlue

        self.matcher = load_pretrained(LighterGlue)

    @torch.inference_mode()
    def detect(self, image: torch.Tensor):
        h, w = image.shape[-2:]
        out = self.xfeat.detectAndCompute(image.to(self.device), top_k=self.max_detections)[0]
        k = out["keypoints"].float()
        keep = _inside(k, w, h, self.border)
        return k[keep], out["descriptors"].float()[keep], out["scores"].float()[keep]

    @torch.inference_mode()
    def match(self, k0, d0, k1, d1, size):
        if k0.shape[0] == 0 or k1.shape[0] == 0:
            return _no_matches(k0.shape[0])
        s = self._size(size)
        out = self.matcher(
            {"keypoints0": k0[None], "keypoints1": k1[None],
             "descriptors0": d0[None], "descriptors1": d1[None],
             "image_size0": s, "image_size1": s},
            min_conf=self.min_conf)
        return _matches_to_numpy(out)


class AlikedBackend(_Backend):
    name = "ALIKED + LightGlue"

    def __init__(self, device=None, max_detections: int = 1024, border: int = 4,
                 model_name: str = "aliked-n16", filter_threshold: float = 0.1,
                 depth_confidence: float = 0.95, width_confidence: float = 0.99):
        super().__init__(device, max_detections, border)
        try:
            from lightglue import ALIKED, LightGlue
        except ImportError as exc:
            raise ImportError(
                "ALIKED + LightGlue needs the 'lightglue' package: "
                "pip install git+https://github.com/cvg/LightGlue.git") from exc
        self.extractor = load_pretrained(
            lambda: ALIKED(model_name=model_name, max_num_keypoints=self.max_detections)
        ).eval().to(self.device)
        self.matcher = load_pretrained(
            lambda: LightGlue(features="aliked", filter_threshold=filter_threshold,
                              depth_confidence=depth_confidence,
                              width_confidence=width_confidence)
        ).eval().to(self.device)

    @torch.inference_mode()
    def detect(self, image: torch.Tensor):
        h, w = image.shape[-2:]
        # resize=None: the images are used at their own resolution
        feats = self.extractor.extract(image.to(self.device)[0], resize=None)
        k = feats["keypoints"][0].float()
        keep = _inside(k, w, h, self.border)
        return (k[keep], feats["descriptors"][0].float()[keep],
                feats["keypoint_scores"][0].float()[keep])

    @torch.inference_mode()
    def match(self, k0, d0, k1, d1, size):
        if k0.shape[0] == 0 or k1.shape[0] == 0:
            return _no_matches(k0.shape[0])
        s = self._size(size)
        out = self.matcher(
            {"image0": {"keypoints": k0[None], "descriptors": d0[None], "image_size": s},
             "image1": {"keypoints": k1[None], "descriptors": d1[None], "image_size": s}})
        return _matches_to_numpy(out)


class DiskBackend(_Backend):
    name = "DISK + LightGlue"

    def __init__(self, device=None, max_detections: int = 1024, border: int = 4,
                 weights: str = "depth", detection_window: int = 5, amp: bool = True,
                 filter_threshold: float = 0.1, depth_confidence: float = 0.95,
                 width_confidence: float = 0.99):
        super().__init__(device, max_detections, border)
        import kornia.feature as KF

        self.detection_window = int(detection_window)
        self.amp = bool(amp)
        self.disk = load_pretrained(lambda: KF.DISK.from_pretrained(weights)).to(self.device).eval()
        self.matcher = load_pretrained(
            lambda: KF.LightGlue("disk", filter_threshold=filter_threshold,
                                 depth_confidence=depth_confidence,
                                 width_confidence=width_confidence)
        ).to(self.device).eval()

    @torch.inference_mode()
    def detect(self, image: torch.Tensor):
        h, w = image.shape[-2:]
        rgb = image.to(self.device).repeat(1, 3, 1, 1)
        use_amp = self.amp and self.device.type == "cuda"
        with torch.autocast(device_type=self.device.type, enabled=use_amp):
            f = self.disk(rgb, n=self.max_detections, window_size=self.detection_window,
                          score_threshold=0.0, pad_if_not_divisible=True)[0]
        k = f.keypoints.float()
        keep = _inside(k, w, h, self.border)
        return k[keep], f.descriptors.float()[keep], f.detection_scores.float()[keep]

    @torch.inference_mode()
    def match(self, k0, d0, k1, d1, size):
        if k0.shape[0] == 0 or k1.shape[0] == 0:
            return _no_matches(k0.shape[0])
        s = self._size(size)
        out = self.matcher(
            {"image0": {"keypoints": k0[None], "descriptors": d0[None], "image_size": s},
             "image1": {"keypoints": k1[None], "descriptors": d1[None], "image_size": s}})
        return _matches_to_numpy(out)


def make_backend(name: str, device=None, max_detections: int = 1024):
    if name == "xfeat":
        return XFeatBackend(device, max_detections)
    if name == "aliked":
        return AlikedBackend(device, max_detections)
    if name == "disk":
        return DiskBackend(device, max_detections)
    raise ValueError(f"unknown detector {name!r}; known: {BACKENDS}")
