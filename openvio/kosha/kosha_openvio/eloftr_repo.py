"""Efficient LoFTR (Wang et al., CVPR 2024), the detector-free semi-dense
matcher, through the authors' repository (https://github.com/zju3dv/EfficientLoFTR)
and their checkpoint ``eloftr_outdoor.ckpt``, used as their README shows:

    from src.loftr import LoFTR, full_default_cfg, reparameter
    matcher = LoFTR(config=deepcopy(full_default_cfg))
    matcher.load_state_dict(torch.load("weights/eloftr_outdoor.ckpt")['state_dict'])
    matcher = reparameter(matcher)
    matcher(batch)  ->  batch['mkpts0_f'], batch['mkpts1_f'], batch['mconf']

scripts/get_weights.sh clones the repository into third_party/EfficientLoFTR
and fetches the checkpoint ($ELOFTR_REPO, $ELOFTR_WEIGHTS override the paths).

This is the optional backend (--eloftr-backend repo); the default is the
Hugging Face port, as in Basalt-VIO-Kosha (eloftr_hf.py). The class has the
same interface, so frontend_loftr.py is the same code for both. The
repository returns its fine (sub-pixel) positions; ``self_test`` measures
their error at start-up on a shifted copy of a real frame and stops the run
if the matches are wrong, before any frame is processed.
"""

from __future__ import annotations

import os
import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

KOSHA = Path(__file__).resolve().parent.parent


def repo_path() -> Path:
    return Path(os.environ.get("ELOFTR_REPO", KOSHA / "third_party" / "EfficientLoFTR"))


def weights_path() -> Path:
    return Path(os.environ.get("ELOFTR_WEIGHTS", repo_path() / "weights" / "eloftr_outdoor.ckpt"))


def _compatibility() -> None:
    """The repository was written for kornia 0.4 and imports training helpers
    with its model. Three things it needs are provided here when the installed
    libraries no longer have them, so that the repository itself stays
    untouched:

      kornia.utils.grid.create_meshgrid   moved in later kornia versions
      kornia.geometry.subpix.dsnt         (spatial_expectation2d) likewise
      src.utils.misc.detect_NaN           the module also imports PyTorch
                                          Lightning and other training-only
                                          packages; detect_NaN is a debug print
    """
    import importlib
    import types

    try:
        importlib.import_module("kornia.utils.grid")
    except ImportError:
        create_meshgrid = None
        for name in ("kornia.utils", "kornia.geometry.grid", "kornia.geometry"):
            try:
                create_meshgrid = getattr(importlib.import_module(name), "create_meshgrid")
                break
            except (ImportError, AttributeError):
                continue
        if create_meshgrid is None:
            def create_meshgrid(height, width, normalized_coordinates=True, device=None, dtype=None):
                """Pixel grid (1, H, W, 2) with (x, y) in the last dimension (kornia's function)."""
                xs = torch.linspace(0, width - 1, width, device=device, dtype=dtype)
                ys = torch.linspace(0, height - 1, height, device=device, dtype=dtype)
                if normalized_coordinates:
                    xs = (xs / (width - 1) - 0.5) * 2
                    ys = (ys / (height - 1) - 0.5) * 2
                grid = torch.stack(torch.meshgrid([xs, ys], indexing="ij"), dim=-1)  # W x H x 2
                return grid.permute(1, 0, 2).unsqueeze(0)
        module = types.ModuleType("kornia.utils.grid")
        module.create_meshgrid = create_meshgrid
        sys.modules["kornia.utils.grid"] = module

    try:
        importlib.import_module("kornia.geometry.subpix.dsnt")
    except ImportError:
        subpix = importlib.import_module("kornia.geometry.subpix")
        module = types.ModuleType("kornia.geometry.subpix.dsnt")
        module.spatial_expectation2d = subpix.spatial_expectation2d
        sys.modules["kornia.geometry.subpix.dsnt"] = module
        subpix.dsnt = module

    try:
        importlib.import_module("src.utils.misc")
    except Exception:  # pytorch_lightning, joblib, ... of the training code are not installed
        module = types.ModuleType("src.utils.misc")
        module.detect_NaN = lambda *args, **kwargs: None
        sys.modules["src.utils.misc"] = module


def _load_state_dict(path) -> dict:
    """state_dict of the authors' checkpoint. It is a PyTorch Lightning
    checkpoint: besides the tensors it pickles objects of pytorch_lightning,
    which is not installed here. Classes that cannot be imported are replaced
    by empty stand-ins while reading; the weights are plain tensors."""
    import pickle
    import types

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            try:
                return super().find_class(module, name)
            except (ImportError, AttributeError):
                return type(name, (dict,), {"__module__": module})

    tolerant = types.ModuleType("tolerant_pickle")
    tolerant.__dict__.update({k: v for k, v in vars(pickle).items() if not k.startswith("__")})
    tolerant.Unpickler = Unpickler
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False, pickle_module=tolerant)
    return checkpoint["state_dict"]


@dataclass
class Matches:
    p0: np.ndarray  # (M,2) float64 pixels in image 0
    p1: np.ndarray  # (M,2) float64 pixels in image 1
    score: np.ndarray  # (M,) confidence


def _empty() -> Matches:
    z = np.zeros((0, 2), dtype=np.float64)
    return Matches(z, z.copy(), np.zeros(0, dtype=np.float64))


class SemiDenseMatcher:
    def __init__(self, device=None, amp: bool = False, positions: str = "fine", border: int = 4,
                 model_type: str = "full"):
        """amp: the repository's mixed-precision mode ("mp"). positions is
        accepted for compatibility; the repository gives fine positions."""
        repo, weights = repo_path(), weights_path()
        if not (repo / "src" / "loftr").is_dir():
            raise FileNotFoundError(
                f"the Efficient LoFTR repository was not found at {repo}\n"
                "Fetch it with:  bash scripts/get_weights.sh")
        if not weights.is_file():
            raise FileNotFoundError(
                f"the Efficient LoFTR checkpoint was not found at {weights}\n"
                "Fetch it with:  bash scripts/get_weights.sh")
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.amp = bool(amp) and self.device.type == "cuda"
        self.model_type = model_type
        self.positions = "fine"
        self.border = int(border)
        self.self_test_report: Optional[dict] = None
        self._weights = weights
        self.model = self._build()

    def _build(self):
        _compatibility()
        from src.loftr import LoFTR, full_default_cfg, opt_default_cfg, reparameter

        cfg = deepcopy(full_default_cfg if self.model_type == "full" else opt_default_cfg)
        if self.amp:
            cfg["mp"] = True
        model = LoFTR(config=cfg)
        model.load_state_dict(_load_state_dict(self._weights))
        model = reparameter(model)  # the README: essential for good performance
        return model.eval().to(self.device)

    # ------------------------------------------------------------ forward --

    def _forward(self, img0: torch.Tensor, img1: torch.Tensor) -> dict:
        batch = {"image0": img0, "image1": img1}
        if self.amp:
            with torch.autocast(enabled=True, device_type="cuda"):
                self.model(batch)
        else:
            self.model(batch)
        return batch

    @torch.inference_mode()
    def match(self, pairs, positions: Optional[str] = None) -> List[Matches]:
        """pairs: list of (image0, image1), each a (1,1,H,W) or (H,W) tensor
        in [0,1]. Returns one Matches per pair, in the pixels of the given
        images. Both images are padded (bottom, right) to one size that is a
        multiple of 32, so pixel coordinates do not change."""
        results = []
        for a, b in pairs:
            a = a.to(self.device, dtype=torch.float32).reshape(a.shape[-2], a.shape[-1])
            b = b.to(self.device, dtype=torch.float32).reshape(b.shape[-2], b.shape[-1])
            H = (max(a.shape[0], b.shape[0]) + 31) // 32 * 32
            W = (max(a.shape[1], b.shape[1]) + 31) // 32 * 32
            img0 = F.pad(a, (0, W - a.shape[1], 0, H - a.shape[0]))[None, None]
            img1 = F.pad(b, (0, W - b.shape[1], 0, H - b.shape[0]))[None, None]
            try:
                out = self._forward(img0, img1)
            except RuntimeError as exc:
                if not self.amp or "out of memory" in str(exc).lower():
                    raise
                print(f"note: Efficient LoFTR failed in mixed precision ({str(exc).splitlines()[0]}); "
                      "using full precision")
                self.amp = False
                self.model = self._build()
                out = self._forward(img0, img1)
            p0 = out["mkpts0_f"].float()
            p1 = out["mkpts1_f"].float()
            s = out["mconf"].float()
            if p0.numel() == 0:
                results.append(_empty())
                continue
            bd = self.border
            keep = (
                (p0[:, 0] >= bd) & (p0[:, 0] <= a.shape[1] - 1 - bd)
                & (p0[:, 1] >= bd) & (p0[:, 1] <= a.shape[0] - 1 - bd)
                & (p1[:, 0] >= bd) & (p1[:, 0] <= b.shape[1] - 1 - bd)
                & (p1[:, 1] >= bd) & (p1[:, 1] <= b.shape[0] - 1 - bd)
            )
            results.append(Matches(
                p0[keep].cpu().numpy().astype(np.float64),
                p1[keep].cpu().numpy().astype(np.float64),
                s[keep].cpu().numpy().astype(np.float64),
            ))
        return results

    # ---------------------------------------------------------- self test --

    def self_test(self, image: torch.Tensor, shift: Tuple[int, int] = (21, 11)) -> dict:
        """Match a frame against a copy of itself shifted by a known number
        of pixels and measure the error of the matches. Raises RuntimeError
        when they are wrong altogether (median error above 3 px)."""
        img = image.to(self.device, dtype=torch.float32)
        img = img.reshape(img.shape[-2], img.shape[-1])
        sx, sy = shift
        h, w = img.shape[0] - sy, img.shape[1] - sx
        a = img[sy: sy + h, sx: sx + w]  # a point of b at (x, y) is in a at (x - sx, y - sy)
        b = img[:h, :w]
        truth = np.array([sx, sy], dtype=np.float64)
        m = self.match([(a, b)])[0]
        err = np.linalg.norm(m.p1 - m.p0 - truth, axis=1)
        report = {
            "matches": int(len(err)),
            "median_px": float(np.median(err)) if len(err) else float("nan"),
            "p90_px": float(np.percentile(err, 90)) if len(err) else float("nan"),
            "amp": self.amp,
        }
        if report["matches"] < 100:
            report["note"] = "too few matches on the test frame; positions not measured"
        elif report["median_px"] > 3.0:
            raise RuntimeError(
                "Efficient LoFTR self test failed: a frame matched against a copy shifted by "
                f"{shift} px gives a median error of {report['median_px']:.1f} px "
                f"({report['matches']} matches). Check the checkpoint {self._weights} and the "
                f"repository {repo_path()}.")
        self.self_test_report = report
        return report

    def describe(self) -> str:
        r = self.self_test_report
        text = f"Efficient LoFTR ({self.model_type} model, authors' repository)"
        if r is not None:
            text += (f", self test: {r['median_px']:.2f} px median, {r['p90_px']:.2f} px 90 % error on "
                     f"{r['matches']} matches{', mixed precision' if r.get('amp') else ''}")
            if r.get("note"):
                text += f" [{r['note']}]"
        return text


def resize_to(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Bilinear resize of a (1,1,H,W) image."""
    return F.interpolate(image, size=(height, width), mode="bilinear", align_corners=False)
