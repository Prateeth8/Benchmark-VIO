"""Efficient LoFTR (Wang et al., CVPR 2024), the detector-free semi-dense
matcher, through its port in Hugging Face transformers
(``zju-community/efficientloftr``, Apache-2.0). This is kosha_vio/eloftr.py
of Basalt-VIO-Kosha, unchanged apart from this sentence and two messages: the
way Efficient LoFTR is used there, and the default here (eloftr.py).

Two properties of that port were measured on image pairs with a known
transformation (transformers 4.57.6) and decide how it is used here:

1. ``post_process_keypoint_matching`` of the image processor pairs the two
   keypoint lists by position, which is only right when the matches keep
   their raster order (it gave a median error of 207 px for a rotated and
   scaled pair). The pairing used here comes from the match indices:
   ``matches[1][i] = j`` says that coarse cell i of image 0 matches coarse
   cell j of image 1.
2. The fine (sub-pixel) stage of the port returns a constant offset: the
   matches are exact on the coarse grid of 8 px and no better (median error
   3.2 px against 3.2 px for the cell positions alone). The matches are
   therefore taken on the coarse grid, and the front end refines the track
   positions itself with optical flow started from them.

Because both may change with the transformers version, ``self_test`` measures
them again at start-up on a shifted copy of a real frame and selects what is
used: the fine positions if they are accurate, otherwise the coarse grid. It
stops the run if neither is right, before any frame is processed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

MODEL_ID = "zju-community/efficientloftr"
COARSE_STRIDE = 8


@dataclass
class Matches:
    p0: np.ndarray  # (M,2) float64 pixels in image 0
    p1: np.ndarray  # (M,2) float64 pixels in image 1
    score: np.ndarray  # (M,) confidence of the coarse match


def _empty() -> Matches:
    z = np.zeros((0, 2), dtype=np.float64)
    return Matches(z, z.copy(), np.zeros(0, dtype=np.float64))


class SemiDenseMatcher:
    def __init__(
        self,
        device=None,
        model_id: str = MODEL_ID,
        amp: bool = True,
        positions: str = "auto",
        border: int = 4,
    ):
        """positions: "coarse" (cells of 8 px), "fine" (the model's refined
        positions) or "auto" (decided by self_test)."""
        try:
            from transformers import EfficientLoFTRForKeypointMatching
        except ImportError as exc:
            raise ImportError(
                "Efficient LoFTR needs transformers >= 4.54 "
                "(python -m pip install -r requirements.txt)"
            ) from exc
        if positions not in ("auto", "coarse", "fine"):
            raise ValueError(f"unknown position mode {positions!r}")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = EfficientLoFTRForKeypointMatching.from_pretrained(model_id)
        self.model = self.model.to(self.device).eval()
        self.amp = bool(amp) and self.device.type == "cuda"
        self.positions = positions
        self.border = int(border)
        self.self_test_report: Optional[dict] = None

    # ------------------------------------------------------------ forward --

    @staticmethod
    def _pad_size(sizes: Sequence[Tuple[int, int]]) -> Tuple[int, int]:
        """Common (H, W) for a batch: the largest image, rounded up to a
        multiple of 32 (the network halves the resolution five times)."""
        h = max(s[0] for s in sizes)
        w = max(s[1] for s in sizes)
        return (h + 31) // 32 * 32, (w + 31) // 32 * 32

    def _batch(self, pairs) -> Tuple[torch.Tensor, List[Tuple[Tuple[int, int], Tuple[int, int]]]]:
        sizes = [(tuple(a.shape[-2:]), tuple(b.shape[-2:])) for a, b in pairs]
        H, W = self._pad_size([s for pair in sizes for s in pair])
        batch = torch.zeros((len(pairs), 2, 1, H, W), dtype=torch.float32, device=self.device)
        for n, pair in enumerate(pairs):
            for c, img in enumerate(pair):
                img = img.to(self.device, dtype=torch.float32).reshape(img.shape[-2], img.shape[-1])
                batch[n, c, 0, : img.shape[0], : img.shape[1]] = img
        return batch, sizes

    @torch.inference_mode()
    def match(self, pairs, positions: Optional[str] = None) -> List[Matches]:
        """pairs: list of (image0, image1), each a (1,1,H,W) or (H,W) tensor
        in [0,1]. The images of a pair may differ in size. Returns one Matches
        per pair, in the pixels of the given images."""
        mode = positions or self.positions
        if mode == "auto":
            mode = "coarse"
        if len(pairs) == 0:
            return []
        batch, sizes = self._batch(pairs)
        H, W = batch.shape[-2:]
        try:
            with torch.autocast(device_type=self.device.type, enabled=self.amp):
                out = self.model(pixel_values=batch)
        except RuntimeError as exc:
            if not self.amp or "out of memory" in str(exc).lower():
                raise
            # an operation of this transformers version does not run in half
            # precision: continue in full precision
            print(f"note: Efficient LoFTR failed in mixed precision ({str(exc).splitlines()[0]}); "
                  "using full precision")
            self.amp = False
            out = self.model(pixel_values=batch)
        matches = out.matches  # (B, 2, N)
        scores = out.matching_scores.float()
        wc = W // COARSE_STRIDE

        results = []
        for n in range(len(pairs)):
            j_of_i = matches[n, 1]
            i = torch.nonzero(j_of_i >= 0, as_tuple=False).flatten()
            if i.numel() == 0:
                results.append(_empty())
                continue
            j = j_of_i[i]
            if mode == "fine":
                # keypoints[0] is listed per cell of image 1, keypoints[1] per
                # cell of image 0; normalized by the padded size
                size = torch.tensor([W, H], device=self.device, dtype=torch.float32)
                p0 = out.keypoints[n, 0, j].float() * size
                p1 = out.keypoints[n, 1, i].float() * size
            else:
                p0 = torch.stack([i % wc, torch.div(i, wc, rounding_mode="floor")], dim=-1).float() * COARSE_STRIDE
                p1 = torch.stack([j % wc, torch.div(j, wc, rounding_mode="floor")], dim=-1).float() * COARSE_STRIDE
            s = scores[n, 1, i]
            (h0, w0), (h1, w1) = sizes[n]
            b = self.border
            keep = (
                (p0[:, 0] >= b) & (p0[:, 0] <= w0 - 1 - b) & (p0[:, 1] >= b) & (p0[:, 1] <= h0 - 1 - b)
                & (p1[:, 0] >= b) & (p1[:, 0] <= w1 - 1 - b) & (p1[:, 1] >= b) & (p1[:, 1] <= h1 - 1 - b)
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
        of pixels and measure the error of the coarse and of the fine
        positions. The shift is not a multiple of the coarse stride, so
        positions that are only coarse are off by 4.2 px.

        Sets self.positions when it is "auto" and returns the measurements.
        Raises RuntimeError when the matches are wrong altogether."""
        img = image.to(self.device, dtype=torch.float32)
        img = img.reshape(img.shape[-2], img.shape[-1])
        sx, sy = shift
        h, w = img.shape[0] - sy, img.shape[1] - sx
        a = img[sy: sy + h, sx: sx + w]  # a point of b at (x, y) is in a at (x - sx, y - sy)
        b = img[:h, :w]
        truth = np.array([sx, sy], dtype=np.float64)

        def measure():
            rep = {}
            for mode in ("coarse", "fine"):
                m = self.match([(a, b)], positions=mode)[0]
                err = np.linalg.norm(m.p1 - m.p0 - truth, axis=1)
                rep[mode] = {
                    "matches": int(len(err)),
                    "median_px": float(np.median(err)) if len(err) else float("nan"),
                    "p90_px": float(np.percentile(err, 90)) if len(err) else float("nan"),
                }
            return rep

        report = measure()
        report["amp"] = self.amp
        # nearest grid displacement to the shift, the best a coarse match can do
        coarse_limit = float(np.linalg.norm(np.round(truth / COARSE_STRIDE) * COARSE_STRIDE - truth))
        coarse_ok = report["coarse"]["matches"] >= 100 and report["coarse"]["median_px"] <= coarse_limit + 2.0
        if not coarse_ok and self.amp:
            # mixed precision is the first suspect: repeat in full precision
            self.amp = False
            retry = measure()
            retry["amp"] = False
            retry["note"] = "mixed precision gave wrong matches; switched to full precision"
            report = retry
            coarse_ok = report["coarse"]["matches"] >= 100 and report["coarse"]["median_px"] <= coarse_limit + 2.0
        fine_ok = report["fine"]["matches"] >= 100 and report["fine"]["median_px"] <= 1.0

        if report["coarse"]["matches"] < 100:
            # nothing to measure on (a blank first frame): keep the mode that
            # was measured for transformers 4.57.6
            report["selected"] = "coarse" if self.positions == "auto" else self.positions
            report["note"] = "too few matches on the test frame; positions not measured"
        elif not coarse_ok:
            raise RuntimeError(
                "Efficient LoFTR self test failed: a frame matched against a copy shifted by "
                f"{shift} px gives a median error of {report['coarse']['median_px']:.1f} px "
                f"({report['coarse']['matches']} matches; at most {coarse_limit + 2.0:.1f} px expected). "
                "The match indices of this transformers version are not what kosha_openvio/eloftr_hf.py "
                "assumes. Pin transformers==4.57.6, or run with --eloftr-backend repo."
            )
        else:
            report["selected"] = ("fine" if fine_ok else "coarse") if self.positions == "auto" else self.positions
        if self.positions == "auto":
            self.positions = report["selected"]
        self.self_test_report = report
        return report

    def describe(self) -> str:
        r = self.self_test_report
        if r is None:
            return f"Efficient LoFTR ({self.positions} positions)"
        text = (
            f"Efficient LoFTR, {r['selected']} positions "
            f"(self test: coarse {r['coarse']['median_px']:.2f} px, fine {r['fine']['median_px']:.2f} px "
            f"median error on {r['coarse']['matches']} matches"
            f"{', mixed precision' if r.get('amp') else ''})"
        )
        if r.get("note"):
            text += f" [{r['note']}]"
        return text


def resize_to(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Bilinear resize of a (1,1,H,W) image (used for loop candidates)."""
    return F.interpolate(image, size=(height, width), mode="bilinear", align_corners=False)
