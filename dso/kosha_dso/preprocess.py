"""Image preprocessing. Produces the ``cam0_updated`` / ``cam1_updated`` images
that are fed to the detector:

    raw image ──> CLAHE ──> noise-adaptive bilateral filter ──> unsharp mask

  * CLAHE (contrast-limited adaptive histogram equalization) lifts local
    contrast in dark or washed-out regions, so the detector finds points there;
  * the bilateral filter removes the noise CLAHE amplifies while keeping edges;
    its strength follows the noise estimated after CLAHE;
  * the unsharp mask restores the edge contrast lost to motion blur and to the
    filter.

Sudden motion is detected on the raw image and the gyroscope, independent of
the three steps above.

The noise estimator here is a classical placeholder. To use a learned model,
pass ``noise_estimator`` (images ``(B,1,H,W)`` in [0,1] -> sigma ``(B,)`` in the
same intensity units) to :class:`ImagePreprocessor`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import cv2
import kornia
import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class PreprocessConfig:
    enable: bool = True  # master switch for the three steps below

    # CLAHE (OpenCV), applied to the 8-bit image.
    clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_grid: int = 8  # tiles per image side

    # Bilateral filter. It is skipped for images whose estimated noise sigma is
    # below `noise_sigma_min` (intensities are in [0, 1]).
    bilateral: bool = True
    noise_sigma_min: float = 0.006
    bilateral_kernel: int = 5
    sigma_color_gain: float = 2.0  # sigma_color = gain * estimated noise sigma
    sigma_color_max: float = 0.15
    sigma_space: float = 1.5

    # Unsharp mask: image + amount * (image - gaussian_blur(image)).
    unsharp: bool = True
    unsharp_amount: float = 0.5
    unsharp_sigma: float = 1.0
    unsharp_kernel: int = 5

    # Sudden motion: peak angular rate between two frames, or a large change of
    # the downsampled cam0 image.
    gyro_rate_thresh: float = 3.0  # rad/s (head-worn devices turn fast)
    frame_diff_thresh: float = 0.10  # mean absolute difference, [0, 1]
    frame_diff_size: int = 64


@dataclass
class PreprocessResult:
    images: List[torch.Tensor]  # per camera (1,1,H,W) filtered image, [0, 1]
    # noise estimated on the image the bilateral filter sees (after CLAHE)
    noise_sigma: List[float] = field(default_factory=list)
    filtered: List[bool] = field(default_factory=list)
    sudden_motion: bool = False
    peak_gyro_rate: float = 0.0
    frame_diff: float = 0.0


def estimate_noise_sigma(images: torch.Tensor) -> torch.Tensor:
    """Fast Gaussian noise estimate (Immerkaer, 1996) for images (B,1,H,W).

    Texture inflates the estimate, so treat it as an upper bound.
    """
    kernel = torch.tensor(
        [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]],
        device=images.device,
        dtype=images.dtype,
    ).view(1, 1, 3, 3)
    response = F.conv2d(images, kernel).abs().mean(dim=(1, 2, 3))
    return response * math.sqrt(math.pi / 2.0) / 6.0


def apply_clahe(image: torch.Tensor, clahe) -> torch.Tensor:
    """OpenCV CLAHE on a (1,1,H,W) image in [0,1]; returns the same layout."""
    a = (image[0, 0].clamp(0.0, 1.0) * 255.0).round().byte().cpu().numpy()
    a = clahe.apply(np.ascontiguousarray(a))
    t = torch.from_numpy(a).to(device=image.device, dtype=image.dtype) / 255.0
    return t[None, None]


def unsharp_mask(
    image: torch.Tensor, amount: float, sigma: float, kernel: int
) -> torch.Tensor:
    blurred = kornia.filters.gaussian_blur2d(image, (kernel, kernel), (sigma, sigma))
    return (image + amount * (image - blurred)).clamp(0.0, 1.0)


class ImagePreprocessor:
    def __init__(
        self,
        cfg: Optional[PreprocessConfig] = None,
        noise_estimator: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ):
        self.cfg = cfg or PreprocessConfig()
        self.noise_estimator = noise_estimator or estimate_noise_sigma
        self._prev_thumb: Optional[torch.Tensor] = None
        self._clahe = cv2.createCLAHE(
            clipLimit=float(self.cfg.clahe_clip_limit),
            tileGridSize=(int(self.cfg.clahe_grid), int(self.cfg.clahe_grid)),
        )

    @torch.inference_mode()
    def __call__(
        self, images: Sequence[torch.Tensor], gyro: Optional[np.ndarray] = None
    ) -> PreprocessResult:
        """images: one (1,1,H,W) tensor in [0,1] per camera (the cameras may
        have different resolutions); gyro: (N,3) samples since the last frame."""
        cfg = self.cfg
        images = list(images)
        result = PreprocessResult(images=images)

        # --- sudden motion ---------------------------------------------------
        if gyro is not None and len(gyro) > 0:
            result.peak_gyro_rate = float(np.linalg.norm(gyro, axis=1).max())

        thumb = F.interpolate(
            images[0],
            size=(cfg.frame_diff_size, cfg.frame_diff_size),
            mode="area",
        )
        if self._prev_thumb is not None:
            result.frame_diff = float((thumb - self._prev_thumb).abs().mean())
        self._prev_thumb = thumb

        result.sudden_motion = (
            result.peak_gyro_rate > cfg.gyro_rate_thresh
            or result.frame_diff > cfg.frame_diff_thresh
        )

        result.filtered = [False] * len(images)
        if not cfg.enable:
            result.noise_sigma = [
                float(self.noise_estimator(img).flatten()[0]) for img in images
            ]
            return result

        out = []
        for b, img in enumerate(images):
            # --- CLAHE -------------------------------------------------------
            if cfg.clahe:
                img = apply_clahe(img, self._clahe)

            # --- noise-adaptive bilateral filter -----------------------------
            s = float(self.noise_estimator(img).flatten()[0])
            result.noise_sigma.append(s)
            if cfg.bilateral and s >= cfg.noise_sigma_min:
                sigma_color = min(cfg.sigma_color_gain * s, cfg.sigma_color_max)
                img = kornia.filters.bilateral_blur(
                    img,
                    kernel_size=cfg.bilateral_kernel,
                    sigma_color=sigma_color,
                    sigma_space=(cfg.sigma_space, cfg.sigma_space),
                )
                result.filtered[b] = True
            img = img.clamp(0.0, 1.0)

            # --- unsharp mask ------------------------------------------------
            if cfg.unsharp and cfg.unsharp_amount > 0.0:
                img = unsharp_mask(
                    img, cfg.unsharp_amount, cfg.unsharp_sigma, cfg.unsharp_kernel
                )
            out.append(img)

        result.images = out
        return result
