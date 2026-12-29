"""Image preprocessing of the first Basalt-VIO-Kosha front end: a
noise-adaptive bilateral filter and a sudden-motion flag.

  * The bilateral filter removes sensor noise while keeping edges. Its
    strength follows the estimated noise; clean images are passed on as they
    are.
  * Sudden motion (a peak of the angular rate between two frames, or a large
    change of the downsampled image) relaxes the MAGSAC++ threshold of that
    frame: blurred keypoints are less exact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import kornia
import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class PreprocessConfig:
    enable: bool = True  # bilateral filter on / off

    # The filter is skipped for images whose estimated noise sigma is below
    # `noise_sigma_min` (intensities are in [0, 1]).
    noise_sigma_min: float = 0.006
    bilateral_kernel: int = 5
    sigma_color_gain: float = 2.0  # sigma_color = gain * estimated noise sigma
    sigma_color_max: float = 0.15
    sigma_space: float = 1.5

    # Sudden motion: peak angular rate between two frames, or a large change of
    # the downsampled image.
    gyro_rate_thresh: float = 3.0  # rad/s (head-worn devices turn fast)
    frame_diff_thresh: float = 0.10  # mean absolute difference, [0, 1]
    frame_diff_size: int = 64


@dataclass
class PreprocessResult:
    image: torch.Tensor  # (1,1,H,W) image for the detector, [0, 1]
    noise_sigma: float = 0.0
    filtered: bool = False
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


class ImagePreprocessor:
    def __init__(self, cfg: Optional[PreprocessConfig] = None):
        self.cfg = cfg or PreprocessConfig()
        self._prev_thumb: Optional[torch.Tensor] = None

    @torch.inference_mode()
    def __call__(self, image: torch.Tensor, gyro: Optional[np.ndarray] = None) -> PreprocessResult:
        """image: (1,1,H,W) in [0,1]; gyro: (N,3) samples since the last frame."""
        cfg = self.cfg
        result = PreprocessResult(image=image)

        # --- sudden motion ---------------------------------------------------
        if gyro is not None and len(gyro) > 0:
            result.peak_gyro_rate = float(np.linalg.norm(gyro, axis=1).max())
        thumb = F.interpolate(
            image, size=(cfg.frame_diff_size, cfg.frame_diff_size), mode="area"
        )
        if self._prev_thumb is not None:
            result.frame_diff = float((thumb - self._prev_thumb).abs().mean())
        self._prev_thumb = thumb
        result.sudden_motion = (
            result.peak_gyro_rate > cfg.gyro_rate_thresh
            or result.frame_diff > cfg.frame_diff_thresh
        )

        # --- noise-adaptive bilateral filter -------------------------------
        result.noise_sigma = float(estimate_noise_sigma(image).flatten()[0])
        if cfg.enable and result.noise_sigma >= cfg.noise_sigma_min:
            sigma_color = min(cfg.sigma_color_gain * result.noise_sigma, cfg.sigma_color_max)
            result.image = kornia.filters.bilateral_blur(
                image,
                kernel_size=cfg.bilateral_kernel,
                sigma_color=sigma_color,
                sigma_space=(cfg.sigma_space, cfg.sigma_space),
            ).clamp(0.0, 1.0)
            result.filtered = True
        return result
