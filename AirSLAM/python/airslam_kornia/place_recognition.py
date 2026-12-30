"""Visual place recognition with MixVPR: one global descriptor per image.

MixVPR (Ali-bey et al., WACV 2023, https://github.com/amaralibey/MixVPR)
takes the feature map of a ResNet-50 cut after its third stage and mixes it
with a stack of MLPs into a single L2-normalized vector. Two images of the
same place have a high cosine similarity (dot product of the descriptors).

The network is written out here with the layer names of the published
checkpoint, so the weights load without torchvision or pytorch-lightning.
The weights are not part of this repository; they are downloaded from the
authors' link on first use (see :func:`ensure_weights`).

Check the download and the model on their own (no data needed):

    python -m airslam_kornia.place_recognition
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ResNet-50 + MixVPR, 4096-d descriptor, trained on GSV-Cities (authors' link).
MIXVPR_FILE_ID = "1vuz3PvnR7vxnDDLQrdHJaOA04SQrtk5L"
MIXVPR_URLS = (
    "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t",
    "https://drive.google.com/uc?export=download&confirm=t&id={id}",
)
MIXVPR_PAGE = f"https://drive.google.com/file/d/{MIXVPR_FILE_ID}/view"
MIXVPR_SHA256 = "97528606773e9920e93ca4d211daeabf1c7312480f38b45379ee5551a1b4dd24"
MIXVPR_MIN_BYTES = 30_000_000  # the checkpoint is far larger than an error page

DEFAULT_WEIGHTS = Path(__file__).resolve().parent.parent / "weights" / "mixvpr_resnet50_4096.ckpt"

IMAGE_SIZE = 320  # the published models expect 320 x 320 inputs
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


# ------------------------------------------------------------------ network --


class _Bottleneck(nn.Module):
    """ResNet bottleneck block (stride on the 3x3 convolution)."""

    def __init__(self, inplanes: int, planes: int, stride: int, downsample: bool):
        super().__init__()
        out = planes * 4
        self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, out, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if downsample:
            self.downsample = nn.Sequential(
                nn.Conv2d(inplanes, out, 1, stride, bias=False),
                nn.BatchNorm2d(out),
            )

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.relu(self.bn2(self.conv2(y)))
        y = self.bn3(self.conv3(y))
        return self.relu(y + identity)


def _stage(inplanes: int, planes: int, blocks: int, stride: int) -> nn.Sequential:
    layers = [_Bottleneck(inplanes, planes, stride, downsample=True)]
    layers += [_Bottleneck(planes * 4, planes, 1, downsample=False) for _ in range(1, blocks)]
    return nn.Sequential(*layers)


class _ResNet50Trunk(nn.Module):
    """ResNet-50 up to and including its third stage: (B,3,H,W) ->
    (B,1024,H/16,W/16)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = _stage(64, 64, 3, 1)
        self.layer2 = _stage(256, 128, 4, 2)
        self.layer3 = _stage(512, 256, 6, 2)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        return self.layer3(self.layer2(self.layer1(x)))


class _Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _ResNet50Trunk()

    def forward(self, x):
        return self.model(x)


class _FeatureMixer(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.mix = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, dim)
        )

    def forward(self, x):
        return x + self.mix(x)


class _Aggregator(nn.Module):
    def __init__(self, in_channels, hw, out_channels, out_rows, mix_depth, hidden):
        super().__init__()
        self.mix = nn.Sequential(*[_FeatureMixer(hw, hidden) for _ in range(mix_depth)])
        self.channel_proj = nn.Linear(in_channels, out_channels)
        self.row_proj = nn.Linear(hw, out_rows)

    def forward(self, x):
        x = self.mix(x.flatten(2))  # (B, C, H*W)
        x = self.channel_proj(x.permute(0, 2, 1)).permute(0, 2, 1)
        x = self.row_proj(x)
        return F.normalize(x.flatten(1), p=2, dim=-1)


class MixVPRNet(nn.Module):
    """(B,3,320,320) ImageNet-normalized image -> (B,D) unit descriptor."""

    def __init__(self, out_channels=1024, out_rows=4, mix_depth=4, hw=400, hidden=400):
        super().__init__()
        self.backbone = _Backbone()
        self.aggregator = _Aggregator(1024, hw, out_channels, out_rows, mix_depth, hidden)
        self.descriptor_dim = out_channels * out_rows

    def forward(self, x):
        return self.aggregator(self.backbone(x))


# ------------------------------------------------------------------ weights --


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _looks_like_checkpoint(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < MIXVPR_MIN_BYTES:
        return False
    with open(path, "rb") as f:
        return f.read(2) == b"PK"  # PyTorch checkpoints are zip archives


def _download(url: str, part: Path, attempts: int = 6, timeout: float = 60.0) -> None:
    """Download to `part`, resuming after a stalled or dropped connection."""
    last_error: Optional[Exception] = None
    for attempt in range(attempts):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                resumed = have > 0 and r.status == 206
                if "text/html" in (r.headers.get("Content-Type") or ""):
                    raise RuntimeError("the server returned a web page, not the file")
                with open(part, "ab" if resumed else "wb") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                total = r.headers.get("Content-Length")
                got = part.stat().st_size - (have if resumed else 0)
                if total is None or got >= int(total):
                    return
                last_error = RuntimeError(f"connection closed after {got} of {total} bytes")
        except Exception as exc:  # timeout, reset, HTTP error: try again
            last_error = exc
            # 416 = nothing left to fetch: the file was already complete
            if getattr(exc, "code", None) == 416:
                return
        print(f"  download attempt {attempt + 1}/{attempts} incomplete: {last_error}")
        time.sleep(2.0)
    raise RuntimeError(str(last_error))


def ensure_weights(path: Optional[str] = None) -> Path:
    """Return the path of the MixVPR checkpoint, downloading it if missing."""
    path = Path(path) if path else DEFAULT_WEIGHTS
    if _looks_like_checkpoint(path):
        return path
    if path.exists():
        print(f"{path} is not a complete checkpoint; downloading it again")
        path.unlink()

    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    errors = []
    for template in MIXVPR_URLS:
        url = template.format(id=MIXVPR_FILE_ID)
        print(f"downloading MixVPR weights -> {path}")
        try:
            _download(url, part)
            if not _looks_like_checkpoint(part):
                raise RuntimeError(
                    f"got {part.stat().st_size if part.exists() else 0} bytes "
                    "that are not a PyTorch checkpoint"
                )
            os.replace(part, path)
            break
        except Exception as exc:
            errors.append(f"{url}: {exc}")
            if part.exists():
                part.unlink()
    else:
        raise RuntimeError(
            "could not download the MixVPR weights:\n  " + "\n  ".join(errors)
            + f"\nDownload the file by hand from {MIXVPR_PAGE}\nand save it as {path}"
            " (or set frontend.vpr_weights in the config). To run without place"
            " recognition set frontend.vpr to 0."
        )

    digest = _sha256(path)
    if MIXVPR_SHA256 and digest != MIXVPR_SHA256:
        print(f"note: MixVPR checkpoint sha256 {digest} differs from the one this "
              "code was checked against; it is read as plain tensors only")
    return path


def load_mixvpr(weights: Optional[str] = None, device=None) -> MixVPRNet:
    """Build the network and load a published MixVPR checkpoint. The layer
    sizes are read from the checkpoint, so the 4096 / 512 / 128-d models all
    work."""
    path = ensure_weights(weights)
    # weights_only: the file is read as tensors, never executed
    state: Dict[str, torch.Tensor] = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" in state:
        state = state["state_dict"]
    try:
        channel = state["aggregator.channel_proj.weight"]  # (out_channels, 1024)
        row = state["aggregator.row_proj.weight"]  # (out_rows, h*w)
        hidden = state["aggregator.mix.0.mix.1.weight"].shape[0]
    except KeyError as exc:
        raise RuntimeError(f"{path} is not a ResNet-50 MixVPR checkpoint (no {exc})")
    depth = len({k.split(".")[2] for k in state if k.startswith("aggregator.mix.")})
    net = MixVPRNet(
        out_channels=channel.shape[0],
        out_rows=row.shape[0],
        mix_depth=depth,
        hw=row.shape[1],
        hidden=hidden,
    )
    net.load_state_dict(state, strict=True)
    return net.to(device or "cpu").eval()


# --------------------------------------------------------------- descriptor --


class PlaceDescriptor:
    """Global descriptor of a grayscale camera image."""

    def __init__(self, weights: Optional[str] = None, device=None, rotate_deg: int = 0):
        if rotate_deg % 90 != 0:
            raise ValueError("rotate_deg must be a multiple of 90")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.net = load_mixvpr(weights, self.device)
        self.dim = int(self.net.descriptor_dim)
        self.rot_k = (rotate_deg // 90) % 4
        self._mean = torch.tensor(_MEAN, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(_STD, device=self.device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def describe(self, image: torch.Tensor) -> np.ndarray:
        """image: (1,1,H,W) or (1,3,H,W) in [0,1] -> (D,) float32, unit norm."""
        x = image.to(self.device, dtype=torch.float32)
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        if self.rot_k:
            # counter-clockwise, to bring a rotated camera image upright
            x = torch.rot90(x, self.rot_k, dims=(-2, -1))
        x = F.interpolate(
            x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bicubic",
            align_corners=False, antialias=True,
        ).clamp(0.0, 1.0)
        x = (x - self._mean) / self._std
        return self.net(x)[0].float().cpu().numpy()


def _self_test() -> None:
    path = ensure_weights(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"checkpoint: {path} ({path.stat().st_size} bytes, sha256 {_sha256(path)})")
    vpr = PlaceDescriptor(str(path))
    g = torch.Generator().manual_seed(0)
    a = torch.rand(1, 1, 480, 640, generator=g)
    b = torch.rand(1, 1, 480, 640, generator=g)
    da, db = vpr.describe(a), vpr.describe(b)
    assert da.shape == (vpr.dim,) and np.isfinite(da).all(), da.shape
    assert abs(float(np.linalg.norm(da)) - 1.0) < 1e-3
    assert float(da @ vpr.describe(a)) > 0.999
    print(f"MixVPR OK on {vpr.device}: descriptor {vpr.dim}-d, "
          f"similarity of two random images {float(da @ db):.3f}")


if __name__ == "__main__":
    _self_test()
