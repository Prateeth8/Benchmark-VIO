"""OANet (Order-Aware Network, Zhang et al., ICCV 2019): a learned outlier
filter for putative matches. It reads N matches (x1, y1, x2, y2) in
calibrated coordinates, predicts one inlier logit per match and an essential
matrix from a weighted eight-point fit.

The network below is the published architecture with the layer names of the
authors' code (https://github.com/zjhthu/OANet, core/oan.py, MIT licence,
Copyright 2020 Jiahui Zhang), so that their checkpoints load unchanged. Two
things differ from the original file: the eigen-decomposition uses
``torch.linalg.eigh`` (``torch.symeig`` no longer exists) and nothing is tied
to CUDA.

Weights: ``model_v2.tar.gz`` of the authors (scripts/get_weights.sh fetches
it). The default is ``yfcc/essential/sift-2000`` (outdoor); the indoor model
is ``sun3d/essential/sift-2000``. Both were trained on SIFT nearest-neighbour
matches, 2000 per image pair, mostly outliers. The matches of this pipeline
look different (a few hundred tracks, mostly inliers), so the logits are not
trusted on their own: frontend_loftr.py fits the epipolar geometry to the
matches OANet proposes, decides with a threshold in pixels, and falls back to
MAGSAC++ on the frames where OANet keeps too little.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

DEFAULT_WEIGHTS = "yfcc/essential/sift-2000/model_best.pth"


def default_weights_path() -> str:
    """$KOSHA_OANET_WEIGHTS, or weights/oanet/<default model> in the
    repository (where scripts/get_weights.sh puts it)."""
    env = os.environ.get("KOSHA_OANET_WEIGHTS")
    if env:
        return env
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, "weights", "oanet", DEFAULT_WEIGHTS)


class PointCN(nn.Module):
    def __init__(self, channels, out_channels=None):
        super().__init__()
        if not out_channels:
            out_channels = channels
        self.shot_cut = None
        if out_channels != channels:
            self.shot_cut = nn.Conv2d(channels, out_channels, kernel_size=1)
        self.conv = nn.Sequential(
            nn.InstanceNorm2d(channels, eps=1e-3),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, out_channels, kernel_size=1),
            nn.InstanceNorm2d(out_channels, eps=1e-3),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=1),
        )

    def forward(self, x):
        out = self.conv(x)
        return out + (self.shot_cut(x) if self.shot_cut is not None else x)


class trans(nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1, self.dim2 = dim1, dim2

    def forward(self, x):
        return x.transpose(self.dim1, self.dim2)


class OAFilter(nn.Module):
    def __init__(self, channels, points, out_channels=None):
        super().__init__()
        if not out_channels:
            out_channels = channels
        self.shot_cut = None
        if out_channels != channels:
            self.shot_cut = nn.Conv2d(channels, out_channels, kernel_size=1)
        self.conv1 = nn.Sequential(
            nn.InstanceNorm2d(channels, eps=1e-3),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, out_channels, kernel_size=1),  # b*c*n*1
            trans(1, 2),
        )
        # spatial correlation layer
        self.conv2 = nn.Sequential(
            nn.BatchNorm2d(points),
            nn.ReLU(),
            nn.Conv2d(points, points, kernel_size=1),
        )
        self.conv3 = nn.Sequential(
            trans(1, 2),
            nn.InstanceNorm2d(out_channels, eps=1e-3),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=1),
        )

    def forward(self, x):
        out = self.conv1(x)
        out = out + self.conv2(out)
        out = self.conv3(out)
        return out + (self.shot_cut(x) if self.shot_cut is not None else x)


class diff_pool(nn.Module):
    def __init__(self, in_channel, output_points):
        super().__init__()
        self.output_points = output_points
        self.conv = nn.Sequential(
            nn.InstanceNorm2d(in_channel, eps=1e-3),
            nn.BatchNorm2d(in_channel),
            nn.ReLU(),
            nn.Conv2d(in_channel, output_points, kernel_size=1),
        )

    def forward(self, x):
        embed = self.conv(x)  # b*k*n*1
        S = torch.softmax(embed, dim=2).squeeze(3)
        return torch.matmul(x.squeeze(3), S.transpose(1, 2)).unsqueeze(3)


class diff_unpool(nn.Module):
    def __init__(self, in_channel, output_points):
        super().__init__()
        self.output_points = output_points
        self.conv = nn.Sequential(
            nn.InstanceNorm2d(in_channel, eps=1e-3),
            nn.BatchNorm2d(in_channel),
            nn.ReLU(),
            nn.Conv2d(in_channel, output_points, kernel_size=1),
        )

    def forward(self, x_up, x_down):
        embed = self.conv(x_up)  # b*k*n*1
        S = torch.softmax(embed, dim=1).squeeze(3)  # b*k*n
        return torch.matmul(x_down.squeeze(3), S).unsqueeze(3)


def batch_episym(x1, x2, F):
    batch_size, num_pts = x1.shape[0], x1.shape[1]
    x1 = torch.cat([x1, x1.new_ones(batch_size, num_pts, 1)], dim=-1).reshape(batch_size, num_pts, 3, 1)
    x2 = torch.cat([x2, x2.new_ones(batch_size, num_pts, 1)], dim=-1).reshape(batch_size, num_pts, 3, 1)
    F = F.reshape(-1, 1, 3, 3).repeat(1, num_pts, 1, 1)
    x2Fx1 = torch.matmul(x2.transpose(2, 3), torch.matmul(F, x1)).reshape(batch_size, num_pts)
    Fx1 = torch.matmul(F, x1).reshape(batch_size, num_pts, 3)
    Ftx2 = torch.matmul(F.transpose(2, 3), x2).reshape(batch_size, num_pts, 3)
    return x2Fx1 ** 2 * (
        1.0 / (Fx1[:, :, 0] ** 2 + Fx1[:, :, 1] ** 2 + 1e-15)
        + 1.0 / (Ftx2[:, :, 0] ** 2 + Ftx2[:, :, 1] ** 2 + 1e-15)
    )


def weighted_8points(x_in, logits):
    # x_in: batch * 1 * N * 4
    x_shp = x_in.shape
    weights = torch.relu(torch.tanh(logits))
    xx = torch.reshape(x_in.squeeze(1), (x_shp[0], x_shp[2], 4)).permute(0, 2, 1)
    X = torch.stack(
        [xx[:, 2] * xx[:, 0], xx[:, 2] * xx[:, 1], xx[:, 2],
         xx[:, 3] * xx[:, 0], xx[:, 3] * xx[:, 1], xx[:, 3],
         xx[:, 0], xx[:, 1], torch.ones_like(xx[:, 0])], dim=1).permute(0, 2, 1)
    wX = torch.reshape(weights, (x_shp[0], x_shp[2], 1)) * X
    XwX = torch.matmul(X.permute(0, 2, 1), wX)
    # eigenvector of the smallest eigenvalue; a 9x9 problem, done on the CPU
    # in double precision (the original used torch.symeig on the CPU too)
    _, v = torch.linalg.eigh(XwX.double().cpu())
    e_hat = v[:, :, 0].to(device=x_in.device, dtype=x_in.dtype)
    return e_hat / torch.norm(e_hat, dim=1, keepdim=True)


class OANBlock(nn.Module):
    def __init__(self, net_channels, input_channel, depth, clusters):
        super().__init__()
        channels = net_channels
        self.layer_num = depth
        self.conv1 = nn.Conv2d(input_channel, channels, kernel_size=1)
        self.l1_1 = nn.Sequential(*[PointCN(channels) for _ in range(depth // 2)])
        self.down1 = diff_pool(channels, clusters)
        self.l2 = nn.Sequential(*[OAFilter(channels, clusters) for _ in range(depth // 2)])
        self.up1 = diff_unpool(channels, clusters)
        self.l1_2 = nn.Sequential(
            PointCN(2 * channels, channels),
            *[PointCN(channels) for _ in range(depth // 2 - 1)],
        )
        self.output = nn.Conv2d(channels, 1, kernel_size=1)

    def forward(self, data, xs):
        # data: b*c*n*1
        batch_size, num_pts = data.shape[0], data.shape[2]
        x1_1 = self.l1_1(self.conv1(data))
        x_down = self.down1(x1_1)
        x2 = self.l2(x_down)
        x_up = self.up1(x1_1, x2)
        out = self.l1_2(torch.cat([x1_1, x_up], dim=1))
        logits = torch.squeeze(torch.squeeze(self.output(out), 3), 1)
        e_hat = weighted_8points(xs, logits)
        x1, x2 = xs[:, 0, :, :2], xs[:, 0, :, 2:4]
        residual = batch_episym(x1, x2, e_hat).reshape(batch_size, 1, num_pts, 1)
        return logits, e_hat, residual


class OANet(nn.Module):
    """net_channels 128, net_depth 12, clusters 500, iter_num 1: the
    configuration of the published checkpoints. side_channels: 0 for the
    plain models, 2 for the "side" models (ratio test and mutual check as
    extra inputs, which this pipeline does not have)."""

    def __init__(self, net_channels=128, net_depth=12, clusters=500, iter_num=1, side_channels=0):
        super().__init__()
        self.iter_num = iter_num
        self.side_channel = side_channels
        depth = net_depth // (iter_num + 1)
        self.weights_init = OANBlock(net_channels, 4 + side_channels, depth, clusters)
        self.weights_iter = nn.Sequential(
            *[OANBlock(net_channels, 6 + side_channels, depth, clusters) for _ in range(iter_num)]
        )

    def forward(self, xs, sides=None):
        """xs: (b, 1, n, 4). Returns the logits and essential matrices of
        every stage (lists; the last entry is the result)."""
        assert xs.dim() == 4 and xs.shape[1] == 1
        inp = xs.transpose(1, 3)
        if self.side_channel > 0:
            inp = torch.cat([inp, sides.transpose(1, 2).unsqueeze(3)], dim=1)
        res_logits, res_e_hat = [], []
        logits, e_hat, residual = self.weights_init(inp, xs)
        res_logits.append(logits)
        res_e_hat.append(e_hat)
        for i in range(self.iter_num):
            logits, e_hat, residual = self.weights_iter[i](
                torch.cat(
                    [inp, residual.detach(),
                     torch.relu(torch.tanh(logits)).reshape(residual.shape).detach()],
                    dim=1,
                ),
                xs,
            )
            res_logits.append(logits)
            res_e_hat.append(e_hat)
        return res_logits, res_e_hat


def load_oanet(weights: Optional[str] = None, device=None) -> OANet:
    """Load a checkpoint of the OANet authors."""
    path = weights or default_weights_path()
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"OANet weights not found: {path}\n"
            "Fetch them with:  bash scripts/get_weights.sh"
        )
    # The checkpoints are from 2019 (plain pickle with optimizer state), which
    # torch cannot read with weights_only=True. The file comes from the
    # authors' own archive.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    in_channels = int(state["weights_init.conv1.weight"].shape[1])
    if in_channels != 4:
        raise ValueError(
            f"{path} is a model with side information ({in_channels} input channels). "
            "This pipeline has no ratio-test values; use a model without it, "
            "e.g. yfcc/essential/sift-2000."
        )
    model = OANet(
        net_channels=int(state["weights_init.conv1.weight"].shape[0]),
        clusters=int(state["weights_init.down1.conv.3.weight"].shape[0]),
        iter_num=len({k.split(".")[1] for k in state if k.startswith("weights_iter.")}),
        net_depth=2 * len({k.split(".")[2] for k in state if k.startswith("weights_init.l1_1.")})
        * (1 + len({k.split(".")[1] for k in state if k.startswith("weights_iter.")})),
    )
    model.load_state_dict(state, strict=True)
    return model.to(device or "cpu").eval()


class OANetFilter:
    """Inlier logits and essential matrix for matches in calibrated
    coordinates."""

    def __init__(self, weights: Optional[str] = None, device=None):
        self.path = weights or default_weights_path()
        self.device = torch.device(device or "cpu")
        self.model = load_oanet(self.path, self.device)

    @torch.inference_mode()
    def __call__(self, xa: np.ndarray, xb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """xa, xb: (N,2) calibrated coordinates (x/z, y/z) of the matches in
        the two images. Returns (logits (N,), E (3,3) with xb^T E xa = 0).
        A match is an inlier for OANet when its logit is positive."""
        xs = np.concatenate([xa, xb], axis=1).astype(np.float32)
        xs_t = torch.from_numpy(xs).to(self.device)[None, None]
        logits, e_hat = self.model(xs_t)
        return (
            logits[-1][0].float().cpu().numpy().astype(np.float64),
            e_hat[-1][0].float().cpu().numpy().astype(np.float64).reshape(3, 3),
        )
