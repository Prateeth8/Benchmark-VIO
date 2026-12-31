"""DISK + RAFT front end: DISK keypoints start the tracks, RAFT optical flow
(Teed and Deng, ECCV 2020) carries them from image to image.

RAFT is used through the authors' repository (https://github.com/princeton-vl/RAFT)
and their checkpoint ``raft-things.pth``, as their demo.py does:

    model = torch.nn.DataParallel(RAFT(args)); model.load_state_dict(torch.load(path))
    flow_low, flow_up = model.module(image1, image2, iters=..., test_mode=True)   # images in [0, 255], (B,3,H,W)

scripts/get_weights.sh clones the repository into third_party/RAFT and fetches
the checkpoints ($RAFT_REPO, $RAFT_WEIGHTS override the paths). DISK comes
from kornia, as in frontend.py.

Per frame, in cam0:
  1. RAFT computes the dense flow previous -> current and current -> previous
     in one batch of two.
  2. Every track moves by the forward flow at its position (bilinear). It is
     kept when the backward flow at the new position brings it back to within
     ``fb_threshold_px`` and it stays inside the image.
  3. Two tracks that end on one point become one (the older stays).
  4. DISK detects keypoints; the best one of every grid cell without a track
     starts a new track.
There is no geometric outlier rejection in this variant.

Stereo: cam1 positions from dense stereo (rectification + SGBM, stereo.py),
checked against the epipolar geometry of the rig, as in frontend_loftr.py.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import kornia.feature as KF
import numpy as np
import torch
import torch.nn.functional as F

from .frontend import FrameObservations, _hat, _load_pretrained
from .semidense import drop_duplicates
from .stereo import StereoConfig, StereoDepth

KOSHA = Path(__file__).resolve().parent.parent


def repo_path() -> Path:
    return Path(os.environ.get("RAFT_REPO", KOSHA / "third_party" / "RAFT"))


def weights_path() -> Path:
    return Path(os.environ.get("RAFT_WEIGHTS", repo_path() / "models" / "raft-things.pth"))


@dataclass
class RaftConfig:
    # DISK detector (new tracks)
    disk_weights: str = "depth"
    max_detections: int = 1024
    detection_window: int = 5
    score_threshold: float = 0.0
    border: int = 4
    amp: bool = True  # mixed precision for DISK and RAFT on CUDA

    # Track management
    grid_size: int = 40  # new tracks: at most one per empty cell of this size
    duplicate_px: float = 2.0  # two tracks this close are one landmark

    # RAFT
    raft_iters: int = 12  # refinement iterations (the demo uses 20, the paper's evaluation 12-32)
    fb_threshold_px: float = 1.0  # forward-backward check

    # Stereo verification, |b0^T E b1| on unit bearings
    stereo_epipolar_threshold: float = 0.005


def load_raft(device, amp: bool):
    repo, weights = repo_path(), weights_path()
    if not (repo / "core" / "raft.py").is_file():
        raise FileNotFoundError(f"the RAFT repository was not found at {repo}\n"
                                "Fetch it with:  bash scripts/get_weights.sh")
    if not weights.is_file():
        raise FileNotFoundError(f"the RAFT checkpoint was not found at {weights}\n"
                                "Fetch it with:  bash scripts/get_weights.sh")
    import warnings

    # the repository calls torch.cuda.amp.autocast and torch.meshgrid the old way: one warning per call otherwise
    warnings.filterwarnings("ignore", category=FutureWarning, message=".*torch.cuda.amp.autocast.*")
    warnings.filterwarnings("ignore", category=UserWarning, message=".*torch.meshgrid.*")
    core = str(repo / "core")
    if core not in sys.path:
        sys.path.insert(0, core)  # raft.py imports its siblings by bare name
    from raft import RAFT

    args = argparse.Namespace(small=False, mixed_precision=bool(amp), alternate_corr=False)
    model = torch.nn.DataParallel(RAFT(args))
    model.load_state_dict(torch.load(str(weights), map_location="cpu"))
    return model.module.to(device).eval()


class RaftFrontend:
    def __init__(self, calib, cfg: Optional[RaftConfig] = None, device=None,
                 stereo_cfg: Optional[StereoConfig] = None):
        """calib: object exposing ``num_cams``, ``T_i_c(cam)``, ``intrinsics(cam)``,
        ``resolution(cam)``, ``project(cam, points)`` and ``unproject(cam, px)``
        (cameras.CameraRig)."""
        self.cfg = cfg or RaftConfig()
        cfg = self.cfg
        self.calib = calib
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.num_cams = int(calib.num_cams)
        self.amp = cfg.amp and self.device.type == "cuda"

        self.raft = load_raft(self.device, self.amp)
        self.disk = _load_pretrained(lambda: KF.DISK.from_pretrained(cfg.disk_weights))
        self.disk = self.disk.to(self.device).eval()

        self.focal = [float(np.mean(np.asarray(calib.intrinsics(c))[:2])) for c in range(self.num_cams)]
        self.E_stereo = None
        self.stereo_cfg = stereo_cfg or StereoConfig()
        self.stereo_dense: Optional[StereoDepth] = None
        self.stereo_note = "single camera"
        if self.num_cams > 1:
            T_0_1 = np.linalg.inv(calib.T_i_c(0)) @ calib.T_i_c(1)
            t = T_0_1[:3, 3]
            self.E_stereo = _hat(t / np.linalg.norm(t)) @ T_0_1[:3, :3]
            try:
                self.stereo_dense = StereoDepth(
                    T_0_1, self.focal[0],
                    tuple(int(v) for v in np.asarray(calib.resolution(0)).ravel()[:2]),
                    tuple(int(v) for v in np.asarray(calib.resolution(1)).ravel()[:2]),
                    calib.project, calib.unproject, self.stereo_cfg,
                )
                self.stereo_note = "SGBM, " + self.stereo_dense.describe()
            except (ValueError, TypeError) as exc:
                self.stereo_note = f"none (dense stereo is not available: {exc})"
                print(f"WARNING: no stereo depth: {exc}")

        self._prev_pts = np.zeros((0, 2), dtype=np.float64)
        self._prev_ids = np.zeros(0, dtype=np.int64)
        self._prev_birth = np.zeros(0, dtype=np.int64)
        self._prev_image: Optional[torch.Tensor] = None  # (1,3,H,W) in [0,255]
        self._frame = 0
        self._next_id = 0
        self.timings = {"detect": 0.0, "raft": 0.0, "track": 0.0}
        if self.stereo_dense is not None:
            self.timings["stereo_dense"] = 0.0

    def _now(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    # ------------------------------------------------------------ networks --

    def _detect(self, image: torch.Tensor):
        """image (1,1,H,W) in [0,1] -> keypoints (N,2), scores (N,) as numpy."""
        cfg = self.cfg
        h, w = image.shape[-2:]
        with torch.autocast(device_type=self.device.type, enabled=self.amp):
            f = self.disk(
                image.repeat(1, 3, 1, 1), n=cfg.max_detections, window_size=cfg.detection_window,
                score_threshold=cfg.score_threshold, pad_if_not_divisible=True,
            )[0]
        k = f.keypoints.float()
        s = f.detection_scores.float()
        b = cfg.border
        keep = (k[:, 0] >= b) & (k[:, 0] <= w - 1 - b) & (k[:, 1] >= b) & (k[:, 1] <= h - 1 - b)
        return (k[keep].cpu().numpy().astype(np.float64), s[keep].cpu().numpy().astype(np.float64))

    def _flows(self, prev: torch.Tensor, cur: torch.Tensor):
        """Dense flow prev -> cur and cur -> prev, each (2,H,W) [px]. The
        images are padded to a multiple of 8 at the bottom and right (edge
        values), so pixel coordinates do not change."""
        h, w = prev.shape[-2:]
        ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
        a = F.pad(prev, (0, pw, 0, ph), mode="replicate")
        b = F.pad(cur, (0, pw, 0, ph), mode="replicate")
        _, flow = self.raft(torch.cat([a, b]), torch.cat([b, a]), iters=self.cfg.raft_iters, test_mode=True)
        flow = flow[..., :h, :w].float()
        return flow[0], flow[1]

    @staticmethod
    def _sample(flow: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
        """Bilinear value of a (2,H,W) field at pixels (N,2) -> (N,2)."""
        h, w = flow.shape[-2:]
        grid = torch.stack([2.0 * pts[:, 0] / (w - 1) - 1.0, 2.0 * pts[:, 1] / (h - 1) - 1.0], dim=-1)
        out = F.grid_sample(flow[None], grid[None, :, None, :], mode="bilinear",
                            padding_mode="border", align_corners=True)
        return out[0, :, :, 0].t()

    def _stereo_inliers(self, px0, px1) -> np.ndarray:
        b0, v0 = self.calib.unproject(0, np.ascontiguousarray(px0))
        b1, v1 = self.calib.unproject(1, np.ascontiguousarray(px1))
        b0 = np.asarray(b0, dtype=np.float64)
        b1 = np.asarray(b1, dtype=np.float64)
        b0 /= np.maximum(np.linalg.norm(b0, axis=1, keepdims=True), 1e-12)
        b1 /= np.maximum(np.linalg.norm(b1, axis=1, keepdims=True), 1e-12)
        err = np.abs(np.einsum("ni,ij,nj->n", b0, self.E_stereo, b1))
        return (np.asarray(v0, dtype=bool) & np.asarray(v1, dtype=bool)
                & (err < self.cfg.stereo_epipolar_threshold))

    @staticmethod
    def _to_u8(img: torch.Tensor) -> np.ndarray:
        return (img[0, 0].clamp(0.0, 1.0) * 255.0).round().byte().cpu().numpy()

    # ---------------------------------------------------------------- frame --

    @torch.inference_mode()
    def process(self, images: Sequence[torch.Tensor], sudden_motion: bool = False) -> FrameObservations:
        """images: one preprocessed (1,1,H,W) image in [0,1] per camera.
        sudden_motion is accepted for the common interface and not used."""
        cfg = self.cfg
        images = [img.to(self.device) for img in images]
        image0 = images[0]
        h, w = image0.shape[-2:]
        raft_image = (image0.clamp(0.0, 1.0) * 255.0).repeat(1, 3, 1, 1)

        # --- temporal tracking in cam0 -----------------------------------
        pts = np.zeros((0, 2), dtype=np.float64)
        ids = birth = np.zeros(0, dtype=np.int64)
        num_flow_ok = 0
        if self._prev_image is not None and len(self._prev_ids) > 0:
            t0 = self._now()
            forward, backward = self._flows(self._prev_image, raft_image)
            self.timings["raft"] += self._now() - t0
            t0 = self._now()
            p = torch.from_numpy(self._prev_pts.astype(np.float32)).to(self.device)
            q = p + self._sample(forward, p)
            fb = torch.linalg.norm(q + self._sample(backward, q) - p, dim=1)
            b = cfg.border
            ok = ((fb < cfg.fb_threshold_px) & torch.isfinite(q).all(dim=1)
                  & (q[:, 0] >= b) & (q[:, 0] <= w - 1 - b) & (q[:, 1] >= b) & (q[:, 1] <= h - 1 - b))
            oi = np.nonzero(ok.cpu().numpy())[0]
            cur = q.cpu().numpy().astype(np.float64)
            num_flow_ok = int(oi.size)
            if oi.size > 0:
                keep = drop_duplicates(cur[oi], self._prev_birth[oi], cfg.duplicate_px)
                oi = oi[keep]
            pts, ids, birth = cur[oi], self._prev_ids[oi], self._prev_birth[oi]
            self.timings["track"] += self._now() - t0
        num_tracked = int(len(ids))
        track_age = float(np.median(self._frame - birth)) if num_tracked else float("nan")

        # --- new tracks: best DISK keypoint of every cell without a track --
        t0 = self._now()
        k, s = self._detect(image0)
        self.timings["detect"] += self._now() - t0
        cols = int(np.ceil(w / cfg.grid_size))

        def cell_of(px):
            return ((px[:, 1] // cfg.grid_size).astype(np.int64) * cols
                    + (px[:, 0] // cfg.grid_size).astype(np.int64))

        num_new = 0
        if len(k) > 0:
            order = np.argsort(-s, kind="stable")
            cells = cell_of(k[order])
            _, first = np.unique(cells, return_index=True)  # best keypoint of each cell
            best = order[first]
            best = best[~np.isin(cell_of(k[best]), np.unique(cell_of(pts)))]
            num_new = int(best.size)
            pts = np.concatenate([pts, k[best]])
            ids = np.concatenate([ids, np.arange(self._next_id, self._next_id + num_new)])
            birth = np.concatenate([birth, np.full(num_new, self._frame, dtype=np.int64)])
            self._next_id += num_new

        self._prev_pts, self._prev_ids, self._prev_birth = pts, ids.astype(np.int64), birth.astype(np.int64)
        self._prev_image = raft_image
        self._frame += 1

        obs = FrameObservations(
            ids=[self._prev_ids.copy()],
            points=[pts.copy()],
            num_detected=int(len(k)),  # DISK keypoints
            num_tracked=num_tracked,
            num_matched=num_flow_ok,  # tracks whose RAFT flow passed the forward-backward check
            num_klt=0,
            num_new=num_new,
            track_age=track_age,
        )

        # --- stereo: positions of the cam0 tracks in cam1 -----------------
        for cam in range(1, self.num_cams):
            ids_c = np.zeros(0, dtype=np.int64)
            pts_c = np.zeros((0, 2), dtype=np.float64)
            if cam == 1 and self.stereo_dense is not None and len(pts) > 0:
                t0 = time.perf_counter()
                self.stereo_dense.compute(self._to_u8(image0), self._to_u8(images[1]))
                found, p1, depth = self.stereo_dense.lookup(pts)
                fi = np.nonzero(found)[0]
                if fi.size > 0:
                    found[fi] = self._stereo_inliers(pts[fi], p1[fi])
                self.timings["stereo_dense"] += time.perf_counter() - t0
                if found.any():
                    obs.stereo_depth_m = float(np.median(depth[found]))
                ids_c = self._prev_ids[found].copy()
                pts_c = p1[found].copy()
                obs.num_stereo = obs.num_stereo_dense = int(found.sum())
            obs.ids.append(ids_c)
            obs.points.append(pts_c)
        return obs
