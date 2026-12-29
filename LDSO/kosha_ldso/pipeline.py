"""Images + IMU in, poses out: the learned front end in front of the
estimator.

    cam0, cam1 ─> DISK ─> LightGlue ─> MAGSAC++ ─> tracks (id -> pixel, per camera)
                  (kornia)  (kornia)    (OpenCV)        │
                                                        ▼
    IMU ───────────────────────────────────────────> Estimator (estimator.py)
"""

from __future__ import annotations

import time
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from .backend import BackendConfig
from .calibration import Rig
from .estimator import Estimator, FrameResult, KeyframeConfig
from .frontend import FrameObservations, FrontendConfig, LearnedFrontend
from .imu import ImuData
from .loop_closure import LoopConfig
from .pose_graph import PoseGraphConfig


def to_gray_tensor(img, device) -> torch.Tensor:
    """uint8 / uint16 / float image (H,W) or (H,W,3) -> (1,1,H,W) in [0,1]."""
    a = np.asarray(img)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[:, :, 0]
    elif a.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if a.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        a = cv2.cvtColor(a, code)
    if a.dtype == np.uint16:
        scale = 65535.0
    elif np.issubdtype(a.dtype, np.integer):
        scale = 255.0
    else:
        scale = 1.0
    t = torch.from_numpy(a.astype(np.float32) / scale).to(device)
    return t[None, None]


class VioPipeline:
    def __init__(
        self,
        rig: Rig,
        imu: ImuData,
        device: Optional[str] = None,
        frontend_cfg: Optional[FrontendConfig] = None,
        backend_cfg: Optional[BackendConfig] = None,
        keyframe_cfg: Optional[KeyframeConfig] = None,
        loop_cfg: Optional[LoopConfig] = None,
        graph_cfg: Optional[PoseGraphConfig] = None,
        gyro_rate_thresh: float = 3.0,
    ):
        self.rig = rig
        self.imu = imu
        self.frontend = LearnedFrontend(rig, frontend_cfg, device)
        self.device = self.frontend.device
        self.estimator = Estimator(rig, imu, backend_cfg, keyframe_cfg, loop_cfg, graph_cfg,
                                   match_fn=self.frontend.match_loop)
        self.gyro_rate_thresh = gyro_rate_thresh  # rad/s: relax MAGSAC++ above
        self._last_t: Optional[int] = None
        self.frontend_s = 0.0
        self.backend_s = 0.0
        self.num_sudden = 0

    def add_frame(self, t_ns: int, images: Sequence) -> Tuple[Optional[FrameResult], FrameObservations]:
        """images: one image per camera (numpy, as read from disk)."""
        t_ns = int(t_ns)
        sudden = False
        if self._last_t is not None and self.imu.covers(self._last_t, t_ns):
            _, gyro, _ = self.imu.segments(self._last_t, t_ns)
            sudden = bool(len(gyro) and np.linalg.norm(gyro, axis=1).max() > self.gyro_rate_thresh)
        self._last_t = t_ns
        self.num_sudden += int(sudden)

        t0 = time.perf_counter()
        tensors = [to_gray_tensor(img, self.device) for img in images[: self.rig.num_cams]]
        obs = self.frontend.process(tensors, sudden_motion=sudden)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t1 = time.perf_counter()

        if self.rig.num_cams > 1:
            tracks = (obs.ids[0], obs.points[0], obs.ids[1], obs.points[1])
        else:
            tracks = (obs.ids[0], obs.points[0], np.zeros(0, dtype=np.int64), np.zeros((0, 2)))
        result = self.estimator.add_frame(t_ns, tracks, self.frontend.loop_features)
        t2 = time.perf_counter()
        self.frontend_s += t1 - t0
        self.backend_s += t2 - t1
        return result, obs

    def finish(self) -> None:
        self.estimator.finish()
