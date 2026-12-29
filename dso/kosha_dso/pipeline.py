"""End-to-end pipeline: stereo images + IMU in, poses out.

    cam0, cam1 ─> preprocessing ─> DISK ─> LightGlue ─> MAGSAC++ ──┐ tracks,
       │          (CLAHE, bilateral,  │    (temporal, stereo;     │ stereo matches
       │           unsharp mask)      │     SGBM dense stereo)    │
       │                              │ keypoints, motion         │
       │  raw cam0                    ▼                           │
       ├──────────────────────────> DSO ── relative poses of ──┐  │
       │   (photometric tracking and bundle     its keyframes  │  │
       │    adjustment, points on the keypoints)               ▼  ▼
    IMU ───────────────────────────────────────────────> GTSAM back end
       │                                                 IMU preintegration,
       └─> MixVPR ─> keyframe initializer ─> loop         3D landmarks from the
                     candidates ─> PnP ─────────────────> stereo head, sliding
                                    relative poses        window, pose graph
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from .backend import BackendConfig, FrameState, GtsamBackend
from .calibration import CameraRig, ImuNoise
from .dso import DsoConfig, DsoFrameResult, DsoOdometry
from .frontend import FrameObservations, FrontendConfig, LearnedFrontend
from .keyframes import KeyframeConfig, KeyframeDecision, KeyframeInitializer
from .loop import LoopConfig, loop_relative_pose
from .preprocess import ImagePreprocessor, PreprocessConfig, PreprocessResult
from .stereo import StereoConfig


def _to_gray_tensor(img, device) -> torch.Tensor:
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


class DsoVioPipeline:
    def __init__(
        self,
        rig: CameraRig,
        imu_noise: ImuNoise,
        device: Optional[str] = None,
        preprocess_cfg: Optional[PreprocessConfig] = None,
        frontend_cfg: Optional[FrontendConfig] = None,
        stereo_cfg: Optional[StereoConfig] = None,
        backend_cfg: Optional[BackendConfig] = None,
        dso_cfg: Optional[DsoConfig] = None,
        keyframe_cfg: Optional[KeyframeConfig] = None,
        loop_cfg: Optional[LoopConfig] = None,
        vpr_weights: Optional[str] = None,
        vpr_rotate_deg: int = 0,
        kf_max_gap: int = 8,
    ):
        """dso_cfg None: DSO is left out (front end and GTSAM back end only).
        keyframe_cfg None: no place recognition, so no loop closures.
        kf_max_gap: the back end gets a keyframe at least every this many
        frames, also when neither DSO nor the keyframe initializer asks."""
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.rig = rig
        self.num_cams = min(2, rig.num_cams)
        self.kf_max_gap = max(1, int(kf_max_gap))
        self.loop_cfg = loop_cfg or LoopConfig()

        # Loaded first: a missing weight file or module should stop the run
        # before anything else is set up.
        self.vpr = None
        if keyframe_cfg is not None:
            from .place_recognition import PlaceDescriptor

            self.vpr = PlaceDescriptor(vpr_weights, self.device, vpr_rotate_deg)
        self.dso: Optional[DsoOdometry] = None
        if dso_cfg is not None:
            self.dso = DsoOdometry(rig.intrinsics(0), rig.resolution(0), dso_cfg)

        self.preprocessor = ImagePreprocessor(preprocess_cfg)
        self.frontend = LearnedFrontend(rig, frontend_cfg, self.device, stereo_cfg)
        self.backend = GtsamBackend(rig, imu_noise, backend_cfg)

        self.keyframer: Optional[KeyframeInitializer] = None
        if keyframe_cfg is not None:
            self.keyframer = KeyframeInitializer(
                keyframe_cfg, verify_fn=self._verify_loop, clock=self.frontend._now)
        self._loop_matches: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
        # every candidate that reached the pose computation
        self.loop_log: List[dict] = []

        self.last_preprocess: Optional[PreprocessResult] = None
        self.last_observations: Optional[FrameObservations] = None
        self.last_keyframe = KeyframeDecision()
        self.last_dso: Optional[DsoFrameResult] = None
        self.last_state: Optional[FrameState] = None
        self.last_loops = 0

        self.timings: Dict[str, float] = {"preprocess": 0.0, "backend": 0.0, "loop_pose": 0.0}
        if self.dso is not None:
            self.timings["dso"] = 0.0
        if self.keyframer is not None:
            self.timings.update(self.keyframer.timings)
        self.num_frames = 0
        self._frames_since_kf = 0
        self._last_t_ns: Optional[int] = None
        self._finished = False

    # ------------------------------------------------------------------ inputs --

    def set_imu(self, t_ns, accel, gyro) -> None:
        """All IMU samples of the sequence (sorted): t_ns (N,) int64 [ns],
        accel (N,3) [m/s^2], gyro (N,3) [rad/s]."""
        self.backend.set_imu(t_ns, accel, gyro)
        self._imu_t = np.asarray(t_ns, dtype=np.int64)
        self._gyro = np.asarray(gyro, dtype=np.float64)

    def _gyro_since_last_frame(self, t_ns: int) -> np.ndarray:
        if self._last_t_ns is None:
            return np.zeros((0, 3))
        lo = int(np.searchsorted(self._imu_t, self._last_t_ns, side="right"))
        hi = int(np.searchsorted(self._imu_t, t_ns, side="right"))
        return self._gyro[lo:hi]

    # ------------------------------------------------------------ loop closures --

    def _verify_loop(self, feats_query: dict, feats_match: dict):
        """Geometric check of a loop candidate: the tracks of the older
        keyframe against all keypoints of the current frame. The matches are
        kept for the pose computation."""
        if "track_kpts" not in feats_match or "kpts" not in feats_query:
            return 0, 0
        n, ai, bi = self.frontend.match_tracks_to_keypoints(feats_match, feats_query)
        self._loop_matches[(int(feats_query["frame"]), int(feats_match["frame"]))] = (ai, bi)
        return n, int(len(ai))

    def _close_loops(self, decision: KeyframeDecision, feats_query: dict, kf_query: int) -> int:
        accepted = 0
        for cand in decision.candidates:
            if not cand.verified:
                continue
            ai, bi = self._loop_matches.get((cand.query_frame, cand.match_frame), (None, None))
            kf_match = self.backend.kf_index_of_frame(cand.match_frame)
            entry = {
                "query_frame": cand.query_frame, "match_frame": cand.match_frame,
                "query_t_ns": cand.query_t_ns, "match_t_ns": cand.match_t_ns,
                "matches": cand.matches, "inliers": cand.inliers,
                "points_3d": 0, "pnp_inliers": 0, "accepted": False,
                "translation_m": float("nan"), "rotation_deg": float("nan"),
            }
            self.loop_log.append(entry)
            if ai is None or kf_match is None:
                continue
            tracks = self.keyframer.keyframes[cand.match_kf].features
            found, pts = self.backend.landmarks_in_keyframe(kf_match, tracks["track_ids"][ai])
            entry["points_3d"] = int(found.sum())
            T, inliers = loop_relative_pose(
                pts[found], feats_query["kpts"][bi[found]].astype(np.float64),
                self.rig.K(0), self.rig.T_i_c(0), self.loop_cfg)
            entry["pnp_inliers"] = inliers
            if T is None:
                continue
            self.backend.add_loop(kf_match, kf_query, T, inliers)
            entry["accepted"] = True
            entry["translation_m"] = float(np.linalg.norm(T[:3, 3]))
            entry["rotation_deg"] = float(np.degrees(np.arccos(
                np.clip((np.trace(T[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))))
            accepted += 1
        return accepted

    # ------------------------------------------------------------------- frame --

    def add_frame(self, t_ns: int, images: Sequence) -> FrameState:
        """images = [cam0, cam1] as read from disk."""
        t_ns = int(t_ns)
        frame = self.num_frames
        tensors = [_to_gray_tensor(i, self.device) for i in images[: self.num_cams]]

        t0 = time.perf_counter()
        pre = self.preprocessor(tensors, self._gyro_since_last_frame(t_ns))
        self.timings["preprocess"] += time.perf_counter() - t0
        obs = self.frontend.process(pre.images, sudden_motion=pre.sudden_motion)

        # --- DSO on the raw cam0 image (brightness must not be equalized) -------
        dso_res = None
        if self.dso is not None:
            gyro_R = None
            if self._last_t_ns is not None:
                gyro_R = self.backend.camera_rotation_prior(self._last_t_ns, t_ns)
            dso_res = self.dso.add_frame(
                images[0], frame, t_ns, obs.detections, obs.motion_R, obs.motion_t,
                obs.motion_inliers, gyro_R)
            self.timings["dso"] = self.dso.timings["dso"]

        # --- keyframe initializer: place recognition, loop candidates -----------
        decision = KeyframeDecision()
        feats: dict = {}
        self._loop_matches.clear()
        if self.keyframer is not None:
            raw_cam0 = tensors[0]  # place recognition sees the unfiltered image

            def features():
                feats.update(self.frontend.loop_features() or {})
                feats.update(self.frontend.track_features() or {})
                feats["frame"] = frame
                return feats

            decision = self.keyframer.step(
                frame=frame, t_ns=t_ns, track_ids=obs.ids[0],
                sudden_motion=pre.sudden_motion,
                describe=lambda: self.vpr.describe(raw_cam0), features=features)
            self.timings.update(self.keyframer.timings)

        # --- back end ---------------------------------------------------------------
        self._frames_since_kf += 1
        make_kf = (
            (dso_res is not None and dso_res.is_keyframe)
            or decision.is_keyframe
            or self._frames_since_kf >= self.kf_max_gap
        )
        t0 = time.perf_counter()
        state = self.backend.add_frame(t_ns, frame, obs.ids, obs.points, make_kf)
        if state.is_keyframe:
            self._frames_since_kf = 0
        if dso_res is not None:
            for e in dso_res.edges:
                self.backend.add_dso_edge(e.frame_a, e.frame_b, e.T_a_b, e.epoch)
        self.timings["backend"] += time.perf_counter() - t0

        # --- loop closures -------------------------------------------------------------
        self.last_loops = 0
        if decision.is_keyframe:
            t0 = time.perf_counter()
            if decision.num_verified and state.is_keyframe:
                self.last_loops = self._close_loops(decision, feats, state.kf_index)
            # only the tracks are kept with the keyframe
            feats.pop("kpts", None)
            feats.pop("desc", None)
            self.timings["loop_pose"] += time.perf_counter() - t0

        self.num_frames += 1
        self.last_preprocess = pre
        self.last_observations = obs
        self.last_keyframe = decision
        self.last_dso = dso_res
        self.last_state = state
        self._last_t_ns = t_ns
        return state

    def finish(self) -> None:
        """Last DSO edges and the pose graph with the loop closures."""
        if self._finished:
            return
        self._finished = True
        if self.dso is not None:
            for e in self.dso.finish():
                self.backend.add_dso_edge(e.frame_a, e.frame_b, e.T_a_b, e.epoch)
        self.backend.finish()
