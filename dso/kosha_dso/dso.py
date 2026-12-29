"""DSO (Direct Sparse Odometry) driven by the learned front end.

DSO is a direct method: it has no feature matcher. It aligns each image to the
last keyframe by minimizing brightness differences (coarse tracker) and
refines the last 5-7 keyframes and the depths of about 2000 points in a
photometric bundle adjustment. Two of its steps take input from the DISK +
LightGlue + MAGSAC++ front end here:

  * where the points are: the new points of a keyframe are placed on the DISK
    keypoints of that image instead of DSO's gradient-based pixel selector
    (``point_mode`` "disk"; "hybrid" adds selector points in between, "dso"
    is the unchanged selector);
  * where the image alignment starts: the rotation between two consecutive
    images, from the MAGSAC++ essential matrix (or from the gyroscope), and
    the direction of the translation from the essential matrix. DSO's own
    guess is a constant-velocity model.

DSO uses one camera, so its trajectory has no metric scale and it drifts in
scale. What leaves this module is therefore the relative pose of pairs of
keyframes with the translation in DSO's own unit ("edges"); the GTSAM back
end finds the unit (backend.py).

An edge is emitted when a keyframe leaves DSO's optimization window: only
then its pose is final. The edge connects it to the next keyframe in time
that is still in the window, so that the edges form a chain through all
keyframes.

DSO needs an image size divisible by 16 for its pyramid; the images are
cropped around their centre (a crop only moves the principal point).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

POINT_MODES = {"dso": 0, "disk": 1, "hybrid": 2}


@dataclass
class DsoConfig:
    point_mode: str = "disk"  # disk | hybrid | dso
    preset: int = 0  # 0: 2000 points, 5-7 keyframes; 2: 800 points, 4-6 keyframes
    use_motion_prior: bool = True
    # the essential-matrix rotation is used when it has this many inliers and
    # agrees with the gyroscope (if there is one) within the angle below
    motion_min_inliers: int = 30
    motion_max_gyro_diff_deg: float = 1.5
    quiet: bool = True


@dataclass
class DsoEdge:
    """Relative pose of two keyframes: T_a_b maps points of camera b to
    camera a. The translation is in DSO's unit of the given epoch."""

    frame_a: int
    frame_b: int
    T_a_b: np.ndarray
    epoch: int


@dataclass
class DsoFrameResult:
    tracked: bool = False  # DSO has a pose for this image
    is_keyframe: bool = False
    initialized: bool = False
    reset: bool = False  # DSO lost track or failed to initialize and starts again
    epoch: int = 0  # counts the restarts; the unit of length changes with it
    T_w_c: Optional[np.ndarray] = None  # cam0 pose in DSO's world, DSO's unit
    num_points: int = 0
    num_immature: int = 0
    edges: List[DsoEdge] = field(default_factory=list)


def crop_to_multiple(width: int, height: int, multiple: int = 16) -> Tuple[int, int, int, int]:
    """Centred crop to a size divisible by `multiple`: (x0, y0, width, height)."""
    w = (int(width) // multiple) * multiple
    h = (int(height) // multiple) * multiple
    return (int(width) - w) // 2, (int(height) - h) // 2, w, h


def rotation_angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


class DsoOdometry:
    def __init__(self, intrinsics, resolution, cfg: Optional[DsoConfig] = None):
        """intrinsics: (fx, fy, cx, cy) of cam0; resolution: (width, height)."""
        # Imported here so that the pure-Python parts stay importable without
        # the compiled module.
        try:
            from . import pydso
        except ImportError as exc:  # pragma: no cover - depends on the local build
            raise ImportError(
                "The pydso C++ module is not built. Run scripts/setup_pod.sh "
                "(it builds DSO and places pydso*.so inside kosha_dso/)."
            ) from exc

        self.cfg = cfg or DsoConfig()
        if self.cfg.point_mode not in POINT_MODES:
            raise ValueError(f"unknown point mode {self.cfg.point_mode!r}")
        fx, fy, cx, cy = [float(v) for v in np.asarray(intrinsics).ravel()[:4]]
        self.x0, self.y0, self.width, self.height = crop_to_multiple(*resolution)
        self._system = pydso.DsoSystem(
            self.width, self.height, fx, fy, cx - self.x0, cy - self.y0,
            point_mode=POINT_MODES[self.cfg.point_mode], preset=self.cfg.preset,
            quiet=self.cfg.quiet,
        )
        self.pyramid_levels = int(self._system.pyramid_levels)

        # latest pose of every keyframe that is or was in the window
        self._kf_pose: Dict[int, np.ndarray] = {}
        self._window: List[int] = []  # frame ids of the last window, in time order
        self._edge_pairs = set()
        self._epoch = 0

        self.trajectory: List[Tuple[int, int, np.ndarray]] = []  # (t_ns, epoch, T_w_c)
        self.num_frames = 0
        self.num_tracked = 0
        self.num_keyframes = 0
        self.num_resets = 0
        self.num_edges = 0
        self.prior_from_matches = 0
        self.prior_from_gyro = 0
        self.timings = {"dso": 0.0}

    def describe(self) -> str:
        return (f"{self.width}x{self.height} px (crop offset {self.x0},{self.y0}), "
                f"{self.pyramid_levels} pyramid levels, points: {self.cfg.point_mode}, "
                f"motion prior: {'on' if self.cfg.use_motion_prior else 'off'}")

    # ------------------------------------------------------------------ prior --

    def _prior(self, motion_R, motion_t, motion_inliers, gyro_R):
        """Rotation R_cur_prev and translation direction for DSO's alignment."""
        cfg = self.cfg
        if not cfg.use_motion_prior:
            return None, None
        from_matches = motion_R is not None and motion_inliers >= cfg.motion_min_inliers
        if from_matches and gyro_R is not None:
            # a wrong essential matrix shows up as a rotation the gyroscope
            # did not measure
            diff = rotation_angle_deg(np.asarray(motion_R) @ np.asarray(gyro_R).T)
            from_matches = diff <= cfg.motion_max_gyro_diff_deg
        if from_matches:
            self.prior_from_matches += 1
            return np.asarray(motion_R, dtype=np.float64), np.asarray(motion_t, dtype=np.float64)
        if gyro_R is not None:
            self.prior_from_gyro += 1
            return np.asarray(gyro_R, dtype=np.float64), None
        return None, None

    # ------------------------------------------------------------------ edges --

    def _edge(self, a: int, b: int, epoch: int) -> Optional[DsoEdge]:
        lo, hi = (a, b) if a < b else (b, a)
        if (epoch, lo, hi) in self._edge_pairs:
            return None
        Ta, Tb = self._kf_pose.get(lo), self._kf_pose.get(hi)
        if Ta is None or Tb is None:
            return None
        T = np.linalg.inv(Ta) @ Tb
        if not np.isfinite(T).all():
            return None
        self._edge_pairs.add((epoch, lo, hi))
        self.num_edges += 1
        return DsoEdge(frame_a=lo, frame_b=hi, T_a_b=T, epoch=epoch)

    def _flush_window(self, epoch: int) -> List[DsoEdge]:
        """Edges between the keyframes still in the window (end of a run or of
        an epoch)."""
        edges = []
        ids = sorted(self._window)
        for a, b in zip(ids[:-1], ids[1:]):
            e = self._edge(a, b, epoch)
            if e is not None:
                edges.append(e)
        return edges

    # ------------------------------------------------------------------ frame --

    def add_frame(
        self,
        image: np.ndarray,
        frame_id: int,
        t_ns: int,
        keypoints: Optional[np.ndarray] = None,
        motion_R: Optional[np.ndarray] = None,
        motion_t: Optional[np.ndarray] = None,
        motion_inliers: int = 0,
        gyro_R: Optional[np.ndarray] = None,
    ) -> DsoFrameResult:
        """image: raw cam0 image (H,W), uint8 / uint16 / float in [0,1].
        keypoints: (N,2) pixels in that image. motion_*: FrameObservations of
        the front end. gyro_R: rotation R_cur_prev of cam0 from the gyroscope."""
        t0 = time.perf_counter()
        img = np.asarray(image)
        if img.ndim == 3:
            img = img[:, :, 0]
        if img.dtype == np.uint16:
            img = img.astype(np.float32) * (255.0 / 65535.0)
        elif np.issubdtype(img.dtype, np.integer):
            img = img.astype(np.float32)
        else:
            img = img.astype(np.float32) * 255.0
        img = np.ascontiguousarray(
            img[self.y0:self.y0 + self.height, self.x0:self.x0 + self.width])

        if keypoints is None or len(keypoints) == 0 or self.cfg.point_mode == "dso":
            kps = np.zeros((0, 2), dtype=np.float32)
        else:
            kps = np.asarray(keypoints, dtype=np.float32) - np.array(
                [self.x0, self.y0], dtype=np.float32)

        prior_R, prior_t = self._prior(motion_R, motion_t, motion_inliers, gyro_R)
        out = self._system.add_frame(img, int(frame_id), 1e-9 * float(t_ns), kps,
                                     prior_R, prior_t)

        res = DsoFrameResult(
            tracked=bool(out["tracked"]), is_keyframe=bool(out["is_keyframe"]),
            initialized=bool(out["initialized"]), reset=bool(out["reset"]),
            epoch=int(out["epoch"]), num_points=int(out["num_points"]),
            num_immature=int(out["num_immature"]),
        )
        epoch = res.epoch
        self._epoch = epoch
        if bool(out["window_updated"]):
            ids = [int(v) for v in np.asarray(out["window_ids"])]
            poses = np.asarray(out["window_T_w_c"], dtype=np.float64)
            for fid, T in zip(ids, poses):
                self._kf_pose[fid] = T.copy()
            window = sorted(ids)
            # a keyframe that leaves the window: its pose is final now
            for gone in [int(v) for v in out["marginalized_ids"]]:
                if gone not in window:
                    continue
                later = [f for f in window if f > gone]
                earlier = [f for f in window if f < gone]
                partner = later[0] if later else (earlier[-1] if earlier else None)
                if partner is not None:
                    e = self._edge(gone, partner, epoch)
                    if e is not None:
                        res.edges.append(e)
                window.remove(gone)
            self._window = window

        if res.tracked:
            res.T_w_c = np.asarray(out["T_w_c"], dtype=np.float64)
            self.trajectory.append((int(t_ns), epoch, res.T_w_c))
            self.num_tracked += 1
        self.num_keyframes += int(res.is_keyframe)

        if res.reset:
            # DSO starts again with a new map and a new unit of length
            res.edges.extend(self._flush_window(epoch))
            self._kf_pose.clear()
            self._window = []
            self.num_resets += 1
            self._epoch = epoch + 1
        self.num_frames += 1
        self.timings["dso"] += time.perf_counter() - t0
        return res

    def finish(self) -> List[DsoEdge]:
        """Edges of the keyframes that are still in the window."""
        return self._flush_window(self._epoch)

    def statistics(self) -> dict:
        s = dict(self._system.statistics())
        s.update(
            frames=self.num_frames, tracked=self.num_tracked, keyframes=self.num_keyframes,
            resets=self.num_resets, edges=self.num_edges,
            prior_from_matches=self.prior_from_matches, prior_from_gyro=self.prior_from_gyro,
        )
        return s

    def save_trajectory(self, path: str, T_c_b: Optional[np.ndarray] = None) -> int:
        """``timestamp[ns] tx ty tz qx qy qz qw`` of the longest stretch without
        a restart (one unit of length), in DSO's unit: an estimate up to scale,
        to be compared with a similarity alignment. T_c_b (pose of the body in
        cam0) turns the camera poses into body poses with the right rotation;
        the lever arm cannot be applied without the scale."""
        from scipy.spatial.transform import Rotation

        if not self.trajectory:
            open(path, "w").close()
            return 0
        epochs: Dict[int, int] = {}
        for _, e, _ in self.trajectory:
            epochs[e] = epochs.get(e, 0) + 1
        best = max(epochs, key=epochs.get)
        n = 0
        with open(path, "w") as f:
            for t_ns, e, T in self.trajectory:
                if e != best:
                    continue
                R = T[:3, :3] if T_c_b is None else T[:3, :3] @ T_c_b[:3, :3]
                q = Rotation.from_matrix(R).as_quat()
                p = T[:3, 3]
                f.write(f"{t_ns} {p[0]:.9f} {p[1]:.9f} {p[2]:.9f} "
                        f"{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")
                n += 1
        return n
