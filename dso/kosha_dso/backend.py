"""Visual-inertial back end on GTSAM factor graphs, with loop closures.

Variables (per keyframe k, and per landmark j):

    X(k)  pose of the IMU (body) in the world          gtsam.Pose3
    V(k)  velocity of the IMU in the world             3-vector
    B(k)  accelerometer and gyroscope bias             gtsam.imuBias.ConstantBias
    L(j)  3D landmark in the world                     3-vector

Factors:

    CombinedImuFactor       previous state (X, V, B)(k-1) -> current state
                            (X, V, B)(k): the IMU samples between the two
                            keyframes, preintegrated; includes the bias walk
    GenericProjectionFactor pixel of landmark j in cam0 or cam1 of keyframe k
                            (pinhole, camera pose in the body from the
                            calibration), Huber loss
    BetweenFactorPose3      relative pose of two keyframes from DSO's
                            photometric bundle adjustment (dso.py); DSO is
                            monocular, so the length of its translation is
                            converted with a running estimate of DSO's unit
    PriorFactor             first keyframe (gravity-aligned pose, zero
                            velocity, zero bias), and the keyframes that left
                            the optimization window (see below)

Landmarks start from a triangulation:
  * from the stereo camera head: a track observed in cam0 and cam1 of the same
    keyframe is triangulated with the known baseline (metric at once);
  * a track seen by cam0 only is triangulated from two or more keyframes once
    the rays have enough parallax.

Two graphs:

  1. Sliding window (every keyframe). The last ``free_keyframes`` keyframes
     are optimized with Levenberg-Marquardt, together with all landmarks they
     observe. The ``fixed_keyframes`` before them stay in the graph with
     their poses held (tight priors), so that the landmarks keep the
     observations from there. Older keyframes are final. This is a
     conditioning on the old states, not a marginalization: the window
     forgets how uncertain they were.
  2. Pose graph (at the end of the run, :meth:`finish`). One Pose3 per
     keyframe, a BetweenFactor between consecutive keyframes from the
     sliding-window result, and one per loop closure (loop.py). It moves the
     keyframes so that the loop closures are met; the poses between keyframes
     follow their keyframe.

So there are two trajectories: the *online* one (what was known when each
frame arrived, no loop closures) and the *final* one.

World frame: z up, gravity (0, 0, -g). Body frame: the IMU.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from .calibration import CameraRig, ImuNoise

try:
    import gtsam
    from gtsam.symbol_shorthand import B, L, V, X
except ImportError as exc:  # pragma: no cover - depends on the environment
    raise ImportError(
        "GTSAM's Python module is missing: pip install gtsam "
        "(scripts/setup_pod.sh installs it)") from exc


@dataclass
class BackendConfig:
    # --- sliding window ---------------------------------------------------
    free_keyframes: int = 12  # optimized
    fixed_keyframes: int = 10  # held, they only anchor the landmarks
    max_iterations: int = 8

    # --- image measurements -----------------------------------------------
    pixel_sigma: float = 1.0
    huber_px: float = 1.5  # Huber threshold in units of pixel_sigma
    outlier_px: float = 4.0  # observations with a larger error are dropped
    min_observations: int = 2  # of a landmark inside the window

    # --- triangulation ----------------------------------------------------
    stereo_min_parallax_deg: float = 0.5  # angle between the cam0 and cam1 rays
    mono_min_parallax_deg: float = 2.0  # angle between rays of two keyframes
    triangulation_max_px: float = 3.0  # reprojection error of a new landmark
    min_depth_m: float = 0.15
    max_depth_m: float = 60.0
    stereo_only: bool = False  # landmarks from the stereo head only

    # --- IMU ----------------------------------------------------------------
    gravity: float = 9.81
    integration_sigma: float = 1e-4
    init_velocity_sigma: float = 1.0  # m/s, the first keyframe may be moving
    init_accel_bias_sigma: float = 0.3  # m/s^2 (the LaMAria IMU samples are raw)
    init_gyro_bias_sigma: float = 0.03  # rad/s
    init_rotation_sigma: float = 0.15  # rad, gravity direction of the first keyframe
    max_speed: float = 20.0  # m/s, a result above this is discarded

    # --- DSO relative poses -------------------------------------------------
    use_dso: bool = True
    dso_rotation_sigma: float = 0.003  # rad
    dso_translation_sigma: float = 0.01  # m, plus the relative part below
    dso_translation_rel_sigma: float = 0.05  # of the length of the translation
    dso_huber: float = 1.345
    dso_min_baseline_m: float = 0.03  # edges shorter than this do not vote on the unit
    dso_scale_window: int = 40  # edges in the running median of the unit
    dso_min_scale_edges: int = 5  # before that, only the rotation of an edge is used

    # --- pose graph -----------------------------------------------------------
    odom_rotation_sigma: float = 0.002  # rad per keyframe step
    odom_translation_sigma: float = 0.01  # m per keyframe step
    odom_translation_rel_sigma: float = 0.02  # plus this part of the step length
    loop_rotation_sigma: float = 0.02
    loop_translation_sigma: float = 0.08
    loop_outlier_sigmas: float = 6.0  # loops that still disagree this much are removed


@dataclass
class Keyframe:
    index: int
    frame_id: int
    t_ns: int
    pose: "gtsam.Pose3"
    vel: np.ndarray
    bias: "gtsam.imuBias.ConstantBias"
    pim: Optional[object] = None  # preintegrated IMU from the previous keyframe
    ids: List[np.ndarray] = field(default_factory=list)  # per camera
    px: List[np.ndarray] = field(default_factory=list)
    valid: List[np.ndarray] = field(default_factory=list)
    factors: List[list] = field(default_factory=list)
    row0: Dict[int, int] = field(default_factory=dict)  # track id -> row in cam0
    row1: Dict[int, int] = field(default_factory=dict)
    final_pose: Optional[np.ndarray] = None  # 4x4 after the pose graph


class Landmark:
    __slots__ = ("p", "kfs", "bad", "first_t_ns", "last_kf")

    def __init__(self, t_ns: int):
        self.p: Optional[np.ndarray] = None  # position in the world
        self.kfs: List[int] = []  # keyframes that observe it in cam0
        self.bad = False
        self.first_t_ns = t_ns
        self.last_kf = -1


@dataclass
class FrameState:
    """Online estimate of one frame."""

    t_ns: int
    T_w_b: np.ndarray  # 4x4
    vel: np.ndarray
    bias_gyro: np.ndarray
    bias_accel: np.ndarray
    is_keyframe: bool = False
    kf_index: int = -1  # the keyframe this frame is predicted from (or is)
    num_landmarks: int = 0  # landmarks in the window (keyframes only)
    num_factors: int = 0
    optimize_ms: float = 0.0


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def rotation_from_rotvec(rv: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(rv))
    if angle < 1e-12:
        return np.eye(3) + _skew(rv)
    k = rv / angle
    K = _skew(k)
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def rotation_aligning(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation R with R a ~ b (unit vectors)."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        # opposite: rotate by pi about any axis perpendicular to a
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0.0, 1.0, 0.0])
        return rotation_from_rotvec(np.pi * axis / np.linalg.norm(axis))
    return rotation_from_rotvec(v / s * np.arctan2(s, c))


def triangulate_rays(origins: np.ndarray, dirs: np.ndarray) -> Optional[np.ndarray]:
    """Point closest to a set of rays (least squares). origins, dirs: (M,3),
    dirs of unit length."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for o, d in zip(origins, dirs):
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
    if np.linalg.cond(A) > 1e8:
        return None
    return np.linalg.solve(A, b)


class GtsamBackend:
    def __init__(self, rig: CameraRig, imu_noise: ImuNoise,
                 cfg: Optional[BackendConfig] = None):
        self.cfg = cfg = cfg or BackendConfig()
        if cfg.free_keyframes < 2 or cfg.fixed_keyframes < 1:
            raise ValueError("the window needs at least 2 free and 1 fixed keyframe")
        self.rig = rig
        self.imu_noise = imu_noise
        self.num_cams = min(2, rig.num_cams)

        self._T_b_c = [rig.T_i_c(c) for c in range(self.num_cams)]
        self._T_c_b = [np.linalg.inv(T) for T in self._T_b_c]
        self._body_P_cam = [gtsam.Pose3(T) for T in self._T_b_c]
        self._K = []
        for c in range(self.num_cams):
            fx, fy, cx, cy = rig.intrinsics(c)
            self._K.append(gtsam.Cal3_S2(fx, fy, 0.0, cx, cy))
        self._Knp = [rig.intrinsics(c) for c in range(self.num_cams)]

        nm = gtsam.noiseModel
        self._pixel_noise = nm.Robust.Create(
            nm.mEstimator.Huber.Create(cfg.huber_px),
            nm.Isotropic.Sigma(2, cfg.pixel_sigma))

        p = gtsam.PreintegrationCombinedParams.MakeSharedU(cfg.gravity)
        I3 = np.eye(3)
        p.setAccelerometerCovariance(I3 * imu_noise.accel_noise_density ** 2)
        p.setGyroscopeCovariance(I3 * imu_noise.gyro_noise_density ** 2)
        p.setIntegrationCovariance(I3 * cfg.integration_sigma ** 2)
        p.setBiasAccCovariance(I3 * imu_noise.accel_random_walk ** 2)
        p.setBiasOmegaCovariance(I3 * imu_noise.gyro_random_walk ** 2)
        # uncertainty of the bias used for the preintegration (name differs
        # between GTSAM versions)
        for name in ("setBiasAccOmegaInit", "setBiasAccOmegaInt"):
            if hasattr(p, name):
                getattr(p, name)(np.eye(6) * 1e-5)
                break
        self._pim_params = p
        self._gravity_w = np.array([0.0, 0.0, -cfg.gravity])

        self._imu_t: Optional[np.ndarray] = None
        self._accel: Optional[np.ndarray] = None
        self._gyro: Optional[np.ndarray] = None

        self.keyframes: List[Keyframe] = []
        self.landmarks: Dict[int, Landmark] = {}
        self._frame_to_kf: Dict[int, int] = {}
        self._pim = None  # IMU since the last keyframe
        self._pose0 = None  # prior of the first keyframe
        self._last_opt = (0, 0, 0.0)  # landmarks, factors, time [ms] of the last window
        self._last_t_ns: Optional[int] = None

        # DSO edges: (kf a, kf b, factor)
        self._dso_factors: List[Tuple[int, int, object]] = []
        self._dso_ratios: Deque[float] = deque(maxlen=cfg.dso_scale_window)
        self._dso_epoch = -1
        self.dso_scale = float("nan")  # metres per DSO unit (running median)
        self.dso_scale_history: List[Tuple[int, float]] = []  # (t_ns, scale)

        # loop closures: (kf a, kf b, T_a_b 4x4, inliers)
        self.loops: List[Tuple[int, int, np.ndarray, int]] = []
        self.loops_rejected = 0

        # per frame: (t_ns, kf index, dt, dR, dP) for the final trajectory
        self._frame_refs: List[Tuple[int, int, float, np.ndarray, np.ndarray]] = []
        self.frames: List[FrameState] = []

        self.stats = {
            "keyframes": 0, "optimizations_failed": 0, "results_discarded": 0,
            "landmarks_stereo": 0, "landmarks_mono": 0, "landmarks_removed": 0,
            "observations_removed": 0, "dso_edges": 0, "dso_edges_rotation_only": 0,
            "dso_edges_dropped": 0, "loops": 0,
        }
        self.timings = {"imu": 0.0, "triangulate": 0.0, "optimize": 0.0}

    # -------------------------------------------------------------------- IMU --

    def set_imu(self, t_ns: np.ndarray, accel: np.ndarray, gyro: np.ndarray) -> None:
        """All IMU samples of the sequence: t_ns (N,) int64, accel (N,3)
        [m/s^2], gyro (N,3) [rad/s], sorted by time."""
        self._imu_t = np.asarray(t_ns, dtype=np.int64)
        self._accel = np.ascontiguousarray(accel, dtype=np.float64)
        self._gyro = np.ascontiguousarray(gyro, dtype=np.float64)
        if len(self._imu_t) < 2:
            raise ValueError("at least two IMU samples are needed")

    def _imu_segments(self, t0: int, t1: int):
        """Yield (sample index, dt [s]) covering [t0, t1]; a sample holds
        until the next one."""
        t = self._imu_t
        n = len(t)
        i = int(np.searchsorted(t, t0, side="right")) - 1
        i = min(max(i, 0), n - 1)
        cur = int(t0)
        while cur < t1:
            nxt = int(t[i + 1]) if i + 1 < n else int(t1)
            end = min(max(nxt, cur), int(t1))
            if i + 1 >= n:
                end = int(t1)
            dt = (end - cur) * 1e-9
            if dt > 0:
                yield i, dt
            cur = end
            if i + 1 < n:
                i += 1

    def _integrate(self, pim, t0: int, t1: int) -> None:
        for i, dt in self._imu_segments(t0, t1):
            pim.integrateMeasurement(self._accel[i], self._gyro[i], dt)

    def gyro_rotation(self, t0_ns: int, t1_ns: int) -> np.ndarray:
        """Rotation R_b0_b1 of the body between two times, from the gyroscope
        with the current bias estimate."""
        bg = self.keyframes[-1].bias.gyroscope() if self.keyframes else np.zeros(3)
        R = np.eye(3)
        for i, dt in self._imu_segments(int(t0_ns), int(t1_ns)):
            R = R @ rotation_from_rotvec((self._gyro[i] - bg) * dt)
        return R

    def camera_rotation_prior(self, t0_ns: int, t1_ns: int) -> np.ndarray:
        """R_cur_prev of cam0 between two frame times, from the gyroscope."""
        R_b0_b1 = self.gyro_rotation(t0_ns, t1_ns)
        R_b_c = self._T_b_c[0][:3, :3]
        return R_b_c.T @ R_b0_b1.T @ R_b_c

    def _new_pim(self, bias):
        return gtsam.PreintegratedCombinedMeasurements(self._pim_params, bias)

    def _initial_pose(self, t_ns: int) -> "gtsam.Pose3":
        """Gravity-aligned orientation from the accelerometer around the first
        frame (the device is assumed not to accelerate much there)."""
        t = self._imu_t
        lo = int(np.searchsorted(t, t_ns - 100_000_000))
        hi = int(np.searchsorted(t, t_ns + 100_000_000))
        if hi - lo < 3:
            lo, hi = 0, min(len(t), 200)
        f = self._accel[lo:hi].mean(axis=0)  # specific force = -gravity in the body
        if not np.isfinite(f).all() or np.linalg.norm(f) < 1e-3:
            return gtsam.Pose3()
        R_w_b = rotation_aligning(f, np.array([0.0, 0.0, 1.0]))
        return gtsam.Pose3(gtsam.Rot3(R_w_b), np.zeros(3))

    # ------------------------------------------------------------------ frames --

    def add_frame(self, t_ns: int, frame_id: int, ids: List[np.ndarray],
                  px: List[np.ndarray], make_keyframe: bool) -> FrameState:
        """ids / px: per camera the track ids (N,) and pixels (N,2) of this
        frame (cam1 holds the stereo matches of cam0 tracks)."""
        if self._imu_t is None:
            raise RuntimeError("call set_imu first")
        t_ns = int(t_ns)
        t0 = time.perf_counter()
        first = not self.keyframes
        if first:
            pose = self._pose0 = self._initial_pose(t_ns)
            vel = np.zeros(3)
            bias = gtsam.imuBias.ConstantBias()
            dt_kf, dR, dP = 0.0, np.eye(3), np.zeros(3)
        else:
            self._integrate(self._pim, self._last_t_ns, t_ns)
            ref = self.keyframes[-1]
            nav = self._pim.predict(gtsam.NavState(ref.pose, ref.vel), ref.bias)
            pose, vel, bias = nav.pose(), np.asarray(nav.velocity()), ref.bias
            dt_kf = float(self._pim.deltaTij())
            dR = np.asarray(self._pim.deltaRij().matrix())
            dP = np.asarray(self._pim.deltaPij())
        self._last_t_ns = t_ns
        self.timings["imu"] += time.perf_counter() - t0

        state = FrameState(
            t_ns=t_ns, T_w_b=np.asarray(pose.matrix()), vel=vel,
            bias_gyro=np.asarray(bias.gyroscope()), bias_accel=np.asarray(bias.accelerometer()),
            kf_index=len(self.keyframes) - 1,
        )
        if first or make_keyframe:
            kf = self._add_keyframe(t_ns, frame_id, pose, vel, bias, ids, px)
            state.is_keyframe = True
            state.kf_index = kf.index
            state.T_w_b = np.asarray(kf.pose.matrix())
            state.vel = kf.vel.copy()
            state.bias_gyro = np.asarray(kf.bias.gyroscope())
            state.bias_accel = np.asarray(kf.bias.accelerometer())
            state.num_landmarks, state.num_factors, state.optimize_ms = self._last_opt
            self._frame_refs.append((t_ns, kf.index, 0.0, np.eye(3), np.zeros(3)))
        else:
            self._frame_refs.append((t_ns, state.kf_index, dt_kf, dR, dP))
        self.frames.append(state)
        return state

    def _add_keyframe(self, t_ns, frame_id, pose, vel, bias, ids, px) -> Keyframe:
        cfg = self.cfg
        k = len(self.keyframes)
        kf = Keyframe(index=k, frame_id=int(frame_id), t_ns=t_ns, pose=pose,
                      vel=np.asarray(vel, dtype=np.float64).copy(), bias=bias,
                      pim=self._pim if k > 0 else None)
        for c in range(self.num_cams):
            i = np.asarray(ids[c], dtype=np.int64) if c < len(ids) else np.zeros(0, np.int64)
            p = (np.asarray(px[c], dtype=np.float64).reshape(-1, 2) if c < len(px)
                 else np.zeros((0, 2)))
            kf.ids.append(i)
            kf.px.append(p)
            kf.valid.append(np.ones(len(i), dtype=bool))
            kf.factors.append([None] * len(i))
        kf.row0 = {int(t): r for r, t in enumerate(kf.ids[0])}
        if self.num_cams > 1:
            kf.row1 = {int(t): r for r, t in enumerate(kf.ids[1])}
        self.keyframes.append(kf)
        self._frame_to_kf[kf.frame_id] = k
        self.stats["keyframes"] += 1

        for tid in kf.ids[0].tolist():
            lm = self.landmarks.get(tid)
            if lm is None:
                lm = self.landmarks[tid] = Landmark(t_ns)
            lm.kfs.append(k)
            lm.last_kf = k

        t0 = time.perf_counter()
        new_ids = self._triangulate(kf)
        self.timings["triangulate"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        self._last_opt = (0, 0, 0.0)
        if k > 0:
            self._optimize_window(new_ids)
        self.timings["optimize"] += time.perf_counter() - t0

        # IMU from this keyframe on, preintegrated with its bias
        self._pim = self._new_pim(kf.bias)
        return kf

    # ----------------------------------------------------------- triangulation --

    def _ray(self, kf: Keyframe, cam: int, px: np.ndarray):
        """Origin and unit direction in the world of the ray through a pixel."""
        fx, fy, cx, cy = self._Knp[cam]
        d = np.array([(px[0] - cx) / fx, (px[1] - cy) / fy, 1.0])
        d /= np.linalg.norm(d)
        T_w_c = np.asarray(kf.pose.matrix()) @ self._T_b_c[cam]
        return T_w_c[:3, 3], T_w_c[:3, :3] @ d

    def _reprojection(self, kf: Keyframe, cam: int, p_w: np.ndarray):
        """Pixels (N,2) and depths (N,) of world points in a camera."""
        T_c_w = self._T_c_b[cam] @ np.linalg.inv(np.asarray(kf.pose.matrix()))
        p_c = p_w @ T_c_w[:3, :3].T + T_c_w[:3, 3]
        fx, fy, cx, cy = self._Knp[cam]
        z = np.where(np.abs(p_c[:, 2]) > 1e-9, p_c[:, 2], 1e-9)
        uv = np.stack([fx * p_c[:, 0] / z + cx, fy * p_c[:, 1] / z + cy], axis=1)
        return uv, p_c[:, 2]

    def _check_point(self, p: np.ndarray, views) -> bool:
        """Depth and reprojection error of a new landmark in all its views:
        views = [(keyframe, camera, pixel)]."""
        cfg = self.cfg
        for kf, cam, px in views:
            uv, z = self._reprojection(kf, cam, p[None])
            if not (cfg.min_depth_m < z[0] < cfg.max_depth_m):
                return False
            if np.linalg.norm(uv[0] - px) > cfg.triangulation_max_px:
                return False
        return True

    def _triangulate(self, kf: Keyframe) -> List[int]:
        """Give a position to the tracks of this keyframe that have none."""
        cfg = self.cfg
        cos_stereo = np.cos(np.radians(cfg.stereo_min_parallax_deg))
        cos_mono = np.cos(np.radians(cfg.mono_min_parallax_deg))
        new_ids: List[int] = []
        for r0, tid in enumerate(kf.ids[0].tolist()):
            lm = self.landmarks[tid]
            if lm.p is not None or lm.bad:
                continue
            px0 = kf.px[0][r0]
            o0, d0 = self._ray(kf, 0, px0)

            # --- stereo camera head -------------------------------------
            r1 = kf.row1.get(tid) if self.num_cams > 1 else None
            if r1 is not None:
                px1 = kf.px[1][r1]
                o1, d1 = self._ray(kf, 1, px1)
                if float(d0 @ d1) < cos_stereo:
                    p = triangulate_rays(np.stack([o0, o1]), np.stack([d0, d1]))
                    if p is not None and self._check_point(
                            p, [(kf, 0, px0), (kf, 1, px1)]):
                        lm.p = p
                        new_ids.append(tid)
                        self.stats["landmarks_stereo"] += 1
                        continue

            # --- cam0 over time -------------------------------------------
            if cfg.stereo_only or len(lm.kfs) < 2:
                continue
            first = self.keyframes[lm.kfs[0]]
            o_f, d_f = self._ray(first, 0, first.px[0][first.row0[tid]])
            if float(d0 @ d_f) > cos_mono:
                continue  # not enough parallax yet
            views, origins, dirs = [], [], []
            for ki in lm.kfs:
                other = self.keyframes[ki]
                row = other.row0.get(tid)
                if row is None or not other.valid[0][row]:
                    continue
                px = other.px[0][row]
                o, d = self._ray(other, 0, px)
                views.append((other, 0, px))
                origins.append(o)
                dirs.append(d)
            if len(views) < 2:
                continue
            p = triangulate_rays(np.stack(origins), np.stack(dirs))
            if p is not None and self._check_point(p, views):
                lm.p = p
                new_ids.append(tid)
                self.stats["landmarks_mono"] += 1
        return new_ids

    # ------------------------------------------------------------------ window --

    def _zone(self) -> Tuple[int, int]:
        """(first keyframe in the graph, first free keyframe)."""
        k = len(self.keyframes) - 1
        first_free = max(0, k - self.cfg.free_keyframes + 1)
        start = max(0, first_free - self.cfg.fixed_keyframes)
        return start, first_free

    def _projection_factor(self, kf: Keyframe, cam: int, row: int):
        f = kf.factors[cam][row]
        if f is None:
            f = gtsam.GenericProjectionFactorCal3_S2(
                kf.px[cam][row], self._pixel_noise, X(kf.index),
                L(int(kf.ids[cam][row])), self._K[cam], self._body_P_cam[cam])
            kf.factors[cam][row] = f
        return f

    def _optimize_window(self, new_ids: List[int]) -> None:
        cfg = self.cfg
        nm = gtsam.noiseModel
        kfs = self.keyframes
        k = len(kfs) - 1
        start, first_free = self._zone()
        zone = kfs[start:]

        # --- which landmarks take part ---------------------------------------
        count: Dict[int, int] = {}
        for kf in zone:
            for c in range(self.num_cams):
                valid = kf.valid[c]
                for row, tid in enumerate(kf.ids[c].tolist()):
                    if valid[row]:
                        count[tid] = count.get(tid, 0) + 1
        active = {tid for tid, n in count.items()
                  if n >= cfg.min_observations
                  and self.landmarks[tid].p is not None and not self.landmarks[tid].bad}

        graph = gtsam.NonlinearFactorGraph()
        values = gtsam.Values()

        # --- states and their priors -------------------------------------------
        for kf in zone:
            values.insert(X(kf.index), kf.pose)
        for kf in kfs[max(start, first_free - 1):] if first_free > 0 else zone:
            values.insert(V(kf.index), kf.vel)
            values.insert(B(kf.index), kf.bias)

        if first_free == 0:
            # the very first keyframe: gravity direction from the
            # accelerometer, position and heading define the world frame
            s = np.array([cfg.init_rotation_sigma] * 3 + [1e-3] * 3)
            graph.add(gtsam.PriorFactorPose3(X(0), self._pose0, nm.Diagonal.Sigmas(s)))
            graph.add(gtsam.PriorFactorVector(
                V(0), np.zeros(3), nm.Isotropic.Sigma(3, cfg.init_velocity_sigma)))
            graph.add(gtsam.PriorFactorConstantBias(
                B(0), gtsam.imuBias.ConstantBias(),
                nm.Diagonal.Sigmas(np.array([cfg.init_accel_bias_sigma] * 3
                                            + [cfg.init_gyro_bias_sigma] * 3))))
        else:
            # tight enough to hold them, loose enough to keep the system
            # well conditioned next to one-pixel measurements
            hold_pose = nm.Diagonal.Sigmas(np.array([1e-4] * 3 + [1e-4] * 3))
            for kf in kfs[start:first_free]:
                graph.add(gtsam.PriorFactorPose3(X(kf.index), kf.pose, hold_pose))
            edge = kfs[first_free - 1]  # the state the IMU chain starts from
            graph.add(gtsam.PriorFactorVector(V(edge.index), edge.vel,
                                              nm.Isotropic.Sigma(3, 1e-3)))
            graph.add(gtsam.PriorFactorConstantBias(
                B(edge.index), edge.bias, nm.Isotropic.Sigma(6, 1e-4)))

        # --- IMU: previous state -> current state -------------------------------
        for kf in kfs[max(first_free, 1):]:
            i, j = kf.index - 1, kf.index
            graph.add(gtsam.CombinedImuFactor(X(i), V(i), X(j), V(j), B(i), B(j), kf.pim))

        # --- landmarks ----------------------------------------------------------
        num_proj = 0
        for kf in zone:
            for c in range(self.num_cams):
                valid = kf.valid[c]
                for row, tid in enumerate(kf.ids[c].tolist()):
                    if valid[row] and tid in active:
                        graph.add(self._projection_factor(kf, c, row))
                        num_proj += 1
        for tid in active:
            values.insert(L(tid), self.landmarks[tid].p)

        # --- DSO relative poses ----------------------------------------------------
        if cfg.use_dso:
            keep = []
            for a, b, factor in self._dso_factors:
                if max(a, b) < first_free:
                    continue  # both keyframes are held: nothing left to say
                keep.append((a, b, factor))
                if min(a, b) >= start:
                    graph.add(factor)
            self._dso_factors = keep

        # --- optimize ----------------------------------------------------------------
        t0 = time.perf_counter()
        params = gtsam.LevenbergMarquardtParams()
        params.setMaxIterations(cfg.max_iterations)
        params.setRelativeErrorTol(1e-4)
        params.setAbsoluteErrorTol(1e-4)
        try:
            result = gtsam.LevenbergMarquardtOptimizer(graph, values, params).optimize()
        except Exception as exc:  # an indeterminate system must not end the run
            self.stats["optimizations_failed"] += 1
            if self.stats["optimizations_failed"] <= 3:
                print(f"\nwindow optimization failed at keyframe {k} "
                      f"({type(exc).__name__}: {str(exc)[:200]}); keeping the IMU prediction")
            for tid in new_ids:  # the new landmarks are the likely cause
                self.landmarks[tid].p = None
            return
        ms = 1000.0 * (time.perf_counter() - t0)

        # --- take the result over ------------------------------------------------------
        newest_vel = np.asarray(result.atVector(V(k)))
        if (not np.isfinite(newest_vel).all()
                or np.linalg.norm(newest_vel) > cfg.max_speed
                or not np.isfinite(np.asarray(result.atPose3(X(k)).matrix())).all()):
            self.stats["results_discarded"] += 1
            for tid in new_ids:
                self.landmarks[tid].p = None
            return
        for kf in kfs[first_free:]:
            kf.pose = result.atPose3(X(kf.index))
            kf.vel = np.asarray(result.atVector(V(kf.index))).copy()
            kf.bias = result.atConstantBias(B(kf.index))
        for tid in active:
            self.landmarks[tid].p = np.asarray(result.atPoint3(L(tid))).copy()
        self._last_opt = (len(active), graph.size(), ms)

        self._remove_outliers(zone, active)

    def _remove_outliers(self, zone: List[Keyframe], active) -> None:
        """Drop observations with a large reprojection error and landmarks
        that ended up behind a camera or without support."""
        cfg = self.cfg
        support: Dict[int, int] = {}
        for kf in zone:
            for c in range(self.num_cams):
                ids = kf.ids[c]
                if len(ids) == 0:
                    continue
                rows = [r for r, tid in enumerate(ids.tolist())
                        if kf.valid[c][r] and tid in active]
                if not rows:
                    continue
                rows = np.asarray(rows, dtype=np.int64)
                p_w = np.stack([self.landmarks[int(t)].p for t in ids[rows]])
                uv, z = self._reprojection(kf, c, p_w)
                err = np.linalg.norm(uv - kf.px[c][rows], axis=1)
                bad = (z < cfg.min_depth_m) | (err > cfg.outlier_px)
                if bad.any():
                    kf.valid[c][rows[bad]] = False
                    self.stats["observations_removed"] += int(bad.sum())
                for tid in ids[rows[~bad]].tolist():
                    support[tid] = support.get(tid, 0) + 1
        for tid in active:
            if support.get(tid, 0) < cfg.min_observations:
                lm = self.landmarks[tid]
                # tracked on: it may be triangulated again from clean views
                lm.p = None
                self.stats["landmarks_removed"] += 1

    # ---------------------------------------------------------------------- DSO --

    def add_dso_edge(self, frame_a: int, frame_b: int, T_ca_cb: np.ndarray,
                     epoch: int) -> bool:
        """Relative pose of the cam0 frames of two keyframes from DSO
        (translation in DSO's unit). Returns False if it cannot be used."""
        cfg = self.cfg
        self.stats["dso_edges"] += 1
        a, b = self._frame_to_kf.get(int(frame_a)), self._frame_to_kf.get(int(frame_b))
        if not cfg.use_dso or a is None or b is None or a == b:
            self.stats["dso_edges_dropped"] += 1
            return False
        _, first_free = self._zone()
        if max(a, b) < first_free:
            self.stats["dso_edges_dropped"] += 1
            return False
        if epoch != self._dso_epoch:  # DSO started again: a new unit of length
            self._dso_epoch = epoch
            self._dso_ratios.clear()
            self.dso_scale = float("nan")

        T = np.asarray(T_ca_cb, dtype=np.float64)
        ka, kb = self.keyframes[a], self.keyframes[b]
        Xa, Xb = np.asarray(ka.pose.matrix()), np.asarray(kb.pose.matrix())
        T_est_b = np.linalg.inv(Xa) @ Xb  # body a <- body b, current estimate
        T_est_c = self._T_c_b[0] @ T_est_b @ self._T_b_c[0]
        len_dso = float(np.linalg.norm(T[:3, 3]))
        len_est = float(np.linalg.norm(T_est_c[:3, 3]))
        if len_dso > 1e-9 and len_est > cfg.dso_min_baseline_m:
            self._dso_ratios.append(len_est / len_dso)
            self.dso_scale = float(np.median(self._dso_ratios))
            self.dso_scale_history.append((kb.t_ns, self.dso_scale))

        nm = gtsam.noiseModel
        if len(self._dso_ratios) >= cfg.dso_min_scale_edges:
            T_metric = T.copy()
            T_metric[:3, 3] *= self.dso_scale
            T_b = self._T_b_c[0] @ T_metric @ self._T_c_b[0]
            st = cfg.dso_translation_sigma + cfg.dso_translation_rel_sigma * float(
                np.linalg.norm(T_metric[:3, 3]))
        else:
            # the unit is not known yet: use the rotation only
            T_b = T_est_b.copy()
            T_b[:3, :3] = self._T_b_c[0][:3, :3] @ T[:3, :3] @ self._T_c_b[0][:3, :3]
            st = 1e3
            self.stats["dso_edges_rotation_only"] += 1
        sigmas = np.array([cfg.dso_rotation_sigma] * 3 + [st] * 3)
        noise = nm.Robust.Create(nm.mEstimator.Huber.Create(cfg.dso_huber),
                                 nm.Diagonal.Sigmas(sigmas))
        self._dso_factors.append(
            (a, b, gtsam.BetweenFactorPose3(X(a), X(b), gtsam.Pose3(T_b), noise)))
        return True

    # --------------------------------------------------------------------- loops --

    def kf_index_of_frame(self, frame_id: int) -> Optional[int]:
        return self._frame_to_kf.get(int(frame_id))

    def landmarks_in_keyframe(self, kf_index: int, track_ids: np.ndarray):
        """Positions in the body frame of keyframe `kf_index` of the given
        tracks. Returns (found (N,) bool, points (N,3))."""
        kf = self.keyframes[kf_index]
        T_b_w = np.linalg.inv(np.asarray(kf.pose.matrix()))
        n = len(track_ids)
        found = np.zeros(n, dtype=bool)
        pts = np.zeros((n, 3))
        for i, tid in enumerate(np.asarray(track_ids).tolist()):
            lm = self.landmarks.get(int(tid))
            if lm is None or lm.p is None or lm.bad:
                continue
            found[i] = True
            pts[i] = T_b_w[:3, :3] @ lm.p + T_b_w[:3, 3]
        return found, pts

    def add_loop(self, kf_a: int, kf_b: int, T_a_b: np.ndarray, inliers: int = 0) -> None:
        """Loop closure: pose of body b in body a (4x4)."""
        self.loops.append((int(kf_a), int(kf_b), np.asarray(T_a_b, dtype=np.float64), inliers))
        self.stats["loops"] += 1

    # -------------------------------------------------------------------- finish --

    def _pose_graph(self, loops) -> Optional["gtsam.Values"]:
        cfg = self.cfg
        nm = gtsam.noiseModel
        graph = gtsam.NonlinearFactorGraph()
        values = gtsam.Values()
        kfs = self.keyframes
        for kf in kfs:
            values.insert(X(kf.index), kf.pose)
        graph.add(gtsam.PriorFactorPose3(
            X(0), kfs[0].pose, nm.Diagonal.Sigmas(np.array([1e-6] * 6))))
        for a, b in zip(kfs[:-1], kfs[1:]):
            rel = a.pose.between(b.pose)
            st = cfg.odom_translation_sigma + cfg.odom_translation_rel_sigma * float(
                np.linalg.norm(np.asarray(rel.translation())))
            graph.add(gtsam.BetweenFactorPose3(
                X(a.index), X(b.index), rel,
                nm.Diagonal.Sigmas(np.array([cfg.odom_rotation_sigma] * 3 + [st] * 3))))
        loop_noise = nm.Robust.Create(
            nm.mEstimator.Cauchy.Create(1.0),
            nm.Diagonal.Sigmas(np.array([cfg.loop_rotation_sigma] * 3
                                        + [cfg.loop_translation_sigma] * 3)))
        for a, b, T, _ in loops:
            graph.add(gtsam.BetweenFactorPose3(X(a), X(b), gtsam.Pose3(T), loop_noise))
        params = gtsam.LevenbergMarquardtParams()
        params.setMaxIterations(100)
        try:
            return gtsam.LevenbergMarquardtOptimizer(graph, values, params).optimize()
        except Exception as exc:
            print(f"pose graph optimization failed ({type(exc).__name__}: {str(exc)[:200]})")
            return None

    def _loop_residual(self, values, loop) -> float:
        """Disagreement of a loop with the optimized poses, in sigmas."""
        cfg = self.cfg
        a, b, T, _ = loop
        err = gtsam.Pose3(T).localCoordinates(
            values.atPose3(X(a)).between(values.atPose3(X(b))))
        err = np.asarray(err)
        return float(max(np.linalg.norm(err[:3]) / cfg.loop_rotation_sigma,
                         np.linalg.norm(err[3:]) / cfg.loop_translation_sigma))

    def finish(self) -> None:
        """Pose graph over all keyframes with the loop closures; fills
        ``Keyframe.final_pose``."""
        for kf in self.keyframes:
            kf.final_pose = np.asarray(kf.pose.matrix())
        if not self.loops or len(self.keyframes) < 2:
            return
        loops = list(self.loops)
        values = self._pose_graph(loops)
        if values is not None:
            # a wrong loop closure survives the robust loss as a large residual
            kept = [lp for lp in loops
                    if self._loop_residual(values, lp) <= self.cfg.loop_outlier_sigmas]
            self.loops_rejected = len(loops) - len(kept)
            if self.loops_rejected:
                values = self._pose_graph(kept) if kept else None
                if not kept:
                    return
        if values is None:
            return
        for kf in self.keyframes:
            kf.final_pose = np.asarray(values.atPose3(X(kf.index)).matrix())

    # ------------------------------------------------------------------- outputs --

    def online_trajectory(self):
        """(t_ns (N,), T_w_b (N,4,4)) as estimated when each frame arrived."""
        t = np.array([f.t_ns for f in self.frames], dtype=np.int64)
        T = np.stack([f.T_w_b for f in self.frames]) if self.frames else np.zeros((0, 4, 4))
        return t, T

    def final_trajectory(self):
        """(t_ns (N,), T_w_b (N,4,4)) after the last optimization: every frame
        from the final state of its keyframe and the preintegrated IMU, moved
        with its keyframe by the pose graph."""
        if self.keyframes and self.keyframes[0].final_pose is None:
            self.finish()
        t = np.zeros(len(self._frame_refs), dtype=np.int64)
        T = np.zeros((len(self._frame_refs), 4, 4))
        g = self._gravity_w
        for n, (t_ns, ki, dt, dR, dP) in enumerate(self._frame_refs):
            kf = self.keyframes[ki]
            Xk = np.asarray(kf.pose.matrix())
            rel = np.eye(4)  # frame in its keyframe (sliding-window estimate)
            if dt > 0:
                R_w = Xk[:3, :3] @ dR
                p_w = Xk[:3, 3] + kf.vel * dt + 0.5 * g * dt * dt + Xk[:3, :3] @ dP
                rel[:3, :3] = Xk[:3, :3].T @ R_w
                rel[:3, 3] = Xk[:3, :3].T @ (p_w - Xk[:3, 3])
            t[n] = t_ns
            T[n] = kf.final_pose @ rel
        return t, T

    def keyframe_states(self) -> List[dict]:
        out = []
        for kf in self.keyframes:
            out.append({
                "t_ns": kf.t_ns, "frame_id": kf.frame_id,
                "T_w_b": np.asarray(kf.pose.matrix()), "T_w_b_final": kf.final_pose,
                "vel": kf.vel, "bias_gyro": np.asarray(kf.bias.gyroscope()),
                "bias_accel": np.asarray(kf.bias.accelerometer()),
            })
        return out

    def map_points(self):
        """Landmark positions (M,3) in the final world frame and the time
        each was first seen (M,)."""
        pts, seen = [], []
        for lm in self.landmarks.values():
            if lm.p is None or lm.bad or lm.last_kf < 0:
                continue
            kf = self.keyframes[lm.last_kf]
            p = lm.p
            if kf.final_pose is not None:
                # moved with the last keyframe that saw it
                T = kf.final_pose @ np.linalg.inv(np.asarray(kf.pose.matrix()))
                p = T[:3, :3] @ p + T[:3, 3]
            pts.append(p)
            seen.append(lm.first_t_ns)
        if not pts:
            return np.zeros((0, 3)), np.zeros(0, np.int64)
        return np.stack(pts), np.asarray(seen, dtype=np.int64)
