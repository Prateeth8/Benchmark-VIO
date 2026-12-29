"""Visual-inertial back end on a GTSAM factor graph.

Variables, per keyframe k:  pose X(k) (world <- IMU), velocity V(k), IMU
biases B(k); per landmark:   a 3D point L(track id) in the world frame.

Factors:
  * CombinedImuFactor between the previous state (X, V, B)(k-1) and the
    current state (X, V, B)(k): IMU preintegration with the bias random walk;
  * GenericProjectionFactor (pinhole, robust Huber loss) between a pose and a
    landmark, one per camera that sees the landmark. A cam1 factor carries the
    cam1 extrinsics, so a stereo pair fixes the depth through the baseline;
  * priors on the first state (they fix position and heading and say how well
    the attitude, the velocity and the biases are known at the start).

Landmarks are created by triangulation: from the stereo head as soon as a
track is seen by both cameras, otherwise from several keyframes once the rays
enclose enough parallax.

The graph is a fixed-lag smoother (GTSAM's IncrementalFixedLagSmoother, iSAM2,
or its BatchFixedLagSmoother): states older
than `lag` keyframes, and landmarks not seen for that long, are marginalized
into a linear prior on the remaining variables. Loop closures therefore do not
enter this graph; they go into the pose graph (pose_graph.py) built on top of
the keyframe poses, as in LDSO.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import gtsam
import numpy as np
from gtsam.symbol_shorthand import B, L, V, X

from . import gtsam_compat
from .calibration import Rig
from .imu import GRAVITY


@dataclass
class BackendConfig:
    lag: int = 12  # keyframes kept behind the newest one
    # A landmark is marginalized this many keyframes after its last
    # observation, well before the keyframes that saw it. Its information then
    # becomes a small factor on those poses. (If landmarks stayed as long as
    # the states, removing a state would tie all its landmarks together in one
    # dense prior, which is several times slower.)
    landmark_grace: int = 1
    smoother: str = "incremental"  # "incremental" (iSAM2) or "batch" (Levenberg-Marquardt)
    lm_max_iterations: int = 8
    isam_relinearize_threshold: float = 0.05

    # image measurements
    pixel_sigma: float = 1.0  # learned keypoints are less precise than KLT
    huber_px: float = 2.0
    gate_px: float = 12.0  # against the IMU-predicted pose, before adding
    outlier_px: float = 5.0  # after the optimization
    max_strikes: int = 2  # outlier observations before a landmark is retired

    # landmark creation
    min_depth_m: float = 0.15
    max_depth_m: float = 80.0
    stereo_min_parallax_deg: float = 0.4  # about 20 m with a 14 cm baseline
    mono_min_parallax_deg: float = 2.0
    mono_min_keyframes: int = 2  # optimized keyframes needed without stereo
    init_max_reproj_px: float = 3.0
    use_mono_landmarks: bool = True

    # priors on the first state
    prior_rot_sigma: float = 0.05  # rad; attitude comes from the accelerometer
    prior_pos_sigma: float = 1e-3  # m
    prior_vel_sigma: float = 1.0  # m/s around zero
    prior_acc_bias_sigma: float = 0.2  # m/s^2 (raw, uncorrected IMU samples)
    prior_gyro_bias_sigma: float = 0.02  # rad/s
    integration_sigma: float = 1e-4


@dataclass
class KeyframeState:
    index: int
    t_ns: int
    T_w_b: np.ndarray  # 4x4
    vel: np.ndarray  # (3,)
    bias_acc: np.ndarray  # (3,)
    bias_gyro: np.ndarray  # (3,)

    def nav_state(self) -> gtsam.NavState:
        return gtsam.NavState(gtsam.Pose3(self.T_w_b), self.vel)

    def bias(self) -> gtsam.imuBias.ConstantBias:
        return gtsam.imuBias.ConstantBias(self.bias_acc, self.bias_gyro)


@dataclass
class UpdateInfo:
    observations: int = 0  # projection factors added
    new_landmarks: int = 0
    new_stereo: int = 0  # of those: triangulated from the stereo head
    active_landmarks: int = 0
    gated: int = 0
    outliers: int = 0
    reset: bool = False
    ms: float = 0.0


def triangulate(origins: np.ndarray, dirs: np.ndarray) -> Optional[np.ndarray]:
    """Point closest to a set of rays (origins (M,3), unit directions (M,3)):
    the minimizer of sum |(I - d d^T)(p - o)|^2."""
    A = len(dirs) * np.eye(3) - dirs.T @ dirs
    b = origins.sum(axis=0) - dirs.T @ np.einsum("ij,ij->i", dirs, origins)
    if abs(np.linalg.det(A)) < 1e-9:
        return None
    return np.linalg.solve(A, b)


class VioBackend:
    def __init__(self, rig: Rig, cfg: Optional[BackendConfig] = None):
        self.rig = rig
        self.cfg = cfg or BackendConfig()
        cfg = self.cfg

        n = rig.imu_noise
        p = gtsam_compat.imu_params(GRAVITY)
        eye = np.eye(3)
        p.setAccelerometerCovariance(eye * n["accelerometer_noise_density"] ** 2)
        p.setGyroscopeCovariance(eye * n["gyroscope_noise_density"] ** 2)
        p.setIntegrationCovariance(eye * cfg.integration_sigma ** 2)
        p.setBiasAccCovariance(eye * n["accelerometer_random_walk"] ** 2)
        p.setBiasOmegaCovariance(eye * n["gyroscope_random_walk"] ** 2)
        self.imu_params = p

        self.cal = [gtsam.Cal3_S2(fx, fy, 0.0, cx, cy) for fx, fy, cx, cy in rig.K]
        self.body_P_cam = [gtsam.Pose3(T) for T in rig.T_b_c]
        self.pixel_noise = gtsam.noiseModel.Robust.Create(
            gtsam.noiseModel.mEstimator.Huber.Create(cfg.huber_px / cfg.pixel_sigma),
            gtsam.noiseModel.Isotropic.Sigma(2, cfg.pixel_sigma),
        )

        self.smoother = self._new_smoother()
        self.states: Dict[int, KeyframeState] = {}  # every keyframe so far
        self.newest = -1
        self.landmarks: Dict[int, np.ndarray] = {}  # active: track id -> xyz (world)
        self._lm_last: Dict[int, int] = {}  # track id -> keyframe of last factor
        self._lm_count: Dict[int, int] = {}  # track id -> number of factors
        self._strikes: Dict[int, int] = {}
        self._dead: set = set()
        # tracks without a landmark yet: id -> [(keyframe, px0, px1 or None)]
        self._pending: Dict[int, List[Tuple[int, np.ndarray, Optional[np.ndarray]]]] = {}
        # keyframe -> per camera (R world<-cam, camera centre), for the window
        self._cams: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {}
        self._fc = [(np.array([fx, fy]), np.array([cx, cy])) for fx, fy, cx, cy in rig.K]
        self.map_points: List[np.ndarray] = []  # landmarks that left the window
        self.num_resets = 0
        self.total_landmarks = 0
        self.total_stereo_landmarks = 0

    # ------------------------------------------------------------- helpers --

    def _new_smoother(self):
        if self.cfg.smoother == "incremental":
            params = gtsam.ISAM2Params()
            params.setRelinearizeThreshold(self.cfg.isam_relinearize_threshold)
            params.relinearizeSkip = 1
            return gtsam_compat.IncrementalFixedLagSmoother(float(self.cfg.lag), params)
        if self.cfg.smoother != "batch":
            raise ValueError(f"unknown smoother {self.cfg.smoother!r}")
        params = gtsam.LevenbergMarquardtParams()
        params.setMaxIterations(self.cfg.lm_max_iterations)
        return gtsam_compat.BatchFixedLagSmoother(float(self.cfg.lag), params)

    def _landmark_stamp(self, k: int) -> float:
        """Smoother timestamp of a landmark last seen at keyframe k: it is
        marginalized once the newest keyframe is past k + landmark_grace."""
        return float(k - self.cfg.lag + self.cfg.landmark_grace)

    def make_pim(self, state: Optional[KeyframeState] = None):
        bias = state.bias() if state is not None else gtsam.imuBias.ConstantBias()
        return gtsam.PreintegratedCombinedMeasurements(self.imu_params, bias)

    def _project(self, T_w_b: np.ndarray, cam: int, pts_w: np.ndarray):
        """World points (N,3) -> pixels (N,2), depth (N,)."""
        T_c_w = np.linalg.inv(T_w_b @ self.rig.T_b_c[cam])
        pc = pts_w @ T_c_w[:3, :3].T + T_c_w[:3, 3]
        px, _ = self.rig.project(cam, pc)
        return px, pc[:, 2]

    def _factor(self, k: int, track: int, cam: int, px: np.ndarray):
        return gtsam.GenericProjectionFactorCal3_S2(
            np.asarray(px, dtype=np.float64), self.pixel_noise, X(k), L(track),
            self.cal[cam], self.body_P_cam[cam])

    def _store(self, k: int, t_ns: int, pose: gtsam.Pose3, vel, bias) -> KeyframeState:
        s = KeyframeState(index=k, t_ns=int(t_ns), T_w_b=pose.matrix(),
                          vel=np.asarray(vel, dtype=np.float64).copy(),
                          bias_acc=np.asarray(bias.accelerometer()).copy(),
                          bias_gyro=np.asarray(bias.gyroscope()).copy())
        self.states[k] = s
        self._cams[k] = [((s.T_w_b @ T)[:3, :3], (s.T_w_b @ T)[:3, 3]) for T in self.rig.T_b_c]
        return s

    def window(self) -> range:
        """Keyframes whose states are still variables of the smoother."""
        return range(max(0, self.newest - self.cfg.lag), self.newest + 1)

    # ---------------------------------------------------------- first state --

    def initialize(self, t_ns: int, R_w_b: np.ndarray, obs) -> KeyframeState:
        """First keyframe: position at the origin, attitude from gravity,
        velocity and biases unknown (zero with wide priors)."""
        cfg = self.cfg
        pose = gtsam.Pose3(gtsam.Rot3(R_w_b), np.zeros(3))
        bias = gtsam.imuBias.ConstantBias()
        graph = gtsam.NonlinearFactorGraph()
        values = gtsam.Values()
        self._add_priors(graph, 0, pose, np.zeros(3), bias,
                         cfg.prior_rot_sigma, cfg.prior_pos_sigma, cfg.prior_vel_sigma,
                         cfg.prior_acc_bias_sigma, cfg.prior_gyro_bias_sigma)
        values.insert(X(0), pose)
        values.insert(V(0), np.zeros(3))
        values.insert(B(0), bias)
        self.smoother.update(graph, values,
                             gtsam_compat.key_timestamps({X(0): 0.0, V(0): 0.0, B(0): 0.0}))
        self.newest = 0
        self._remember(0, obs)
        return self._store(0, t_ns, pose, np.zeros(3), bias)

    @staticmethod
    def _add_priors(graph, k, pose, vel, bias, s_rot, s_pos, s_vel, s_ba, s_bg):
        graph.add(gtsam.PriorFactorPose3(
            X(k), pose, gtsam.noiseModel.Diagonal.Sigmas(np.array([s_rot] * 3 + [s_pos] * 3))))
        graph.add(gtsam.PriorFactorVector(
            V(k), np.asarray(vel, dtype=np.float64), gtsam.noiseModel.Isotropic.Sigma(3, s_vel)))
        graph.add(gtsam.PriorFactorConstantBias(
            B(k), bias, gtsam.noiseModel.Diagonal.Sigmas(np.array([s_ba] * 3 + [s_bg] * 3))))

    def _remember(self, k: int, obs) -> None:
        """Keep the observations of tracks that have no landmark yet."""
        ids0, pts0, ids1, pts1 = obs
        second = {int(i): p for i, p in zip(ids1, pts1)}
        for i, p in zip(ids0, pts0):
            i = int(i)
            if i in self.landmarks or i in self._dead:
                continue
            self._pending.setdefault(i, []).append((k, np.asarray(p, dtype=np.float64),
                                                    second.get(i)))

    # ------------------------------------------------------ landmark start --

    def _try_triangulate(self, k: int, track: int, T_pred: np.ndarray, px_now, oldest: int):
        """Triangulate a pending track from the keyframes before k (their
        poses are optimized). Returns (point, used stereo) or None."""
        cfg = self.cfg
        views = [(j, p0, p1) for j, p0, p1 in self._pending[track] if oldest <= j < k]
        if not views:
            return None
        stereo = any(p1 is not None for _, _, p1 in views)
        keyframes = {j for j, _, _ in views}
        if not stereo and (not cfg.use_mono_landmarks or len(keyframes) < cfg.mono_min_keyframes):
            return None

        cams, pxs, rot, origins = [], [], [], []
        for j, p0, p1 in views:
            for cam, px in ((0, p0), (1, p1)):
                if px is None:
                    continue
                R, c = self._cams[j][cam]
                cams.append(cam)
                pxs.append(px)
                rot.append(R)
                origins.append(c)
        cams = np.asarray(cams)
        pxs = np.asarray(pxs)
        rot = np.asarray(rot)  # (M,3,3) world <- camera
        origins = np.asarray(origins)
        f = np.array([self._fc[c][0] for c in cams])
        c0 = np.array([self._fc[c][1] for c in cams])
        bearing = np.concatenate([(pxs - c0) / f, np.ones((len(pxs), 1))], axis=1)
        dirs = np.einsum("nij,nj->ni", rot, bearing)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

        min_parallax = cfg.stereo_min_parallax_deg if stereo else cfg.mono_min_parallax_deg
        # cheap test first: rays that are almost parallel cannot give a depth
        if (dirs @ dirs.T).min() > np.cos(np.radians(0.5 * min_parallax)):
            return None
        point = triangulate(origins, dirs)
        if point is None:
            return None

        to_point = point[None] - origins
        dist = np.linalg.norm(to_point, axis=1)
        if dist.min() < cfg.min_depth_m or dist.max() > cfg.max_depth_m:
            return None
        u = to_point / dist[:, None]
        if (u @ u.T).min() > np.cos(np.radians(min_parallax)):
            return None
        pc = np.einsum("nji,nj->ni", rot, to_point)  # in each camera frame
        if pc[:, 2].min() < cfg.min_depth_m:
            return None
        err = np.linalg.norm(f * pc[:, :2] / pc[:, 2:3] + c0 - pxs, axis=1)
        if err.max() > cfg.init_max_reproj_px:
            return None
        proj, depth = self._project(T_pred, 0, point[None])
        if depth[0] < cfg.min_depth_m or np.linalg.norm(proj[0] - px_now) > cfg.gate_px:
            return None
        return point, stereo

    # -------------------------------------------------------------- update --

    def add_keyframe(self, t_ns: int, pim, obs) -> Tuple[KeyframeState, UpdateInfo]:
        """pim: IMU preintegration from the previous keyframe to this one.
        obs: (ids0, pts0, ids1, pts1), the tracks seen by cam0 and cam1."""
        t_start = time.perf_counter()
        cfg = self.cfg
        k = self.newest + 1
        prev = self.states[k - 1]
        info = UpdateInfo()

        predicted = pim.predict(prev.nav_state(), prev.bias())
        T_pred = predicted.pose().matrix()

        graph = gtsam.NonlinearFactorGraph()
        values = gtsam.Values()
        stamps = {X(k): float(k), V(k): float(k), B(k): float(k)}
        imu_factor = gtsam.CombinedImuFactor(X(k - 1), V(k - 1), X(k), V(k), B(k - 1), B(k), pim)
        graph.add(imu_factor)
        values.insert(X(k), predicted.pose())
        values.insert(V(k), predicted.velocity())
        values.insert(B(k), prev.bias())

        ids0, pts0, ids1, pts1 = obs
        ids0 = np.asarray(ids0, dtype=np.int64)
        pts0 = np.asarray(pts0, dtype=np.float64).reshape(-1, 2)
        second = {int(i): np.asarray(p, dtype=np.float64) for i, p in zip(ids1, pts1)}
        # states that stay in the window after this update
        oldest = max(0, k - cfg.lag + 1)

        # --- landmarks that exist: gate against the predicted pose ---------
        new_obs: List[Tuple[int, int, np.ndarray]] = []  # (track, cam, px) at keyframe k
        known = [n for n, i in enumerate(ids0) if int(i) in self.landmarks]
        if known:
            tracks = [int(ids0[n]) for n in known]
            pts_w = np.array([self.landmarks[i] for i in tracks])
            proj0, depth0 = self._project(T_pred, 0, pts_w)
            err0 = np.linalg.norm(proj0 - pts0[known], axis=1)
            if self.rig.num_cams > 1:
                proj1, depth1 = self._project(T_pred, 1, pts_w)
            for m, track in enumerate(tracks):
                if depth0[m] < cfg.min_depth_m or err0[m] > cfg.gate_px:
                    info.gated += 1
                    continue
                new_obs.append((track, 0, pts0[known[m]]))
                p1 = second.get(track)
                if p1 is not None:
                    if depth1[m] > cfg.min_depth_m and np.linalg.norm(proj1[m] - p1) <= cfg.gate_px:
                        new_obs.append((track, 1, p1))
                    else:
                        info.gated += 1
        for track, cam, px in new_obs:
            graph.add(self._factor(k, track, cam, px))
            stamps[L(track)] = self._landmark_stamp(k)
            self._lm_last[track] = k
            self._lm_count[track] = self._lm_count.get(track, 0) + 1

        # --- new landmarks from the pending tracks --------------------------
        self._remember(k, obs)
        for n, track in enumerate(ids0):
            track = int(track)
            if track not in self._pending or track in self.landmarks:
                continue
            found = self._try_triangulate(k, track, T_pred, pts0[n], oldest)
            if found is None:
                continue
            point, stereo = found
            values.insert(L(track), point)
            count = 0
            for j, p0, p1 in self._pending.pop(track):
                if j < oldest:
                    continue
                graph.add(self._factor(j, track, 0, p0))
                count += 1
                if p1 is not None:
                    graph.add(self._factor(j, track, 1, p1))
                    count += 1
                if j == k:
                    new_obs.append((track, 0, p0))
                    if p1 is not None:
                        new_obs.append((track, 1, p1))
            stamps[L(track)] = self._landmark_stamp(k)
            self.landmarks[track] = point
            self._lm_last[track] = k
            self._lm_count[track] = count
            info.new_landmarks += 1
            info.new_stereo += int(stereo)
        info.observations = graph.size() - 1
        self.total_landmarks += info.new_landmarks
        self.total_stereo_landmarks += info.new_stereo

        # --- optimize --------------------------------------------------------
        try:
            self.smoother.update(graph, values, gtsam_compat.key_timestamps(stamps))
            estimate = self.smoother.calculateEstimate()
        except Exception as exc:  # indeterminate system, cheirality, ...
            print(f"back end: update of keyframe {k} failed ({type(exc).__name__}: "
                  f"{str(exc).splitlines()[0][:120]}); restarting the window")
            estimate = self._restart(k, imu_factor, predicted, prev)
            info.reset = True
            new_obs = []
        self.newest = k

        # --- read the window back ---------------------------------------------
        for j in self.window():
            if estimate.exists(X(j)):
                self._store(j, self.states[j].t_ns if j in self.states else t_ns,
                            estimate.atPose3(X(j)), estimate.atVector(V(j)),
                            estimate.atConstantBias(B(j)))
        expired = []
        for track in self.landmarks:
            key = L(track)
            if self._lm_last[track] < k - cfg.landmark_grace or not estimate.exists(key):
                expired.append(track)
            else:
                self.landmarks[track] = np.asarray(estimate.atPoint3(key))
        for track in expired:
            self._retire(track)

        # --- observations of this keyframe that do not fit ---------------------
        if new_obs:
            T_k = self.states[k].T_w_b
            for cam in range(self.rig.num_cams):
                sel = [(t, px) for t, c, px in new_obs if c == cam and t in self.landmarks]
                if not sel:
                    continue
                pts_w = np.array([self.landmarks[t] for t, _ in sel])
                proj, depth = self._project(T_k, cam, pts_w)
                err = np.linalg.norm(proj - np.array([px for _, px in sel]), axis=1)
                for (track, _), e, d in zip(sel, err, depth):
                    if e > cfg.outlier_px or d < cfg.min_depth_m:
                        info.outliers += 1
                        self._strikes[track] = self._strikes.get(track, 0) + 1
            for track, strikes in list(self._strikes.items()):
                if strikes >= cfg.max_strikes and track in self.landmarks:
                    # no further factors; the smoother marginalizes it later
                    self._dead.add(track)
                    del self.landmarks[track]
                    self._lm_last.pop(track, None)
                    self._lm_count.pop(track, None)
                    del self._strikes[track]

        # forget pending observations that left the window
        self._cams.pop(k - cfg.lag - 2, None)
        if k % 5 == 0:
            for track in list(self._pending):
                kept = [v for v in self._pending[track] if v[0] >= oldest]
                if kept and kept[-1][0] >= k - 1:
                    self._pending[track] = kept
                else:
                    del self._pending[track]  # the track has ended

        info.active_landmarks = len(self.landmarks)
        info.ms = 1000.0 * (time.perf_counter() - t_start)
        return self.states[k], info

    def _retire(self, track: int) -> None:
        point = self.landmarks.pop(track, None)
        if point is not None and self._lm_count.get(track, 0) >= 3 \
                and self._strikes.get(track, 0) == 0:
            self.map_points.append(point)
        self._dead.add(track)
        self._lm_last.pop(track, None)
        self._lm_count.pop(track, None)
        self._strikes.pop(track, None)

    def _restart(self, k: int, imu_factor, predicted, prev: KeyframeState):
        """Start a new window at keyframe k-1 after a failed update. The last
        good state becomes the prior; landmarks are triangulated again."""
        self.num_resets += 1
        for track in list(self.landmarks):
            self._retire(track)
        self._dead.clear()
        self._strikes.clear()
        self._pending = {t: [v for v in views if v[0] >= k]
                         for t, views in self._pending.items()}
        self._pending = {t: v for t, v in self._pending.items() if v}

        self.smoother = self._new_smoother()
        graph = gtsam.NonlinearFactorGraph()
        values = gtsam.Values()
        self._add_priors(graph, k - 1, gtsam.Pose3(prev.T_w_b), prev.vel, prev.bias(),
                         0.01, 1e-3, 0.1, 0.05, 0.005)
        graph.add(imu_factor)
        values.insert(X(k - 1), gtsam.Pose3(prev.T_w_b))
        values.insert(V(k - 1), prev.vel)
        values.insert(B(k - 1), prev.bias())
        values.insert(X(k), predicted.pose())
        values.insert(V(k), predicted.velocity())
        values.insert(B(k), prev.bias())
        stamps = {X(k - 1): float(k - 1), V(k - 1): float(k - 1), B(k - 1): float(k - 1),
                  X(k): float(k), V(k): float(k), B(k): float(k)}
        self.smoother.update(graph, values, gtsam_compat.key_timestamps(stamps))
        return self.smoother.calculateEstimate()

    # ------------------------------------------------------------- queries --

    def finish(self) -> None:
        """Move the landmarks still in the window to the map."""
        for track in list(self.landmarks):
            self._retire(track)

    def landmarks_in_body(self, k: int, track_ids: np.ndarray):
        """Active landmarks among `track_ids`, in the body frame of keyframe k.
        Returns (index into track_ids (M,), points (M,3))."""
        idx = [n for n, t in enumerate(track_ids) if int(t) in self.landmarks]
        if not idx:
            return np.zeros(0, dtype=np.int64), np.zeros((0, 3))
        pts_w = np.array([self.landmarks[int(track_ids[n])] for n in idx])
        T_b_w = np.linalg.inv(self.states[k].T_w_b)
        return np.asarray(idx, dtype=np.int64), pts_w @ T_b_w[:3, :3].T + T_b_w[:3, 3]
