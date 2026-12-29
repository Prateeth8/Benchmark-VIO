"""Tests that need no GPU and no dataset.

  * the filter (pymsckf) on a simulated stereo + IMU sequence with a known
    trajectory: with a cam1 measurement on the tracks that both cameras see,
    with those tracks only, and with no cam1 measurement at all;
  * the stereo geometry of the front end and the calibration conversion;
  * the ground-truth evaluation.

    python -m unittest discover -s tests -v
"""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lamaria import convert_calibration
from learned_frontend.geometry import PinholeCamera, StereoRig, imu_from_camera

HAVE_PYMSCKF = importlib.util.find_spec('pymsckf') is not None
HAVE_SCIPY = importlib.util.find_spec('scipy') is not None

# The calibration of LaMAria R_01_easy in the layout of its pinhole file
# (T_b_s = T_imu_cam, quaternion x y z w). The two cameras point 75 deg apart.
LAMARIA = {
    'cam0': {'model': 'PINHOLE', 'params': [241.6048925567284, 241.6048925567284, 382.4294238671119, 286.5297672809754],
             'resolution': {'width': 758, 'height': 572},
             'T_b_s': {'qvec': [0.7871966367212387, 0.08407781810505843, -0.05361927390966591, 0.6085863530369895],
                       'tvec': [0.01678296927310889, -0.10892921838506506, 0.07605583988186104]}},
    'cam1': {'model': 'PINHOLE', 'params': [241.3272717603338, 241.3272717603338, 380.4148899558162, 284.05204413970364],
             'resolution': {'width': 757, 'height': 569},
             'T_b_s': {'qvec': [0.9969920181758002, 0.012669053334945501, -0.07641622358987671, 0.0026403699746858265],
                       'tvec': [-0.0021144839732690456, -0.0001812898201488805, -0.0063552451861506876]}},
    'imu0': {'imu_rate': 1000.0, 'acc_noise_density': 7.8448e-4, 'gyro_noise_density': 1.7453e-4,
             'acc_bias_random_walk_sigma': 6.448e-3, 'gyro_bias_random_walk_sigma': 2.4437e-4,
             'T_b_s': {'qvec': [0.0, 0.0, 0.0, 1.0], 'tvec': [0.0, 0.0, 0.0]}},
}
GRAVITY = np.array([0.0, 0.0, -9.81])


def basalt_calibration(directory):
    source = Path(directory)/'calibration.json'
    source.write_text(json.dumps(LAMARIA))
    convert_calibration(str(source), str(Path(directory)/'calib.json'))
    return json.loads((Path(directory)/'calib.json').read_text())


def rot(axis, angle):
    """Rotation matrices (N,3,3) about a coordinate axis."""
    angle = np.atleast_1d(np.asarray(angle, dtype=np.float64))
    c, s, o, z = np.cos(angle), np.sin(angle), np.ones_like(angle), np.zeros_like(angle)
    rows = {'x': [o, z, z, z, c, -s, z, s, c], 'y': [c, z, s, z, o, z, -s, z, c],
            'z': [c, -s, z, s, c, z, z, z, o]}[axis]
    return np.stack(rows, axis=-1).reshape(-1, 3, 3)


class Simulation:
    """A device that rests for `rest` seconds and then moves on a smooth path."""

    def __init__(self, rest=2.0):
        self.rest = rest
        # initial attitude: not aligned with gravity
        self.R0 = (rot('y', 0.4) @ rot('x', -0.7))[0]

    def position(self, t):
        s = np.maximum(np.asarray(t, dtype=np.float64) - self.rest, 0.0)
        return np.stack([1.5 * (1 - np.cos(0.6 * s)), 1.0 * (1 - np.cos(0.9 * s)),
                         0.2 * (1 - np.cos(0.7 * s))], axis=-1)

    def rotation(self, t):
        """R_world_imu (N,3,3)."""
        s = np.maximum(np.atleast_1d(np.asarray(t, dtype=np.float64)) - self.rest, 0.0)
        return (rot('z', 0.5 * (1 - np.cos(0.4 * s))) @ rot('y', 0.15 * (1 - np.cos(0.5 * s)))
                @ rot('x', 0.1 * (1 - np.cos(0.3 * s))) @ self.R0)

    def imu(self, t):
        """Gyroscope [rad/s] and accelerometer [m/s^2] readings at times t (N,)."""
        t = np.asarray(t, dtype=np.float64)
        h = 1e-4
        acc_world = (self.position(t + h) - 2 * self.position(t) + self.position(t - h)) / (h * h)
        R = self.rotation(t)
        dR = (self.rotation(t + h) - self.rotation(t - h)) / (2 * h)
        W = np.transpose(R, (0, 2, 1)) @ dR  # skew matrix of the body rate
        gyro = np.stack([W[:, 2, 1], W[:, 0, 2], W[:, 1, 0]], axis=-1)
        accel = np.einsum('nji,nj->ni', R, acc_world - GRAVITY)
        return gyro, accel


def observe(camera, T_world_cam, points):
    """Normalized coordinates (N,2) of world points and whether each falls
    inside the image, at least 0.3 m in front of the camera."""
    p = (points - T_world_cam[:3, 3]) @ T_world_cam[:3, :3]
    z = np.where(p[:, 2] > 0.3, p[:, 2], 1.0)
    n = p[:, :2] / z[:, None]
    u, v = n[:, 0] * camera.fx + camera.cx, n[:, 1] * camera.fy + camera.cy
    visible = (p[:, 2] > 0.3) & (u > 4) & (u < camera.width - 5) & (v > 4) & (v < camera.height - 5)
    return n, visible


def run_filter(calibration, mode, duration=20.0, pixel_noise=0.3, options=None):
    """Feed the simulated sequence to the filter. mode: 'all' (cam1 measurement
    where cam1 sees the point), 'stereo' (those points only) or 'mono' (no cam1
    measurement at all). Returns (estimated positions, true positions,
    estimated R_world_imu, true R_world_imu, counters)."""
    import pymsckf
    rng = np.random.default_rng(7)
    sim = Simulation()
    cam0 = PinholeCamera.from_basalt_calibration(calibration, 0)
    cam1 = PinholeCamera.from_basalt_calibration(calibration, 1)
    T_i_c0, T_i_c1 = imu_from_camera(calibration, 0), imu_from_camera(calibration, 1)
    points = rng.uniform([-9, -9, -5], [12, 11, 5], size=(2500, 3))

    opts = {'noise_gyro': 0.005, 'noise_acc': 0.05, 'noise_gyro_bias': 0.001, 'noise_acc_bias': 0.01}
    opts.update(options or {})
    vio = pymsckf.Msckf(T_i_c0, T_i_c1, opts)

    imu_t = np.arange(0.0, duration + 1e-9, 1e-3)
    gyro, accel = sim.imu(imu_t)
    gyro = gyro + rng.normal(0.0, 2e-3, gyro.shape) + np.array([0.004, -0.003, 0.002])  # noise and a bias
    accel = accel + rng.normal(0.0, 2e-2, accel.shape)
    frame_t = np.arange(0.05, duration, 0.05)

    est_p, true_p, est_R, true_R = [], [], [], []
    fed = 0
    for t in frame_t:
        end = int(np.searchsorted(imu_t, t, side='right'))
        if end > fed:
            vio.feed_imu(imu_t[fed:end], gyro[fed:end], accel[fed:end])
            fed = end
        T_w_i = np.eye(4)
        T_w_i[:3, :3], T_w_i[:3, 3] = sim.rotation(t)[0], sim.position(t)
        n0, vis0 = observe(cam0, T_w_i @ T_i_c0, points)
        n1, vis1 = observe(cam1, T_w_i @ T_i_c1, points)
        sigma = pixel_noise / cam0.focal
        obs = np.concatenate([n0 + rng.normal(0.0, sigma, n0.shape), n1 + rng.normal(0.0, sigma, n1.shape)], axis=1)
        obs[~vis1, 2:] = np.nan
        if mode == 'mono':
            obs[:, 2:] = np.nan
        keep = vis0 & vis1 if mode == 'stereo' else vis0
        ids = np.nonzero(keep)[0]
        if vio.feed_features(float(t), ids.astype(np.int64), obs[ids]):
            state = vio.state()
            est_p.append(np.asarray(state['position']).copy())
            est_R.append(np.asarray(state['R_world_imu']).copy())
            true_p.append(sim.position(t))
            true_R.append(sim.rotation(t)[0])
    return np.asarray(est_p), np.asarray(true_p), np.asarray(est_R), np.asarray(true_R), vio.counters()


def aligned_errors(est_p, true_p, est_R, true_R):
    """Position RMSE [m] and largest orientation error [deg] after a rigid
    alignment of the estimate to the truth."""
    from evaluate_gt import angle_deg, umeyama
    _, R, t = umeyama(est_p, true_p, with_scale=False)
    position = np.linalg.norm(est_p @ R.T + t - true_p, axis=1)
    rotation = angle_deg(np.transpose(true_R, (0, 2, 1)) @ (R @ est_R))
    return float(np.sqrt(np.mean(position ** 2))), float(rotation.max())


@unittest.skipUnless(HAVE_PYMSCKF and HAVE_SCIPY, 'needs the pymsckf module (scripts/setup_runpod.sh native) and scipy')
class FilterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.calibration = basalt_calibration(cls.temp.name)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def check(self, mode, max_rmse_m, max_rotation_deg):
        est_p, true_p, est_R, true_R, counters = run_filter(self.calibration, mode)
        # the filter starts once one second of IMU samples is there
        self.assertGreater(len(est_p), 350)
        self.assertTrue(np.isfinite(est_p).all())
        rmse, rotation = aligned_errors(est_p, true_p, est_R, true_R)
        used, gated = counters['features_used'], counters['features_gated']
        print(f"\n  {mode}: position rmse {rmse:.3f} m, largest orientation error {rotation:.2f} deg over "
              f"{np.linalg.norm(np.diff(true_p, axis=0), axis=1).sum():.1f} m; feature tracks used {used}, "
              f"gated {gated}; stereo / cam0-only observations {counters['stereo_observations']} / "
              f"{counters['mono_observations']}")
        self.assertEqual(counters['online_resets'], 0)
        self.assertGreater(used, 4 * gated, 'most triangulated tracks must pass the gating test')
        self.assertLess(rmse, max_rmse_m)
        self.assertLess(rotation, max_rotation_deg)
        return counters

    def test_stereo_where_visible(self):
        counters = self.check('all', 0.10, 2.0)
        self.assertGreater(counters['stereo_observations'], 0)
        self.assertGreater(counters['mono_observations'], 0)

    def test_stereo_tracks_only(self):
        counters = self.check('stereo', 0.15, 2.0)
        self.assertEqual(counters['mono_observations'], 0)

    def test_without_cam1(self):
        counters = self.check('mono', 0.30, 3.0)
        self.assertEqual(counters['stereo_observations'], 0)

    def test_rejects_bad_input(self):
        import pymsckf
        T_i_c0, T_i_c1 = imu_from_camera(self.calibration, 0), imu_from_camera(self.calibration, 1)
        with self.assertRaises(ValueError):
            pymsckf.Msckf(T_i_c0, T_i_c1, {'no_such_option': 1.0})
        with self.assertRaises(ValueError):
            pymsckf.Msckf(2.0 * T_i_c0, T_i_c1, {})
        vio = pymsckf.Msckf(T_i_c0, T_i_c1, {})
        vio.feed_imu(np.array([0.0, 0.001]), np.zeros((2, 3)), np.tile([0.0, 0.0, 9.81], (2, 1)))
        with self.assertRaises(ValueError):  # time goes back
            vio.feed_imu(np.array([0.0005]), np.zeros((1, 3)), np.zeros((1, 3)))
        # not initialized yet: the frame is ignored
        self.assertFalse(vio.feed_features(0.001, np.array([1], dtype=np.int64), np.array([[0.1, 0.1, np.nan, np.nan]])))


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.calibration = basalt_calibration(self.temp.name)
        self.rig = StereoRig.from_basalt_calibration(self.calibration)

    def tearDown(self):
        self.temp.cleanup()

    def test_calibration_conversion(self):
        v = self.calibration['value0']
        self.assertEqual(v['resolution'], [[758, 572], [757, 569]])
        self.assertAlmostEqual(v['T_imu_cam'][0]['qw'], 0.6085863530369895)
        self.assertEqual(v['accel_noise_std'], [1.6e-2] * 3)  # the 'tuned' model of Basalt-VIO-Kosha
        self.assertAlmostEqual(self.rig.baseline, 0.1377, places=3)
        self.assertAlmostEqual(self.rig.optical_axis_angle_deg(), 75.0, delta=3.0)

    def test_stereo_check(self):
        rng = np.random.default_rng(1)
        # points in front of both cameras, expressed in cam0
        p0 = rng.uniform([-3, -3, 0.5], [3, 3, 8], size=(4000, 3))
        p1 = (p0 - self.rig.t) @ self.rig.R  # R^T (p0 - t)
        px0 = np.stack([p0[:, 0] / p0[:, 2] * self.rig.cam0.fx + self.rig.cam0.cx,
                        p0[:, 1] / p0[:, 2] * self.rig.cam0.fy + self.rig.cam0.cy], axis=1)
        front = p1[:, 2] > 0.2
        px0, p0, p1 = px0[front], p0[front], p1[front]
        self.assertGreater(len(p0), 100)
        px1 = np.stack([p1[:, 0] / p1[:, 2] * self.rig.cam1.fx + self.rig.cam1.cx,
                        p1[:, 1] / p1[:, 2] * self.rig.cam1.fy + self.rig.cam1.cy], axis=1)
        self.assertLess(self.rig.epipolar_error(px0, px1).max(), 1e-9)
        d0, d1 = self.rig.depths(px0, px1)
        np.testing.assert_allclose(d0, np.linalg.norm(p0, axis=1), rtol=1e-6)
        np.testing.assert_allclose(d1, np.linalg.norm(p1, axis=1), rtol=1e-6)
        self.assertTrue(self.rig.inliers(px0, px1, 0.005, 0.1).all())
        # A match 80 px off its epipolar line fails. The line of a cam0 point in
        # cam1 is l . b1 = 0 with l = E^T b0; where l has a clear component in
        # the image plane, moving along it leaves the line.
        line = self.rig.cam0.bearings(px0) @ self.rig.E
        clear = np.linalg.norm(line[:, :2], axis=1) > 0.3
        self.assertGreater(clear.sum(), 50)
        shift = line[clear, :2] / np.linalg.norm(line[clear, :2], axis=1, keepdims=True)
        self.assertFalse(self.rig.inliers(px0[clear], px1[clear] + 80.0 * shift, 0.005, 0.1).any())

    def test_normalize(self):
        cam = self.rig.cam0
        np.testing.assert_allclose(cam.normalize([[cam.cx, cam.cy], [cam.cx + cam.fx, cam.cy - cam.fy]]),
                                   [[0.0, 0.0], [1.0, -1.0]], atol=1e-12)
        self.assertTrue(np.isnan(cam.normalize([[np.nan, np.nan]])).all())


@unittest.skipUnless(HAVE_SCIPY, 'needs scipy')
class EvaluationTests(unittest.TestCase):
    def test_rigidly_moved_trajectory_has_no_error(self):
        from scipy.spatial.transform import Rotation
        from evaluate_gt import evaluate
        t = np.arange(0, 400) * 50_000_000 + 1_000_000_000
        s = np.arange(0, 400) * 0.05
        p = np.stack([np.cos(0.3 * s), np.sin(0.2 * s), 0.1 * s], axis=1)
        q = Rotation.from_euler('zyx', np.stack([0.2 * s, 0.1 * np.sin(s), 0.05 * s], axis=1)).as_quat()
        move = Rotation.from_euler('zyx', [1.0, 0.3, -0.4])
        gt = (t, p @ move.as_matrix().T + [3.0, -2.0, 1.0], (move * Rotation.from_quat(q)).as_quat())
        result = evaluate((t, p, q), gt)
        self.assertLess(result['metrics']['ATE']['rmse'], 1e-9)
        self.assertLess(result['metrics']['APE_rotation']['max'], 1e-5)
        self.assertLess(result['metrics']['RTE']['rmse'], 1e-9)
        self.assertEqual(result['matched'], 400)
        # a scaled estimate: the similarity alignment reports the scale
        scaled = evaluate((t, 0.5 * p, q), gt, align='sim3')
        self.assertAlmostEqual(scaled['scale'], 2.0, places=6)


if __name__ == '__main__':
    unittest.main()
