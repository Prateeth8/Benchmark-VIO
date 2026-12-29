"""Tests of the parts around the DISK + LightGlue + MAGSAC++ front end that need
no GPU: track files, the Kosha-layout input preparer, the policy rules, the
track audit of the runner and the ground-truth evaluation."""
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
sys.path.insert(0, str(ROOT))
from common import digest, read_policy
from learned_frontend.tracks_io import RECORD, read_tracks, write_tracks
from prepare_lamaria_input import correct_imu, prepare
from run_sequence import check_tracks

HAVE_SCIPY = importlib.util.find_spec('scipy') is not None
HAVE_CV2 = importlib.util.find_spec('cv2') is not None
POLICY = ROOT/'configs/disk_lightglue.json'
TEMPLATE = ROOT/'native/calibration_template.json'


def make_sequence(root, images=6, imu_before=2, imu_after=2):
    """Kosha layout: 20 Hz images from t = 1 s, 1 kHz IMU around them."""
    seq = root/'R_99_test'
    (seq/'cam0/data').mkdir(parents=True)
    (seq/'imu0').mkdir()
    stamps = [1_000_000_000 + 50_000_000 * i for i in range(images)]
    (seq/'cam0/data.csv').write_text('#timestamp [ns],filename\n' + ''.join(f'{t},{t}.png\n' for t in stamps))
    for t in stamps:
        (seq/'cam0/data'/f'{t}.png').write_bytes(b'image')
    first = stamps[imu_before] - 500_000 if imu_before else stamps[0] - 5_000_000
    last = stamps[-1 - imu_after] + 500_000 if imu_after else stamps[-1] + 5_000_000
    rows = ['#timestamp [ns],w_x,w_y,w_z,a_x,a_y,a_z']
    rows += [f'{t},0.01,0.02,0.03,0.1,9.8,0.2' for t in range(first, last + 1, 1_000_000)]
    rows.append(rows[-1])  # a repeated timestamp
    (seq/'imu0/data.csv').write_text('\n'.join(rows) + '\n')
    (seq/'calibration.json').write_text(json.dumps({
        'cam0': {'model': 'PINHOLE', 'params': [240., 241., 320., 240.],
                 'resolution': {'width': 640, 'height': 480},
                 'T_b_s': {'qvec': [0., 0., 0.6, 0.8], 'tvec': [0.1, 0.2, 0.3]}},
        'cam1': {'model': 'PINHOLE', 'params': [1., 1., 1., 1.],
                 'resolution': {'width': 640, 'height': 480},
                 'T_b_s': {'qvec': [0., 0., 0., 1.], 'tvec': [9., 9., 9.]}},
        'imu0': {'imu_rate': 1000., 'acc_noise_density': 8e-4, 'gyro_noise_density': 1e-4,
                 'acc_bias_random_walk_sigma': 2.4e-3, 'gyro_bias_random_walk_sigma': 6.4e-4,
                 'T_b_s': {'qvec': [0., 0., 0., 1.], 'tvec': [0., 0., 0.]}}}))
    return seq, stamps


class TrackFileTests(unittest.TestCase):
    def test_records_match_the_native_layout(self):
        with tempfile.TemporaryDirectory() as temp:
            n = write_tracks(temp, 123, [7, 9], [[1.5, 2.5], [640.25, 0.]])
            raw = (Path(temp)/'123.bin').read_bytes()
            self.assertEqual(n, 2)
            self.assertEqual(RECORD.itemsize, 16)
            self.assertEqual(list(struct.iter_unpack('<iiff', raw)), [(7, 0, 1.5, 2.5), (9, 0, 640.25, 0.)])
            back = read_tracks(Path(temp)/'123.bin')
            self.assertEqual(back['id'].tolist(), [7, 9])
            self.assertEqual(write_tracks(temp, 124, [], np.zeros((0, 2))), 0)
            self.assertEqual((Path(temp)/'124.bin').read_bytes(), b'')

    def test_invalid_tracks_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            for ids, points in (([1, 1], [[0, 0], [1, 1]]), ([-1], [[0, 0]]), ([2 ** 31], [[0, 0]]),
                                ([1], [[float('nan'), 0]]), ([1, 2], [[0, 0]])):
                with self.assertRaises(ValueError):
                    write_tracks(temp, 1, ids, points)


class PolicyTests(unittest.TestCase):
    def test_release_and_benchmark_policies_load(self):
        self.assertNotIn('frontend', read_policy(ROOT/'configs/mono.json'))
        self.assertEqual(read_policy(POLICY)['frontend'], 'disk_lightglue')
        self.assertEqual(read_policy(ROOT/'configs/klt_reference.json')['frontend'], 'native_klt')

    def test_benchmark_policies_differ_only_in_the_front_end(self):
        learned, reference = read_policy(POLICY), read_policy(ROOT/'configs/klt_reference.json')
        for key in ('imu_noise', 'subtract_imu_timestamp_ns', 'threads', 'camera', 'imu'):
            self.assertEqual(learned[key], reference[key])
        self.assertEqual(reference['environment'], read_policy(ROOT/'configs/mono.json')['environment'])
        self.assertEqual({k for k in learned['environment'] if learned['environment'][k] != reference['environment'][k]},
                         {'BASALT_FIXED_TEMPLATE'})

    def test_unrectified_imu_needs_a_benchmark_policy(self):
        policy = json.loads((ROOT/'configs/mono.json').read_text())
        policy['factory_rectification'] = False
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'policy.json'
            path.write_text(json.dumps(policy))
            with self.assertRaisesRegex(ValueError, 'factory IMU rectification'):
                read_policy(path)
            path.write_text(json.dumps(dict(policy, factory_rectification=True, frontend='other')))
            with self.assertRaisesRegex(ValueError, 'Unknown front end'):
                read_policy(path)


class PrepareTests(unittest.TestCase):
    def test_kosha_layout_gives_a_one_camera_view(self):
        with tempfile.TemporaryDirectory() as temp:
            seq, stamps = make_sequence(Path(temp))
            out = Path(temp)/'input'
            manifest = prepare(seq, out, POLICY, TEMPLATE)
            # two images before and two after the IMU recording are left out
            kept = [int(t) for t in (out/'image_timestamps_ns.txt').read_text().split()]
            self.assertEqual(kept, stamps[2:-2])
            self.assertEqual(manifest['images'], 2)
            self.assertEqual(manifest['endpoint_audit']['images_before_imu_dropped'], 2)
            self.assertEqual(manifest['endpoint_audit']['images_after_imu_dropped'], 2)
            self.assertEqual(manifest['endpoint_audit']['repeated_imu_timestamps_dropped'], 1)
            self.assertEqual(manifest['sensors'], ['cam0', 'imu0'])
            self.assertEqual(manifest['frontend'], 'disk_lightglue')
            self.assertEqual(manifest['imu_correction']['mode'], 'none')
            self.assertEqual(manifest['policy_sha256'], digest(POLICY))
            self.assertFalse((out/'dataset/mav0/cam1').exists())
            self.assertTrue((out/'dataset/mav0/cam0/data'/f'{kept[0]}.png').is_file())
            lines = (out/'dataset/mav0/cam0/data.csv').read_text().splitlines()
            self.assertEqual(lines[1], f'{kept[0]},{kept[0]}.png')
            imu = (out/'dataset/mav0/imu0/data.csv').read_text().splitlines()
            self.assertTrue(imu[0].startswith('#'))
            self.assertEqual(imu[1], f'{stamps[2] - 500_000},0.01,0.02,0.03,0.1,9.8,0.2')
            self.assertEqual(len(imu) - 1, manifest['imu_rows'])
            cal = json.loads((out/'calib.json').read_text())['value0']
            for key in ('intrinsics', 'T_imu_cam', 'resolution', 'vignette'):
                self.assertEqual(len(cal[key]), 1)
            self.assertEqual(cal['intrinsics'][0], {'camera_type': 'pinhole',
                             'intrinsics': {'fx': 240., 'fy': 241., 'cx': 320., 'cy': 240.}})
            self.assertEqual(cal['T_imu_cam'][0], dict(px=0.1, py=0.2, pz=0.3, qx=0., qy=0., qz=0.6, qw=0.8))
            self.assertEqual(cal['resolution'], [[640, 480]])
            # the noise model of the policy, not the datasheet densities of the file
            self.assertEqual(cal['accel_noise_std'], [0.016] * 3)
            self.assertEqual(cal['gyro_noise_std'], [0.000282] * 3)
            self.assertEqual(cal['accel_bias_std'], [0.001] * 3)
            self.assertEqual(cal['gyro_bias_std'], [0.0001] * 3)
            self.assertEqual(cal['imu_update_rate'], 1000.)
            for name, sha in manifest['output_sha256'].items():
                self.assertEqual(digest(out/name), sha)

    def test_max_frames_and_time_shift(self):
        with tempfile.TemporaryDirectory() as temp:
            seq, stamps = make_sequence(Path(temp), images=8, imu_before=0, imu_after=0)
            out = Path(temp)/'input'
            manifest = prepare(seq, out, POLICY, TEMPLATE, max_frames=3, subtract_imu_timestamp_ns=4_200_000)
            self.assertEqual(manifest['images'], 3)
            self.assertEqual(manifest['max_frames'], 3)
            self.assertEqual(manifest['subtract_imu_timestamp_ns'], 4_200_000)
            first = (out/'dataset/mav0/imu0/data.csv').read_text().splitlines()[1]
            self.assertEqual(int(first.split(',')[0]), stamps[0] - 5_000_000 - 4_200_000)

    def test_original_lamaria_layout_is_found(self):
        with tempfile.TemporaryDirectory() as temp:
            seq, stamps = make_sequence(Path(temp), imu_before=0, imu_after=0)
            (seq/'asl_folder/aria').mkdir(parents=True)
            (seq/'cam0').rename(seq/'asl_folder/aria/cam0')
            (seq/'imu0').rename(seq/'asl_folder/aria/imu0')
            (seq/'pinhole_calibrations').mkdir()
            (seq/'calibration.json').rename(seq/'pinhole_calibrations/R_99_test.json')
            self.assertEqual(prepare(seq, Path(temp)/'input', POLICY, TEMPLATE)['images'], len(stamps))

    def test_release_policy_and_non_body_imu_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            seq, _ = make_sequence(Path(temp), imu_before=0, imu_after=0)
            with self.assertRaisesRegex(ValueError, 'benchmark policy'):
                prepare(seq, Path(temp)/'a', ROOT/'configs/mono.json', TEMPLATE)
            source = json.loads((seq/'calibration.json').read_text())
            source['imu0']['T_b_s']['tvec'] = [0.01, 0., 0.]
            (seq/'calibration.json').write_text(json.dumps(source))
            with self.assertRaisesRegex(ValueError, 'not the identity'):
                prepare(seq, Path(temp)/'b', POLICY, TEMPLATE)

    def test_imu_corrections(self):
        values = np.array([[0.1, 0.2, 0.3, 1., 2., 3.]])
        same, info = correct_imu(values)
        self.assertEqual(info['mode'], 'none')
        np.testing.assert_array_equal(same, values)
        with tempfile.TemporaryDirectory() as temp:
            factory = Path(temp)/'factory.json'
            factory.write_text(json.dumps({'device': 'x', 'from': 'R_99',
                'gyro': {'M': (2 * np.eye(3)).tolist(), 'bias': [0.1, 0., 0.]},
                'accel': {'M': np.eye(3).tolist(), 'bias': [0., 0., 1.]}}))
            fixed, info = correct_imu(values, factory=factory)
            self.assertEqual(info['mode'], 'factory')
            np.testing.assert_allclose(fixed, [[0., 0.1, 0.15, 1., 2., 2.]])
            intrinsics = Path(temp)/'imu_intrinsics.json'
            intrinsics.write_text(json.dumps({'gyro_matrix': (1.01 * np.eye(3)).tolist(),
                'gyro_bias': [0.001, 0., 0.], 'accel_bias': [0., 0., 0.5]}))
            fixed, info = correct_imu(values, intrinsics=intrinsics)
            self.assertEqual(info['mode'], 'kosha_imu_intrinsics')
            np.testing.assert_allclose(fixed, [[0.1, 0.202, 0.303, 1., 2., 2.5]])
            with self.assertRaisesRegex(ValueError, 'at most one'):
                correct_imu(values, factory=factory, intrinsics=intrinsics)
            np.testing.assert_array_equal(values, [[0.1, 0.2, 0.3, 1., 2., 3.]])


class TrackAuditTests(unittest.TestCase):
    def test_tracks_must_come_from_this_input_and_cover_it(self):
        with tempfile.TemporaryDirectory() as temp:
            src, tracks = Path(temp)/'input', Path(temp)/'tracks'
            src.mkdir()
            (tracks/'bin').mkdir(parents=True)
            (src/'manifest.json').write_text('{"sequence": "a"}')
            manifest = dict(frames=2, records=3, input_manifest_sha256=digest(src/'manifest.json'))
            (tracks/'manifest.json').write_text(json.dumps(manifest))
            write_tracks(tracks/'bin', 10, [1, 2], [[1, 1], [2, 2]])
            with self.assertRaisesRegex(ValueError, 'no track file'):
                check_tracks(tracks, src, [10, 20])
            write_tracks(tracks/'bin', 20, [2], [[3, 3]])
            self.assertEqual(check_tracks(tracks, src, [10, 20])['records'], 3)
            with self.assertRaisesRegex(ValueError, 'every image'):
                check_tracks(tracks, src, [10, 20, 30])
            (src/'manifest.json').write_text('{"sequence": "b"}')
            with self.assertRaisesRegex(ValueError, 'different prepared input'):
                check_tracks(tracks, src, [10, 20])


@unittest.skipUnless(HAVE_SCIPY, 'scipy is not installed (requirements-frontend.txt)')
class EvaluationTests(unittest.TestCase):
    def setUp(self):
        from scipy.spatial.transform import Rotation
        self.Rotation = Rotation
        rng = np.random.default_rng(0)
        n = 400
        self.t = (np.arange(n) * 50_000_000 + 5_000_000_000).astype(np.int64)
        s = np.linspace(0, 4 * np.pi, n)
        self.p = np.stack([5 * np.cos(s), 5 * np.sin(s), 0.3 * s + 0.2 * np.sin(3 * s)], axis=1)
        self.R = Rotation.from_euler('zyx', np.stack([s, 0.2 * np.sin(s), 0.1 * np.cos(s)], axis=1))
        self.rng = rng

    def test_rigid_offset_cam0_ground_truth_and_scale(self):
        import evaluate_gt as ev
        Rotation = self.Rotation
        T_i_c = np.eye(4)
        T_i_c[:3, :3] = Rotation.from_euler('xyz', [1.2, -0.4, 0.7]).as_matrix()
        T_i_c[:3, 3] = [0.05, -0.02, 0.01]
        R_wi = self.R.as_matrix()
        # ground truth: cam0 poses in another world frame, at other timestamps
        A = Rotation.from_euler('xyz', [0.3, 0.2, -1.0]).as_matrix()
        shift = np.array([10., -4., 2.])
        p_cam = self.p + R_wi @ T_i_c[:3, 3]
        R_cam = R_wi @ T_i_c[:3, :3]
        sel = slice(5, 395, 4)
        gt = (self.t[sel], p_cam[sel] @ A.T + shift, Rotation.from_matrix(A @ R_cam[sel]).as_quat())
        est = (self.t, self.p, self.R.as_quat())

        cam = ev.evaluate(est, gt, T_i_c, 'se3')
        self.assertLess(cam['metrics']['ATE']['rmse'], 1e-9)
        self.assertLess(cam['metrics']['APE_rotation']['max'], 1e-5)
        self.assertLess(cam['metrics']['RTE']['rmse'], 1e-9)
        self.assertEqual(cam['matched'], len(gt[0]))
        np.testing.assert_allclose(cam['R'], A, atol=1e-9)
        imu = ev.evaluate(est, gt, None, 'se3')  # wrong sensor: a constant rotation error
        self.assertGreater(imu['metrics']['APE_rotation']['median'], 30.)

        # an estimate 10 % too large: se3 leaves the error, sim3 reports the scale
        big = (self.t, 1.1 * self.p, self.R.as_quat())
        T_big = T_i_c.copy()
        T_big[:3, 3] *= 1.1
        se3, sim3 = ev.evaluate(big, gt, T_big, 'se3'), ev.evaluate(big, gt, T_big, 'sim3')
        self.assertGreater(se3['metrics']['ATE']['rmse'], 0.1)
        self.assertLess(sim3['metrics']['ATE']['rmse'], 1e-9)
        self.assertAlmostEqual(sim3['scale'], 1 / 1.1, places=9)

    def test_interpolation_and_gaps(self):
        import evaluate_gt as ev
        est = (self.t, self.p, self.R.as_quat())
        # GT halfway between estimates: linear interpolation of a smooth path
        mid = self.t[10:300:7] + 25_000_000
        p_mid = 0.5 * (self.p[10:300:7] + self.p[11:301:7])
        q_mid = self.R[10:300:7].as_quat()
        ok = ev.evaluate(est, (mid, p_mid, q_mid), None, 'se3')
        self.assertLess(ok['metrics']['ATE']['rmse'], 1e-9)
        # GT poses inside a hole of the estimate are not scored
        hole = np.ones(len(self.t), dtype=bool)
        hole[100:200] = False
        holed = (self.t[hole], self.p[hole], self.R.as_quat()[hole])
        res = ev.evaluate(holed, (self.t, self.p, self.R.as_quat()), None, 'se3')
        self.assertEqual(res['matched'], int(hole.sum()))
        with self.assertRaisesRegex(ValueError, 'overlap'):
            ev.evaluate(est, (self.t + 10 ** 12, self.p, self.R.as_quat()), None, 'se3')

    def test_trajectory_files(self):
        import evaluate_gt as ev
        with tempfile.TemporaryDirectory() as temp:
            tum = Path(temp)/'trajectory.txt'
            tum.write_text('# timestamp tx ty tz qx qy qz qw\n'
                           '2.050000000e+00 1 2 3 0 0 0 2\n1.000000000e+00 4 5 6 0 1 0 0\n')
            t, p, q = ev.load_trajectory(tum, 'tum')
            self.assertEqual(t.tolist(), [1_000_000_000, 2_050_000_000])
            np.testing.assert_array_equal(p, [[4, 5, 6], [1, 2, 3]])
            np.testing.assert_array_equal(q, [[0, 1, 0, 0], [0, 0, 0, 1]])
            euroc = Path(temp)/'gt.csv'
            euroc.write_text('#timestamp, p_RS_R_x, p_y, p_z, q_RS_w [], q_x, q_y, q_z\n1000,1,2,3,1,0,0,0\n')
            t, p, q = ev.load_trajectory(euroc)
            self.assertEqual(t.tolist(), [1000])
            np.testing.assert_array_equal(q, [[0, 0, 0, 1]])
            seq = Path(temp)/'seq'
            (seq/'gt').mkdir(parents=True)
            (seq/'gt/pose_gt.txt').write_text('1 0 0 0 0 0 0 1\n')
            self.assertEqual(ev.find_ground_truth(seq), seq/'gt/pose_gt.txt')


@unittest.skipUnless(HAVE_CV2, 'OpenCV is not installed (requirements-frontend.txt)')
class OpticalFlowHelperTests(unittest.TestCase):
    def test_flow_points_snap_to_free_detections_only(self):
        from learned_frontend.klt import merge_with_detections
        detections = np.array([[10., 10.], [50., 50.], [90., 90.]])
        tracked = np.array([[10.5, 10.], [50., 50.4], [70., 70.], [10., 10.9]])
        action, index = merge_with_detections(tracked, detections, np.array([False, True, False]))
        self.assertEqual(action.tolist(), [1, -1, 0, -1])
        self.assertEqual(index.tolist(), [0, -1, -1, -1])

    def test_translation_is_followed(self):
        import cv2
        from learned_frontend.klt import track_points
        rng = np.random.default_rng(1)
        image = cv2.GaussianBlur((rng.random((240, 320)) * 255).astype(np.uint8), (0, 0), 2.0)
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
        moved = cv2.warpAffine(image, np.float32([[1, 0, 3.0], [0, 1, -2.0]]), (320, 240))
        points = np.array([[80., 60.], [160., 120.], [240., 180.], [2., 2.]])
        out, ok = track_points(image, moved, points)
        self.assertEqual(ok.tolist(), [True, True, True, False])
        np.testing.assert_allclose(out[:3], points[:3] + [3.0, -2.0], atol=0.2)


if __name__ == '__main__':
    unittest.main()
