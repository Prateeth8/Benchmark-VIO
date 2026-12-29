"""The front end's track logic with stand-in networks.

DISK and LightGlue are replaced by stand-ins that return the true projections
of a synthetic point cloud and match them by landmark; everything else is the
real code: track ids, grid, MAGSAC++ essential matrix, relative pose, stereo
check, the track files. Needs torch and kornia (CPU is enough), no weights.
"""

import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

try:
    import kornia.feature as KF
    import torch
except ImportError:  # pragma: no cover
    torch = None

from kosha_frontend import tracks_io  # noqa: E402
from tests import synthetic  # noqa: E402


class FakeModel:
    def to(self, *_):
        return self

    def eval(self):
        return self


class FakeDisk(FakeModel):
    """Returns queued detections: (pixels (N,2), landmark index (N,))."""

    def __init__(self):
        self.queue = deque()

    def __call__(self, image, n=None, **_):
        px, landmark = self.queue.popleft()
        return [SimpleNamespace(
            keypoints=torch.from_numpy(px.astype(np.float32)),
            descriptors=torch.from_numpy(landmark.astype(np.float32))[:, None],
            detection_scores=torch.linspace(1.0, 0.5, len(px)),
        )]


class FakeLightGlue(FakeModel):
    """Matches equal landmark indices; `wrong` of them are sent to a wrong
    keypoint on purpose (for the outlier test)."""

    def __init__(self):
        self.wrong = 0

    def __call__(self, data):
        d0 = data["image0"]["descriptors"][0, :, 0].numpy().astype(np.int64)
        d1 = data["image1"]["descriptors"][0, :, 0].numpy().astype(np.int64)
        where = {int(v): i for i, v in enumerate(d1)}
        m = np.array([where.get(int(v), -1) for v in d0], dtype=np.int64)
        hit = np.nonzero(m >= 0)[0]
        for i in hit[: self.wrong]:
            m[i] = (m[i] + len(d1) // 2) % len(d1)
        return {"matches0": torch.from_numpy(m)[None]}


def detections(truth, k, cam):
    px, ok = synthetic.project(truth["poses"][k], truth["rig"][cam], truth["points"])
    idx = np.nonzero(ok)[0]
    return px[idx], idx


@unittest.skipIf(torch is None, "torch / kornia are not installed")
class FrontendTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.disk, self.matcher = FakeDisk(), FakeLightGlue()
        self._orig = (KF.DISK.from_pretrained, KF.LightGlue)
        KF.DISK.from_pretrained = staticmethod(lambda *a, **k: self.disk)
        KF.LightGlue = lambda *a, **k: self.matcher

    def tearDown(self):
        KF.DISK.from_pretrained, KF.LightGlue = self._orig
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make(self, n=8, grid=20):
        from kosha_frontend.calibration import load_lamaria_calibration
        from kosha_frontend.frontend import FrontendConfig, LearnedFrontend

        truth = synthetic.write_sequence(self.tmp / "R_test", n=n)
        calib = load_lamaria_calibration(str(self.tmp / "R_test" / "calibration.json"))
        frontend = LearnedFrontend(calib, FrontendConfig(grid_size=grid), "cpu")
        return truth, frontend

    def step(self, truth, frontend, k):
        d0, d1 = detections(truth, k, 0), detections(truth, k, 1)
        self.disk.queue.extend([d0, d1])
        image = torch.zeros(1, 1, synthetic.H, synthetic.W)
        obs = frontend.process([image, image])
        # landmark behind every track of this image
        def landmark(d, p):
            dist = np.abs(d[0] - p).sum(axis=1)
            j = int(np.argmin(dist))
            self.assertLess(dist[j], 1e-3)      # the pixel is a detection (float32 rounding)
            return int(d[1][j])

        land0 = {int(t): landmark(d0, p) for t, p in zip(obs.ids[0], obs.points[0])}
        land1 = {int(t): landmark(d1, p) for t, p in zip(obs.ids[1], obs.points[1])}
        return obs, land0, land1

    def test_ids_follow_landmarks(self):
        truth, frontend = self.make()
        owner = {}
        for k in range(8):
            obs, land0, land1 = self.step(truth, frontend, k)
            self.assertGreater(len(obs.ids[0]), 40)
            self.assertEqual(len(set(obs.ids[0].tolist())), len(obs.ids[0]))
            for tid, lm in land0.items():
                self.assertEqual(owner.setdefault(tid, lm), lm)     # an id never changes landmark
            for tid, lm in land1.items():
                self.assertEqual(land0[tid], lm)                    # stereo record: same landmark
            if k > 0:
                self.assertGreater(obs.num_tracked, 0.6 * len(previous))
                self.assertEqual(obs.num_tracked + obs.num_new, len(obs.ids[0]))
            previous = obs.ids[0]
        self.assertEqual(len(set(owner.values())), len(owner))      # one id per landmark
        self.assertGreater(obs.num_stereo, 0)

    def test_new_tracks_only_in_empty_cells(self):
        truth, frontend = self.make(grid=40)
        obs, _, _ = self.step(truth, frontend, 0)
        cells = (obs.points[0][:, 1] // 40).astype(int) * 100 + (obs.points[0][:, 0] // 40).astype(int)
        self.assertEqual(len(np.unique(cells)), len(cells))         # first image: one track per cell

    def test_relative_pose(self):
        truth, frontend = self.make()
        self.step(truth, frontend, 0)
        for k in range(1, 6):
            obs, _, _ = self.step(truth, frontend, k)
            self.assertIsNotNone(obs.rel_R)
            T_w_prev = truth["poses"][k - 1] @ truth["rig"][0]
            T_w_cur = truth["poses"][k] @ truth["rig"][0]
            T_cur_prev = np.linalg.inv(T_w_cur) @ T_w_prev          # p_cur = R p_prev + t
            err = obs.rel_R.T @ T_cur_prev[:3, :3]
            angle = np.degrees(np.arccos(np.clip((np.trace(err) - 1) / 2, -1, 1)))
            self.assertLess(angle, 0.05)
            t = T_cur_prev[:3, 3] / np.linalg.norm(T_cur_prev[:3, 3])
            self.assertGreater(float(t @ obs.rel_t), 0.999)
            self.assertAlmostEqual(float(np.linalg.norm(obs.rel_t)), 1.0, places=9)
            self.assertGreaterEqual(obs.rel_inliers, 30)

    def test_magsac_removes_wrong_matches(self):
        truth, frontend = self.make()
        _, before, _ = self.step(truth, frontend, 0)
        self.matcher.wrong = 12
        obs, after, _ = self.step(truth, frontend, 1)
        self.matcher.wrong = 0
        # An essential matrix cannot reject a wrong match that happens to lie
        # on the epipolar line of its point, so one or two may survive.
        wrong = sum(1 for tid, lm in after.items() if tid in before and before[tid] != lm)
        self.assertLessEqual(wrong, 2)
        self.assertGreater(obs.num_tracked, 40)
        self.assertIsNotNone(obs.rel_R)

    def test_make_tracks_script(self):
        import check_tracks
        import make_tracks
        import prepare_sequence

        truth = synthetic.write_sequence(self.tmp / "R_test", n=10)
        with contextlib.redirect_stdout(io.StringIO()):
            prepare_sequence.main([str(self.tmp / "R_test"), str(self.tmp / "input")])
        for k in range(10):
            self.disk.queue.extend([detections(truth, k, 0), detections(truth, k, 1)])
        argv = [str(self.tmp / "input"), str(self.tmp / "tracks"), "--device", "cpu",
                "--grid-size", "20", "--io-workers", "2"]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(make_tracks.main(argv), 0)
        self.assertEqual(len(self.disk.queue), 0)

        errors, stats = check_tracks.check(self.tmp / "input", self.tmp / "tracks")
        self.assertEqual(errors, [])
        self.assertEqual(stats["relative_pose_valid"], 9)
        self.assertGreater(stats["stereo_median"], 0)
        frames = tracks_io.read_frames_csv(self.tmp / "tracks" / "frames.csv")
        self.assertEqual([f["timestamp_ns"] for f in frames], truth["stamps"])
        self.assertEqual(frames[0]["rel_valid"], 0)
        q = np.array([frames[3][f"rel_q{a}"] for a in "xyzw"])
        self.assertAlmostEqual(float(np.linalg.norm(q)), 1.0, places=9)
        summary = json.loads((self.tmp / "tracks" / "summary.json").read_text())
        self.assertTrue(summary["complete"])
        self.assertEqual(summary["settings"]["frames"], 10)

        # a finished folder for the same images and settings is kept
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(make_tracks.main(argv), 0)
        self.assertIn("exist already", out.getvalue())


if __name__ == "__main__":
    unittest.main()
