"""run_estimator.py and summarize_runs.py with a stand-in runner binary."""

import contextlib
import io
import json
import os
import shutil
import stat
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from kosha_frontend import tracks_io  # noqa: E402
from kosha_frontend.calibration import matrix_to_quat  # noqa: E402
from tests import synthetic  # noqa: E402

import evaluate_gt  # noqa: E402
import prepare_sequence  # noqa: E402
import run_estimator  # noqa: E402
import summarize_runs  # noqa: E402

# Stands in for kosha_<system>: follows the command-line contract, counts the
# track records and writes the poses it is given in a file (or fails).
FAKE_RUNNER = r'''#!/usr/bin/env python3
import struct, sys
from pathlib import Path
a = dict(zip(sys.argv[1::2], sys.argv[2::2])) if "--native-frontend" not in sys.argv else None
args = sys.argv[1:]
opt = {}
i = 0
while i < len(args):
    if i + 1 < len(args) and not args[i + 1].startswith("--"):
        opt[args[i]] = args[i + 1]; i += 2
    else:
        opt[args[i]] = "1"; i += 1
out = Path(opt["--output"])
if opt.get("--mode") == "crash":
    print("something broke", file=sys.stderr); sys.exit(3)
native = "--native-frontend" in opt
stamps = [int(l.split(",")[0]) for l in open(Path(opt["--input"]) / "images.csv") if l[:1].isdigit()]
records = 0
if not native:
    for t in stamps:
        records += len((Path(opt["--tracks"]) / f"{t}.bin").read_bytes()) // 16
poses = Path(opt["--poses"]).read_text().splitlines()
skip = int(opt.get("--skip", "0"))
(out / "estimate.txt").write_text("\n".join(poses[skip:]) + "\n")
(out / "stats.txt").write_text(f"frontend {'native' if native else 'disk_lightglue'}\nframes {len(stamps)}\n"
                               f"poses {len(poses) - skip}\ntrack_observations {records}\n")
print("config seen:", Path(opt["--config"]).read_text().strip())
'''


class Fake:
    NAME, TITLE, CAMERAS, USES_IMU = "openvins", "Fake estimator", 2, True
    ESTIMATE_FRAME, ALIGN = "imu", "se3"
    poses = None

    @staticmethod
    def write_config(calib, input_dir, run_dir, options):
        (run_dir / "config.txt").write_text(f"cams {calib.num_cams} mode {options.get('mode', 'ok')}\n")
        extra = ["--config", str(run_dir / "config.txt"), "--poses", str(Fake.poses)]
        for key in ("mode", "skip"):
            if key in options:
                extra += [f"--{key}", options[key]]
        return extra


def quiet(main, argv):
    with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class RunEstimatorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.run = self.tmp / "out" / "R_test" / "small_x"
        truth = synthetic.write_sequence(self.tmp / "R_test", n=30)
        quiet(prepare_sequence.main, [str(self.tmp / "R_test"), str(self.run / "input")])
        (self.run / "tracks").mkdir()
        for k, t in enumerate(truth["stamps"]):
            ids = np.arange(k, k + 50)
            tracks_io.write_tracks(self.run / "tracks", t, [ids, ids[:4]], [np.ones((50, 2)), np.ones((4, 2))])
        Fake.poses = self.tmp / "poses.txt"
        with open(Fake.poses, "w") as f:
            for t, T in zip(truth["stamps"], truth["poses"]):
                q = matrix_to_quat(T[:3, :3])
                f.write(f"{t} {T[0, 3]:.9f} {T[1, 3] + 0.01:.9f} {T[2, 3]:.9f} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        exe = self.bin / "kosha_openvins"
        exe.write_text(FAKE_RUNNER.replace("#!/usr/bin/env python3", "#!" + sys.executable))
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
        self._load = (run_estimator.systems.load, evaluate_gt.systems.load)
        run_estimator.systems.load = evaluate_gt.systems.load = lambda name: Fake

    def tearDown(self):
        run_estimator.systems.load, evaluate_gt.systems.load = self._load
        shutil.rmtree(self.tmp, ignore_errors=True)

    def estimate(self, *extra, sub="openvins"):
        return quiet(run_estimator.main, ["openvins", "--input", str(self.run / "input"),
                                          "--tracks", str(self.run / "tracks"),
                                          "--run-dir", str(self.run / sub / "run"),
                                          "--bin-dir", str(self.bin), *extra])

    def test_run_and_summary(self):
        code, out, err = self.estimate("--set", "skip=3")
        self.assertEqual(code, 0, err)
        run = json.loads((self.run / "openvins" / "run" / "run.json").read_text())
        self.assertEqual((run["frames"], run["poses"], run["returncode"]), (30, 27, 0))
        self.assertAlmostEqual(run["coverage"], 0.9)
        self.assertEqual(run["frontend"], "disk_lightglue")
        self.assertEqual(run["stats"]["track_observations"], str(30 * 54))
        self.assertIn("--tracks", run["command"])
        self.assertIn("config seen: cams 2 mode ok", (self.run / "openvins" / "run" / "native.log").read_text())

        code, _, err = quiet(evaluate_gt.main, ["openvins", "--input", str(self.run / "input"),
                                                "--run-dir", str(self.run / "openvins" / "run"),
                                                "--out-dir", str(self.run / "openvins" / "eval"), "--no-plot"])
        self.assertEqual(code, 0, err)

        # the reference run with the estimator's own front end
        code, _, err = self.estimate("--native-frontend", sub="openvins_native")
        self.assertEqual(code, 0, err)
        native = json.loads((self.run / "openvins_native" / "run" / "run.json").read_text())
        self.assertEqual(native["frontend"], "native")

        # a failed run is listed too
        code, _, err = self.estimate("--set", "mode=crash", sub="rovio")
        self.assertEqual(code, 1)
        self.assertIn("status 3", err)
        self.assertIn("something broke", err)

        rows = summarize_runs.collect(self.tmp / "out", "small_x")
        by = {(r["system"], r.get("frontend"), r["status"]) for r in rows}
        self.assertEqual(len(rows), 3)
        self.assertIn(("openvins", "disk_lightglue", "ok"), by)
        self.assertIn(("openvins", "native", "not evaluated"), by)
        self.assertIn(("openvins", "disk_lightglue", "failed"), by)
        ok = next(r for r in rows if r["status"] == "ok")
        self.assertLess(ok["ate_rmse_m"], 1e-3)
        self.assertEqual(ok["coverage_percent"], 90.0)
        code, out, _ = quiet(summarize_runs.main, [str(self.tmp / "out"), "small_x", "--csv", str(self.tmp / "s.csv")])
        self.assertEqual(code, 0)
        self.assertIn("ATE m", out)
        self.assertEqual(len((self.tmp / "s.csv").read_text().splitlines()), 4)

    def test_problems_are_reported(self):
        code, _, err = self.estimate("--set", "skip=29")          # one pose only
        self.assertEqual(code, 1)
        self.assertIn("fewer than 3 poses", err)
        shutil.rmtree(self.run / "tracks")
        (self.run / "tracks").mkdir()
        for line in (self.run / "input" / "images.csv").read_text().splitlines():
            if line[:1].isdigit():
                (self.run / "tracks" / (line.split(",")[0] + ".bin")).write_bytes(b"")
        code, _, err = self.estimate()                            # the runner saw no tracks
        self.assertEqual(code, 1)
        self.assertIn("did not report any track observations", err)
        os.remove(self.bin / "kosha_openvins")
        code, _, err = self.estimate()
        self.assertEqual(code, 2)
        self.assertIn("does not exist", err)
        code, _, err = quiet(run_estimator.main, ["openvins", "--input", str(self.run / "input"),
                                                  "--run-dir", str(self.run / "x"), "--bin-dir", str(self.bin),
                                                  "--set", "novalue"])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
