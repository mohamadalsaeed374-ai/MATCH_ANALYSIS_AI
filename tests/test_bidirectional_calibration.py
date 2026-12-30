import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from types import SimpleNamespace as NS

import cv2
import numpy as np

from src.camera_motion import CameraMotion, CameraMotionEstimator
from src.homography import PitchCalibrator, apply_h, merge_backward, APPROXIMATE, CALIBRATED, UNCALIBRATED
from tests.cam_sim import make_H, observe

H0 = make_H()
SHAPE = (720, 1280)


def still(cut=False, reliable=True):
    return NS(camera_motion=CameraMotion.identity(reliable), scene_cut=cut)


def run(tracks, anchor_frames, obs=None):
    cal = PitchCalibrator(); forward, adopted = [], {}
    for i, t in enumerate(tracks):
        cal.advance(t.camera_motion, t.scene_cut)
        if i in anchor_frames:
            res = cal.set_anchor((obs or {}).get(i) or observe(H0), SHAPE, prefer_usable=True)
            adopted[i] = res
        forward.append(cal.state)
    return forward, merge_backward(tracks, forward, adopted), adopted


class Direction(unittest.TestCase):
    """Known pan + zoom, measured by the real optical-flow estimator."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1)
        tex = np.full((1400, 2200, 3), 90, np.uint8)
        for _ in range(2500):
            x, y = int(rng.integers(0, 2180)), int(rng.integers(0, 1380))
            cv2.rectangle(tex, (x, y), (x + int(rng.integers(6, 40)), y + int(rng.integers(6, 40))),
                          [int(v) for v in rng.integers(0, 255, 3)], -1)
        est = CameraMotionEstimator(); cls.tracks, cls.truth = [], []
        for k in range(41):
            s = 1 + 0.003 * k
            A = np.array([[s, 0, 640 * (1 - s) - 5.0 * k], [0, s, 360 * (1 - s) + 1.5 * k], [0, 0, 1.0]])
            offset = np.array([[1, 0, -400], [0, 1, -300], [0, 0, 1.0]])
            frame = cv2.warpAffine(tex, (A @ offset)[:2], (1280, 720))
            cls.tracks.append(NS(camera_motion=est.estimate(frame), scene_cut=False))
            cls.truth.append(A @ H0)

    def error_px(self, state, k):
        grid = np.array([[x, y] for x in (35, 52.5, 70) for y in (15, 34, 55)], float)
        return float(np.abs(apply_h(state.H, grid)[0] - apply_h(self.truth[k], grid)[0]).max())

    def test_forward_and_backward_follow_the_true_camera(self):
        cal = PitchCalibrator(); forward, adopted = [], {}
        for k, t in enumerate(self.tracks):
            cal.advance(t.camera_motion)
            if k == 20:
                lms = observe(H0)
                pts = apply_h(self.truth[20] @ np.linalg.inv(H0), [[l.x, l.y] for l in lms])[0]
                for l, (x, y) in zip(lms, pts):
                    l.x, l.y = float(x), float(y)
                adopted[k] = cal.set_anchor(lms, SHAPE, prefer_usable=True)
            forward.append(cal.state)
        states = merge_backward(self.tracks, forward, adopted)
        self.assertTrue(all(t.camera_motion.reliable for t in self.tracks))
        errors = [self.error_px(s, k) for k, s in enumerate(states)]
        print(f"\n    max reprojection error: backward 0..19 = {max(errors[:20]):.2f} px, forward 21..40 = {max(errors[21:]):.2f} px")
        self.assertLess(max(errors), 3.0)
        # negative control: applying the matrix in the wrong direction is far off, so this test can tell them apart
        wrong = PitchCalibrator(); wrong.state = adopted[20]
        for k in range(19, -1, -1):
            wrong.advance(self.tracks[k + 1].camera_motion)
        print(f"    wrong-direction control at frame 0 = {self.error_px(wrong.state, 0):.0f} px")
        self.assertGreater(self.error_px(wrong.state, 0), 50)


class Rules(unittest.TestCase):
    def test_single_late_anchor_reaches_backwards_with_the_same_decay(self):
        fwd, out, adopted = run([still() for _ in range(1401)], {700})
        self.assertEqual(fwd[699].status, UNCALIBRATED)
        for d in (1, 50, 111, 112, 400, 700):
            self.assertEqual(out[700 - d].status, out[700 + d].status, d)
            self.assertAlmostEqual(out[700 - d].confidence, out[700 + d].confidence, places=9)

    def test_scene_cut_blocks_both_directions(self):
        tracks = [still(cut=(i in (40, 80))) for i in range(120)]
        _, out, _ = run(tracks, {60})
        self.assertEqual([i for i, s in enumerate(out) if s.usable], list(range(40, 80)))

    def test_unreliable_motion_expires_backwards_too(self):
        tracks = [still(reliable=not 30 <= i <= 40) for i in range(100)]
        _, out, _ = run(tracks, {60})
        self.assertFalse(any(s.usable for s in out[:30]))
        self.assertTrue(out[50].usable)

    def test_the_better_calibration_wins_and_anchors_stay_exact(self):
        fwd, out, adopted = run([still() for _ in range(901)], {0, 900})
        for i in (0, 900):
            self.assertIs(out[i], adopted[i])
        self.assertIs(out[50], fwd[50])
        self.assertGreater(out[850].confidence, fwd[850].confidence)
        self.assertEqual(out[850].status, CALIBRATED)
        self.assertTrue(all(o.confidence >= f.confidence or o.status == CALIBRATED for o, f in zip(out, fwd)))
        self.assertEqual(out[450].status, APPROXIMATE)

    def test_no_anchor_means_nothing_is_invented(self):
        _, out, _ = run([still() for _ in range(20)], set())
        self.assertFalse(any(s.usable for s in out))


class SpoolFile(unittest.TestCase):
    """The on-disk tracking spool never outlives the run, however the run ends."""

    @classmethod
    def setUpClass(cls):
        from tests.test_pipeline_integration import Rig, landmarks
        cls.rig, cls.landmarks = Rig(1), landmarks()

    @classmethod
    def tearDownClass(cls):
        cls.rig.close()

    def run_once(self, expect=None, token=None, detector=None, **patches):
        from src import analysis_runner as ar
        work = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, work, True)
        opts = ar.AnalysisOptions(anchors=[{"frame": 30, "landmarks": self.landmarks}])
        spools, real = [], tempfile.TemporaryFile

        def spy(*a, **k):
            spools.append(real(*a, **k)); return spools[-1]

        with mock.patch.object(ar.tempfile, "TemporaryFile", spy), mock.patch.multiple(ar, **patches) if patches else mock.MagicMock():
            call = lambda: ar.run_analysis(self.rig.video, work, opts, detector or self.rig.det(), token)
            if expect:
                self.assertRaises(expect, call)
            else:
                call()
        self.assertEqual([f.closed for f in spools], [True])
        self.assertEqual([p.name for p in work.iterdir() if p.name.startswith("tracks-")], [])

    def test_removed_after_success(self):
        self.run_once()

    def test_removed_after_failure_in_the_first_pass(self):
        self.run_once(expect=RuntimeError, detector=self.rig.det(fail_at=10))

    def test_removed_after_failure_in_the_second_pass(self):
        self.run_once(expect=RuntimeError, _record=mock.Mock(side_effect=RuntimeError("boom")))

    def test_removed_after_cancel_in_either_pass(self):
        from src import analysis_runner as ar
        early = ar.CancelToken(); early.cancel()
        self.run_once(expect=ar.AnalysisCancelled, token=early)
        late = ar.CancelToken(); real = ar.merge_backward

        def cancel_then_merge(*a):
            late.cancel(); return real(*a)

        self.run_once(expect=ar.AnalysisCancelled, token=late, merge_backward=cancel_then_merge)


if __name__ == "__main__":
    unittest.main()
