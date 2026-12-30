import unittest
import numpy as np, cv2
from tests.sim import run, box_at, feat, linear
from src.detections import Detection, nms, clean, dedupe_cross_role, drop_implausible
from src.player_tracker import ByteTrackLike, TrackerConfig, create_person_tracker
from src.ball_tracker import BallTracker
from src.camera_motion import CameraMotionEstimator, CameraMotion
from src.tracking_pipeline import TrackingPipeline
from src.kalman import xyxy_to_xyah, xyah_to_xyxy


def cross_scene(n=60, gap=8):
    a = linear((100, 300), (500, 300), n); b = linear((500, 304), (100, 304), n)
    return [{0: box_at(*a[i]), 1: box_at(*b[i])} for i in range(n)]


class TestKalman(unittest.TestCase):
    def test_roundtrip(self):
        b = np.array([10., 20., 50., 120.])
        self.assertTrue(np.allclose(xyah_to_xyxy(xyxy_to_xyah(b)), b))


class TestDetectionFiltering(unittest.TestCase):
    def test_nms_removes_duplicates(self):
        d = [Detection([0, 0, 40, 100], .9, "player"), Detection([2, 1, 42, 101], .8, "player"), Detection([200, 0, 240, 100], .7, "player")]
        self.assertEqual(len(nms(d, .6)), 2)

    def test_cross_role_duplicate(self):
        d = [Detection([0, 0, 40, 100], .9, "player"), Detection([1, 0, 41, 100], .6, "referee"), Detection([5, 5, 9, 9], .5, "ball")]
        out = dedupe_cross_role(d)
        self.assertEqual(sorted(x.role for x in out), ["ball", "player"])

    def test_implausible_removed(self):
        d = [Detection([0, 0, 100, 10], .9, "player"), Detection([0, 0, 40, 100], .9, "player")]
        self.assertEqual(len(drop_implausible(d, (480, 640))), 1)

    def test_clean_marks_overlap(self):
        d = [Detection([0, 0, 40, 100], .9, "player"), Detection([15, 0, 55, 100], .9, "player")]
        self.assertTrue(all(x.overlapped for x in clean(d, (480, 640))))


class TestIdentityPersistence(unittest.TestCase):
    def test_stable_ids_simple(self):
        gt = [{0: box_at(*p)} for p in linear((100, 200), (400, 220), 50)]
        _, sw, ids = run(gt)
        self.assertEqual(sw, 0); self.assertEqual(len(ids[0]), 1)

    def test_no_id_created_for_flicker(self):
        """A one-frame false positive must never consume or create a public ID."""
        from src.player_tracker import ByteTrackLike
        t = ByteTrackLike("player")
        out = t.update([Detection(box_at(300, 300), .9, "player")], 0)
        self.assertEqual(out, [])
        for f in range(1, 10):
            self.assertEqual(t.update([], f), [])
        self.assertEqual(t._next_id, 1)

    def test_crossing_with_distinct_appearance(self):
        rng = np.random.default_rng(1)
        feats = {0: feat(0, rng), 1: feat(4, rng)}
        _, sw, ids = run(cross_scene(), features=feats)
        self.assertEqual(sw, 0, f"ID switches during crossing: {sw}")
        self.assertEqual({len(v) for v in ids.values()}, {1})

    def test_crossing_with_occlusion_dropouts(self):
        """Detector drops the occluded player for several frames during the overlap."""
        rng = np.random.default_rng(2)
        feats = {0: feat(0, rng), 1: feat(4, rng)}
        miss = lambda f, g: g == 1 and 26 <= f <= 34
        _, sw, ids = run(cross_scene(), features=feats, miss=miss)
        self.assertEqual(sw, 0, f"ID switches: {sw}"); self.assertEqual(len(ids[1]), 1)

    def test_long_occlusion_recovery(self):
        """Player disappears 20 frames (behind another static player) and must regain the SAME id."""
        rng = np.random.default_rng(3)
        feats = {0: feat(0, rng), 1: feat(5, rng)}
        n = 80
        mover = linear((100, 300), (300, 300), n)
        gt = [{0: box_at(*mover[i]), 1: box_at(500, 300)} for i in range(n)]
        miss = lambda f, g: g == 0 and 30 <= f < 50
        _, sw, ids = run(gt, features=feats, miss=miss)
        self.assertEqual(len(ids[0]), 1, f"ids for player 0: {ids[0]}")

    def test_same_look_crossing_flags_uncertainty(self):
        """Identical appearance + overlap: the tracker may swap IDs, but it MUST report ambiguity
        and lower identity confidence rather than claim certainty."""
        rng = np.random.default_rng(4)
        feats = {0: feat(2, rng), 1: feat(2, rng)}
        outs, sw, ids = run(cross_scene(), features=feats)
        amb = [o for fr in outs for o in fr if o.ambiguous]
        self.assertGreater(len(amb), 0, "no ambiguity flagged during same-appearance crossing")
        self.assertLess(min(o.id_confidence for fr in outs for o in fr), 0.95)

    def test_duplicates_do_not_create_extra_ids(self):
        gt = [{0: box_at(*p), 1: box_at(300 + i, 150)} for i, p in enumerate(linear((100, 300), (400, 300), 50))]
        _, sw, ids = run(gt, dup_prob=0.5)
        self.assertEqual(sw, 0)
        allids = set().union(*ids.values()); self.assertEqual(len(allids), 2)

    def test_missed_detections_tolerated(self):
        gt = [{0: box_at(*p)} for p in linear((100, 200), (400, 220), 80)]
        miss = lambda f, g: f % 7 == 3
        _, sw, ids = run(gt, miss=miss); self.assertEqual(len(ids[0]), 1)

    def test_camera_pan_with_compensation(self):
        n = 50; shifts = []
        gt = []
        for i in range(n):
            gt.append({0: box_at(300 + 12 * i, 300), 1: box_at(380 + 12 * i, 330)})   # whole scene panning
            shifts.append(CameraMotion(np.array([[1, 0, 12.0], [0, 1, 0]]), True, 99) if i else None)
        _, sw, ids = run(gt, cam_shifts=shifts)
        self.assertEqual(sw, 0)

    def test_roles_have_independent_id_spaces(self):
        p = ByteTrackLike("player"); r = ByteTrackLike("referee")
        for f in range(5):
            dets = [Detection(box_at(100, 100), .9, "player"), Detection(box_at(400, 100), .9, "referee")]
            po, ro = p.update(dets, f), r.update(dets, f)
        self.assertEqual([o.role for o in po], ["player"]); self.assertEqual([o.role for o in ro], ["referee"])
        self.assertEqual(po[0].track_id, 1); self.assertEqual(ro[0].track_id, 1)


class TestBallTracker(unittest.TestCase):
    def mk(self, x, y, s=.8): return Detection([x - 4, y - 4, x + 4, y + 4], s, "ball")

    def test_confirmation_and_predicted_flag(self):
        b = BallTracker(640)
        self.assertEqual(b.update([self.mk(100, 100)]).status, "lost")            # not reported yet
        self.assertEqual(b.update([self.mk(106, 100)]).status, "detected")
        st = b.update([]); self.assertEqual(st.status, "predicted"); self.assertEqual(st.frames_since_detection, 1)

    def test_predicted_is_capped(self):
        b = BallTracker(640, max_predict_frames=3)
        for x in (100, 106, 112): b.update([self.mk(x, 100)])
        states = [b.update([]).status for _ in range(6)]
        self.assertEqual(states[:3], ["predicted"] * 3); self.assertEqual(states[3], "lost")

    def test_far_false_positive_rejected(self):
        b = BallTracker(640)
        for x in (100, 106, 112): b.update([self.mk(x, 100)])
        st = b.update([self.mk(560, 400, .95)])
        self.assertEqual(st.status, "predicted")                                     # jumped >> gate: ignored

    def test_independent_of_people(self):
        b = BallTracker(640)
        st = b.update([Detection([0, 0, 40, 100], .9, "player")]); self.assertEqual(st.status, "lost")


class TestCameraMotion(unittest.TestCase):
    def test_estimates_translation(self):
        rng = np.random.default_rng(0)
        base = cv2.GaussianBlur((rng.random((480, 640)) * 255).astype(np.uint8), (0, 0), 2)
        base = cv2.normalize(base, None, 0, 255, cv2.NORM_MINMAX)
        big = cv2.copyMakeBorder(base, 40, 40, 40, 40, cv2.BORDER_REFLECT)
        f0 = cv2.cvtColor(big[40:520, 40:680], cv2.COLOR_GRAY2BGR)
        f1 = cv2.cvtColor(big[40 - 4:520 - 4, 40 + 14:680 + 14], cv2.COLOR_GRAY2BGR)  # view moved right 14, up 4
        est = CameraMotionEstimator(); est.estimate(f0); cm = est.estimate(f1)
        self.assertTrue(cm.reliable)
        self.assertAlmostEqual(cm.matrix[0, 2], -14, delta=1.5); self.assertAlmostEqual(cm.matrix[1, 2], 4, delta=1.5)


class TestPipelineAndBackends(unittest.TestCase):
    def test_pipeline_runs_and_separates_roles(self):
        pl = TrackingPipeline(640, 25, backend="builtin", use_camera_motion=False, use_appearance=False)
        frame = np.zeros((480, 640, 3), np.uint8)
        for f in range(6):
            raw = [Detection(box_at(100, 300), .9, "player"), Detection(box_at(300, 300), .9, "goalkeeper"),
                   Detection(box_at(500, 300), .9, "referee"), Detection([200, 200, 208, 208], .8, "ball")]
            ft = pl.process(frame, raw, f)
        self.assertEqual((len(ft.players), len(ft.goalkeepers), len(ft.referees)), (1, 1, 1))
        self.assertEqual(ft.ball.status, "detected"); self.assertEqual(pl.backend, "builtin")
        self.assertIn("players", ft.to_dict())

    def test_explicit_ultralytics_backend_fails_clearly_when_missing(self):
        try:
            import ultralytics  # noqa
            self.skipTest("ultralytics present; adapter needs real-video validation")
        except ImportError:
            with self.assertRaises(ImportError):
                create_person_tracker("player", "ultralytics-botsort")

    def test_auto_falls_back_to_builtin(self):
        try:
            import ultralytics  # noqa
            self.skipTest("ultralytics present")
        except ImportError:
            self.assertEqual(create_person_tracker("player", "auto").backend, "builtin")


class UltralyticsSignatureRegression(unittest.TestCase):
    """Regression: `BOTSORT.__init__() got an unexpected keyword argument 'frame_rate'` (Ultralytics 8.4.229).
    Ultralytics removed `frame_rate`; the adapter must follow the tracker's REAL signature."""

    def _install_fake(self, with_frame_rate):
        import sys, types
        made = {}
        if with_frame_rate:
            class Base:
                def __init__(self, args, frame_rate=30): made["args"], made["fr"] = args, frame_rate
        else:
            class Base:
                def __init__(self, args): made["args"], made["fr"] = args, None
        class Bot(Base): pass
        pkg = types.ModuleType("ultralytics"); trk = types.ModuleType("ultralytics.trackers")
        bt = types.ModuleType("ultralytics.trackers.byte_tracker"); bs = types.ModuleType("ultralytics.trackers.bot_sort")
        bt.BYTETracker, bs.BOTSORT = Base, Bot
        saved = {k: sys.modules.get(k) for k in ("ultralytics", "ultralytics.trackers",
                 "ultralytics.trackers.byte_tracker", "ultralytics.trackers.bot_sort")}
        sys.modules.update({"ultralytics": pkg, "ultralytics.trackers": trk,
                            "ultralytics.trackers.byte_tracker": bt, "ultralytics.trackers.bot_sort": bs})
        def restore():
            for k, v in saved.items():
                if v is None: sys.modules.pop(k, None)
                else: sys.modules[k] = v
        self.addCleanup(restore)
        return made

    def test_new_signature_without_frame_rate_does_not_raise_and_scales_buffer(self):
        made = self._install_fake(with_frame_rate=False)
        t = create_person_tracker("player", "ultralytics-botsort", fps=60.0)
        self.assertIsNone(made["fr"])
        self.assertEqual(made["args"].track_buffer, 60)            # 30 frames @30fps -> 60 frames @60fps
        self.assertEqual(t.track_buffer_frames, 60)

    def test_legacy_signature_still_receives_frame_rate(self):
        made = self._install_fake(with_frame_rate=True)
        create_person_tracker("player", "ultralytics-botsort", fps=35.97)
        self.assertEqual(made["fr"], 36)
        self.assertEqual(made["args"].track_buffer, 30)            # legacy tracker scales internally

    def test_bad_fps_falls_back_safely(self):
        from src.player_tracker import _scaled_track_buffer
        self.assertEqual(_scaled_track_buffer(30, 0), 30)
        self.assertEqual(_scaled_track_buffer(30, float("nan")), 30)
        self.assertEqual(_scaled_track_buffer(30, None), 30)

    def _install_broken(self, exc):
        """Make `import ultralytics.trackers.bot_sort` raise `exc`."""
        import sys, types
        names = ("ultralytics", "ultralytics.trackers", "ultralytics.trackers.byte_tracker",
                 "ultralytics.trackers.bot_sort")
        saved = {k: sys.modules.get(k) for k in names}
        pkg = types.ModuleType("ultralytics"); trk = types.ModuleType("ultralytics.trackers")
        bt = types.ModuleType("ultralytics.trackers.byte_tracker"); bt.BYTETracker = object
        sys.modules.update({"ultralytics": pkg, "ultralytics.trackers": trk,
                            "ultralytics.trackers.byte_tracker": bt})
        sys.modules.pop("ultralytics.trackers.bot_sort", None)
        import builtins
        real_import = builtins.__import__
        def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "ultralytics.trackers.bot_sort":
                raise exc
            return real_import(name, globals, locals, fromlist, level)
        builtins.__import__ = fake_import
        def restore():
            builtins.__import__ = real_import
            for k, v in saved.items():
                if v is None: sys.modules.pop(k, None)
                else: sys.modules[k] = v
        self.addCleanup(restore)

    def test_import_error_allows_fallback_in_auto_only(self):
        self._install_broken(ImportError("No module named 'ultralytics'"))
        t = create_person_tracker("player", "auto")
        self.assertEqual(t.backend, "builtin")                      # genuine ImportError -> fallback in auto
        with self.assertRaises(ImportError):                        # explicit backend still fails loudly
            create_person_tracker("player", "ultralytics-botsort")

    def test_module_not_found_is_also_a_genuine_import_error(self):
        self._install_broken(ModuleNotFoundError("No module named 'ultralytics'"))
        self.assertEqual(create_person_tracker("player", "auto").backend, "builtin")

    def test_non_import_errors_are_never_swallowed_by_auto(self):
        for exc in (RuntimeError("CUDA init failed"), OSError("DLL load failed"), ValueError("boom")):
            with self.subTest(exc=type(exc).__name__):
                self._install_broken(exc)
                for backend in ("auto", "ultralytics-botsort", "ultralytics-bytetrack"):
                    with self.assertRaises(type(exc)) as cm:
                        create_person_tracker("player", backend)
                    self.assertIs(cm.exception, exc)               # unchanged, not wrapped into ImportError

    def test_real_ultralytics_botsort_constructs_and_keeps_ids(self):
        try:
            import ultralytics.trackers.bot_sort  # noqa
        except Exception:
            self.skipTest("real ultralytics not installed")
        import cv2
        rng = np.random.default_rng(0)
        frame = cv2.GaussianBlur(rng.integers(0, 255, (478, 848, 3), dtype=np.uint8), (0, 0), 6)
        t = create_person_tracker("player", "ultralytics-botsort", fps=35.97)
        self.assertEqual(t.backend, "ultralytics-botsort")
        ids = set()
        for f in range(30):
            dets = [Detection(np.array([100 + 3 * f, 100, 140 + 3 * f, 200], float), 0.9, "player"),
                    Detection(np.array([400 - 2 * f, 150, 440 - 2 * f, 250], float), 0.85, "player")]
            ids |= {o.track_id for o in t.update(dets, f, None, frame)}
        self.assertEqual(len(ids), 2)                              # no ID churn on two smooth tracks

if __name__ == "__main__": unittest.main()
