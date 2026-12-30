import json, os, tempfile, unittest
from types import SimpleNamespace
import numpy as np, cv2
from tests.cam_sim import make_H, observe, pitch_to_img
from tests.test_homography import HW, SHAPE, CAMS, obs_from
from src.homography import calibrate, PitchCalibrator, CALIBRATED, APPROXIMATE, UNCALIBRATED
from src.tactical_analyzer import (TacticalAnalyzer, render_tactical_frame, PT_CAL, PT_APX, PT_NA)
from src.tracking_pipeline import FrameTracks, TrackingPipeline
from src.player_tracker import TrackOutput
from src.ball_tracker import BallState
from src.detections import Detection
from src.team_assigner import TEAM_1, TEAM_2, UNKNOWN

CAL = calibrate(observe(HW, sigma=1, seed=1), SHAPE)
NONE = calibrate(None, SHAPE)


class FakeTeams:
    def team_of(self, tid): return SimpleNamespace(label=TEAM_1 if tid % 2 else TEAM_2)


def person(tid, role, foot_px, h=60.0, conf=0.9):
    u, v = foot_px
    return TrackOutput(tid, role, np.array([u - 15, v - h, u + 15, v]), 0.9, conf, False, False, 5, 5)


def ft(frame, players=(), gks=(), refs=(), ball=None):
    return FrameTracks(frame, list(players), list(gks), list(refs), ball or BallState("lost", None, None, 0), True, 0, 0)


def px(p, H=HW): return pitch_to_img(H, p)


class TestUncalibratedProducesNoCoordinates(unittest.TestCase):
    def test_no_fake_positions(self):
        a = TacticalAnalyzer(SHAPE, 25.0, FakeTeams(), keep_frames=True)
        f = ft(0, [person(1, "player", px((40, 30)))], [person(2, "goalkeeper", px((8, 34)))], [person(3, "referee", px((52, 30)))],
               BallState("detected", np.array(px((50, 34))), .8, 0))
        tf = a.process(f, NONE)
        self.assertTrue(all(p.status == PT_NA and p.pitch_xy is None and p.uncertainty_m is None for p in tf.points))
        self.assertEqual(tf.ball["status"], PT_NA); self.assertIsNone(tf.ball["pitch_xy"])
        self.assertTrue(any("not calibrated" in n for n in tf.notes)); self.assertEqual(a.trajectories, {})
        self.assertEqual(a.status_counts, {PT_CAL: 0, PT_APX: 0, PT_NA: 3})
        self.assertIsNone(a.distance_m("player", 1)); self.assertIsNone(a.speed_stats("player", 1))
        self.assertTrue(all(p["pitch_xy"] is None for p in tf.to_dict()["points"]))

    def test_expired_calibration_stops_producing_positions(self):
        c = PitchCalibrator(); c.set_anchor(observe(HW), SHAPE); a = TacticalAnalyzer(SHAPE, 25.0)
        self.assertEqual(a.process(ft(0, [person(1, "player", px((40, 30)))]), c.state).points[0].status, PT_CAL)
        c.advance(None, scene_cut=True)
        self.assertEqual(a.process(ft(1, [person(1, "player", px((40, 30)))]), c.state).points[0].status, PT_NA)

    def test_point_above_horizon_unavailable(self):
        H = make_H(**CAMS["low"]); cal = calibrate(observe(H, sigma=0.5, seed=2), SHAPE)
        a = TacticalAnalyzer(SHAPE); tf = a.process(ft(0, [person(1, "player", (640, 30), h=20)]), cal)
        self.assertEqual(tf.points[0].status, PT_NA); self.assertIn("horizon", tf.points[0].reasons[0])


class TestStatusTiers(unittest.TestCase):
    def test_calibrated_points_are_accurate_and_typed(self):
        a = TacticalAnalyzer(SHAPE, 25.0, FakeTeams()); truth = {1: (40, 30), 2: (60, 45), 4: (30, 20)}
        tf = a.process(ft(0, [person(i, "player", px(p)) for i, p in truth.items()], [person(9, "goalkeeper", px((8, 34)))],
                          [person(10, "referee", px((50, 25)))]), CAL)
        by = {(p.role, p.track_id): p for p in tf.points}
        for i, p in truth.items():
            q = by[("player", i)]; self.assertEqual(q.status, PT_CAL, q.reasons)
            self.assertLess(np.linalg.norm(np.array(q.pitch_xy) - p), 0.5); self.assertIsNotNone(q.uncertainty_m)
        self.assertEqual(by[("player", 1)].team, TEAM_1); self.assertEqual(by[("player", 2)].team, TEAM_2)
        self.assertEqual(by[("goalkeeper", 9)].team, UNKNOWN); self.assertEqual(by[("referee", 10)].team, UNKNOWN)

    def test_approximate_calibration_marks_every_point_approximate(self):
        four = calibrate(obs_from(HW, ["L_PA_IN_TOP", "L_PA_IN_BOT", "R_PA_IN_TOP", "R_PA_IN_BOT"]), SHAPE)
        self.assertEqual(four.status, APPROXIMATE)
        a = TacticalAnalyzer(SHAPE, 25.0); tf = a.process(ft(0, [person(1, "player", px((50, 34)))]), four)
        p = tf.points[0]; self.assertEqual(p.status, PT_APX); self.assertIn("approximate", " ".join(p.reasons)); self.assertIsNotNone(p.pitch_xy)
        self.assertTrue(any("approximate" in n for n in tf.notes))
        for f in range(1, 60): a.process(ft(f, [person(1, "player", px((50 + .1 * f, 34)))]), four)
        self.assertIsNone(a.distance_m("player", 1)); self.assertIsNone(a.speed_stats("player", 1))

    def test_extrapolated_position_is_approximate(self):
        H = make_H(**CAMS["end"])
        cal = calibrate(obs_from(H, ["R_PA_IN_TOP", "R_PA_IN_BOT", "R_PARC_TOP", "R_PARC_BOT", "R_PEN_SPOT", "R_GA_IN_TOP", "R_GA_IN_BOT", "R_CORNER_BOT"]), SHAPE)
        self.assertTrue(cal.usable); far = (40.0, 34.0); self.assertTrue(cal.is_extrapolated(far))
        a = TacticalAnalyzer(SHAPE); tf = a.process(ft(0, [person(1, "player", pitch_to_img(H, far))]), cal)
        if tf.points[0].pitch_xy is not None:
            self.assertEqual(tf.points[0].status, PT_APX); self.assertTrue(tf.points[0].extrapolated)

    def test_truncated_box_is_approximate(self):
        a = TacticalAnalyzer(SHAPE); u, _ = px((40, 30)); tf = a.process(ft(0, [person(1, "player", (u, 719.0))]), CAL)
        self.assertTrue(tf.points[0].truncated)
        if tf.points[0].pitch_xy is not None: self.assertEqual(tf.points[0].status, PT_APX)

    def test_position_outside_pitch_flagged_not_hidden(self):
        a = TacticalAnalyzer(SHAPE); tf = a.process(ft(0, [person(1, "player", px((115, 34)))]), CAL); p = tf.points[0]
        if p.pitch_xy is not None:
            self.assertFalse(p.in_bounds); self.assertEqual(p.status, PT_APX); self.assertIn("outside the pitch", " ".join(p.reasons))

    def test_ball_is_never_better_than_approximate(self):
        a = TacticalAnalyzer(SHAPE)
        for st, src in (("detected", "detected"), ("predicted", "predicted")):
            tf = a.process(ft(0, ball=BallState(st, np.array(px((50, 34))), .7 if st == "detected" else None, 0 if st == "detected" else 2)), CAL)
            self.assertEqual(tf.ball["status"], PT_APX); self.assertEqual(tf.ball["source"], src); self.assertIn("air", tf.ball["note"])
            self.assertLess(np.linalg.norm(np.array(tf.ball["pitch_xy"]) - [50, 34]), 0.5)
        self.assertIsNone(a.process(ft(1, ball=BallState("lost", None, None, 0)), CAL).ball)


class TestDistanceAndSpeed(unittest.TestCase):
    def run_player(self, cals=None, fps=25.0, sigma=1.0, jump_at=None, seed=0, n=250, persistent=False):
        rng = np.random.default_rng(seed); a = TacticalAnalyzer(SHAPE, fps)
        for f in range(n):
            p = np.array([30 + 5 * f / 25.0, 30.0])
            if jump_at is not None and (f == jump_at or (persistent and f > jump_at)): p = p + [0, 25.0]   # glitch / ID switch
            u, v = np.array(px(p)) + rng.normal(0, sigma, 2)
            a.process(ft(f, [person(1, "player", (u, v))]), CAL if cals is None else cals(f))
        return a

    def test_distance_and_speed_from_calibrated_run(self):
        a = self.run_player(); d = a.distance_m("player", 1); s = a.speed_stats("player", 1)
        self.assertAlmostEqual(d["distance_m"], 50.0, delta=3.0); self.assertFalse(d["is_lower_bound"]); self.assertEqual(d["coverage"], 1.0)
        self.assertAlmostEqual(s["avg_kmh"], 18.0, delta=1.5); self.assertLess(s["max_kmh"], 25.0)

    def test_heavier_noise_does_not_blow_up_distance(self):
        d = self.run_player(sigma=2.0).distance_m("player", 1)
        self.assertLess(d["distance_m"], 50 * 1.12)

    def test_partial_calibration_gives_labelled_lower_bound(self):
        a = self.run_player(cals=lambda f: NONE if 100 <= f < 150 else CAL)
        d = a.distance_m("player", 1)
        self.assertTrue(d["is_lower_bound"]); self.assertLess(d["distance_m"], 50.0 - 5)      # missing section is NOT filled in
        self.assertGreater(d["distance_m"], 25.0)

    def test_transient_glitch_does_not_inflate_distance(self):
        """A one-frame false position (25 m away) is removed by the median filter before it can add path length."""
        d = self.run_player(jump_at=120).distance_m("player", 1); self.assertLess(d["distance_m"], 50 + 4)

    def test_persistent_id_switch_jump_is_excluded(self):
        """After an ID switch the track follows another person 25 m away for good: the jump must not become 'distance'."""
        d = self.run_player(jump_at=120, persistent=True).distance_m("player", 1)
        self.assertGreaterEqual(d["rejected_implausible_steps"], 1); self.assertLess(d["distance_m"], 50 + 4)
        self.assertGreater(d["distance_m"], 50 - 8)

    def test_speed_and_distance_units_are_invariant_across_stride(self):
        # Fixed 5 m/s run (18 km/h), constant 25 fps source video, different analysis strides.
        speeds, dists = [], []
        for stride in (1, 2, 4, 10):
            a = TacticalAnalyzer(SHAPE, 25.0 / stride, frame_fps=25.0)
            for f in range(0, 250, stride):
                x = 30.0 + 5.0 * (f / 25.0)
                a.trajectories.setdefault(("player", 1), []).append((f, x, 30.0, PT_CAL, 0.5))
                info = a.track_info.setdefault(("player", 1), {"n": 0, "first": f, "last": f, "idc_sum": 0.0, "idc_n": 0, "idc_min": None})
                info["n"] += 1
            st = a.speed_stats("player", 1); d = a.distance_m("player", 1)
            self.assertIsNotNone(st, stride); self.assertIsNotNone(d, stride)
            speeds.append(st["avg_kmh"]); dists.append(d["distance_m"])
        for sp in speeds: self.assertAlmostEqual(sp, 18.0, delta=0.3)
        for di in dists: self.assertAlmostEqual(di, dists[0], delta=1.5)

    def test_stride_does_not_hide_implausible_speed_or_jump(self):
        a = TacticalAnalyzer(SHAPE, 25.0 / 4, frame_fps=25.0)
        # 5 m jump in one 0.16 s interval = 31 m/s (physically impossible), but only 7.8 m/s under the old wrong dt.
        for k, f in enumerate((0, 4, 8, 12, 16, 20)):
            x = 30.0 + (5.0 if f >= 12 else 0.0)
            a.trajectories.setdefault(("player", 1), []).append((f, x, 30.0, PT_CAL, 0.5))
            info = a.track_info.setdefault(("player", 1), {"n": 0, "first": f, "last": f, "idc_sum": 0.0, "idc_n": 0, "idc_min": None}); info["n"] += 1
        d = a.distance_m("player", 1)
        self.assertGreaterEqual(d["rejected_implausible_steps"], 1)
        restored = TacticalAnalyzer.from_state(a.export_state())
        self.assertAlmostEqual(restored.distance_m("player", 1)["distance_m"], d["distance_m"], places=6)

    def test_speed_requires_fps_distance_flags_missing_filter(self):
        a = self.run_player(fps=None); self.assertIsNone(a.speed_stats("player", 1))
        d = a.distance_m("player", 1); self.assertFalse(d["plausibility_filter"]); self.assertIn("fps unknown", d["note"])

    def test_too_little_evidence_gives_none(self):
        a = TacticalAnalyzer(SHAPE, 25.0); a.process(ft(0, [person(1, "player", px((40, 30)))]), CAL)
        self.assertIsNone(a.distance_m("player", 1)); self.assertIsNone(a.distance_m("player", 999))


class TestExportAndRendering(unittest.TestCase):
    def test_json_safe_no_nan(self):
        a = TacticalAnalyzer(SHAPE, 25.0, FakeTeams(), keep_frames=True)
        for f in range(3):
            a.process(ft(f, [person(1, "player", px((40 + f, 30)))], ball=BallState("detected", np.array(px((50, 34))), .8, 0)), CAL)
            a.process(ft(f + 10, [person(1, "player", px((40, 30)))]), NONE)
        json.dumps([x.to_dict() for x in a.frames], allow_nan=False); snap = a.snapshot(); json.dumps(snap, allow_nan=False)
        self.assertEqual(snap["frames_processed"], 6); self.assertTrue(snap["pitch_dimensions_assumed"])
        self.assertEqual(snap["point_status_counts"][PT_NA], 3)

    def test_render_quick_look(self):
        a = TacticalAnalyzer(SHAPE, 25.0, FakeTeams())
        tf = a.process(ft(0, [person(1, "player", px((40, 30))), person(2, "player", px((60, 40)))], ball=BallState("detected", np.array(px((50, 34))), .8, 0)), CAL)
        img = render_tactical_frame(tf); self.assertEqual(img.dtype, np.uint8); self.assertEqual(img.shape[2], 3)
        blank = render_tactical_frame(a.process(ft(0, [person(1, "player", px((40, 30)))]), NONE))
        self.assertEqual(img.shape, blank.shape); self.assertGreater(int(np.abs(img.astype(int) - blank).sum()), 0)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.png"); self.assertTrue(cv2.imwrite(path, img)); self.assertEqual(cv2.imread(path).shape, img.shape)


class TestEndToEnd(unittest.TestCase):
    def test_pipeline_calibrator_analyzer_chain(self):
        rng = np.random.default_rng(0)
        bg = cv2.GaussianBlur((rng.random((720, 1280)) * 255).astype(np.uint8), (0, 0), 2)
        frame = cv2.cvtColor(cv2.normalize(bg, None, 0, 255, cv2.NORM_MINMAX), cv2.COLOR_GRAY2BGR)
        pl = TrackingPipeline(1280, 25, backend="builtin", use_appearance=False, detect_scene_cuts=False)
        cal = PitchCalibrator(); cal.set_anchor(observe(HW), SHAPE); a = TacticalAnalyzer(frame.shape, 25.0)
        spots = {1: (40, 30), 2: (60, 45), 3: (30, 20)}; last = None
        for f in range(6):
            raw = []
            for i, p in spots.items():
                u, v = px(p); raw.append(Detection([u - 15, v - 60, u + 15, v], .9, "player"))
            fts = pl.process(frame, raw, f); self.assertIsNotNone(fts.camera_motion)
            last = a.process(fts, cal.advance_from_frame_tracks(fts))
        self.assertEqual(len(last.points), 3); self.assertTrue(all(p.status == PT_CAL for p in last.points), [p.reasons for p in last.points])
        self.assertEqual(last.calibration["status"], CALIBRATED)

if __name__ == "__main__": unittest.main()
