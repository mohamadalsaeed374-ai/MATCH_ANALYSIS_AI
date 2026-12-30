import unittest
import numpy as np, cv2
from src.team_assigner import TeamAssigner, torso_sample, bgr_to_lab, TEAM_1, TEAM_2, UNKNOWN, lab_to_hex
from src.scene_cut import SceneCutDetector
from src.tracking_pipeline import TrackingPipeline
from src.detections import Detection

BURGUNDY = (40, 20, 110); WHITE = (235, 235, 235); YELLOW = (30, 220, 230); GRASS = (50, 140, 60)


def pitch(w=640, h=360, seed=0):
    rng = np.random.default_rng(seed)
    f = np.empty((h, w, 3), np.uint8); f[:] = GRASS
    return np.clip(f + rng.normal(0, 5, f.shape), 0, 255).astype(np.uint8)


def draw_player(frame, cx, cy, color, rng, ph=90, pw=34, light=1.0):
    x1, y1 = int(cx - pw / 2), int(cy - ph / 2)
    c = np.clip(np.array(color) * light, 0, 255)
    cv2.rectangle(frame, (x1, y1 + int(.1 * ph)), (x1 + pw, y1 + int(.55 * ph)), tuple(int(v) for v in c), -1)  # jersey
    cv2.rectangle(frame, (x1 + 4, y1 + int(.55 * ph)), (x1 + pw - 4, y1 + ph), (40, 40, 40), -1)               # shorts/legs
    cv2.rectangle(frame, (x1 + 10, y1), (x1 + pw - 10, y1 + int(.1 * ph)), (120, 150, 200), -1)                 # head
    return np.array([x1, y1, x1 + pw, y1 + ph], float)


def feed(ta, teams, n_frames=15, seed=0, light_jit=0.15, extra=None):
    """teams: {track_id: colour}. Returns nothing; observations go into ta."""
    rng = np.random.default_rng(seed)
    for f in range(n_frames):
        frame = pitch(seed=f)
        boxes = {}
        for k, (tid, col) in enumerate(teams.items()):
            cx, cy = 60 + (k % 10) * 55 + rng.integers(-5, 5), 120 + (k // 10) * 100
            boxes[tid] = draw_player(frame, cx, cy, col, rng, light=1 + rng.uniform(-light_jit, light_jit))
        frame = np.clip(frame.astype(float) + rng.normal(0, 6, frame.shape), 0, 255).astype(np.uint8)
        for tid, b in boxes.items():
            ta.add_observation(tid, frame, b, 0.9)


class TestTeamAssigner(unittest.TestCase):
    def two_teams(self, n=10):
        d = {i: BURGUNDY for i in range(1, n + 1)}; d.update({i: WHITE for i in range(n + 1, 2 * n + 1)}); return d

    def test_separates_two_teams_and_orders_by_hint(self):
        ta = TeamAssigner(); feed(ta, self.two_teams()); m = ta.fit()
        self.assertIsNotNone(m); self.assertTrue(m.hint_matched)
        for i in range(1, 11): self.assertEqual(ta.team_of(i).label, TEAM_1, i)
        for i in range(11, 21): self.assertEqual(ta.team_of(i).label, TEAM_2, i)
        self.assertGreater(m.separation, 40)

    def test_strong_lighting_variation(self):
        ta = TeamAssigner(); feed(ta, self.two_teams(), light_jit=0.3, seed=5); ta.fit()
        wrong = sum(ta.team_of(i).label not in (TEAM_1, UNKNOWN) for i in range(1, 11)) + \
                sum(ta.team_of(i).label not in (TEAM_2, UNKNOWN) for i in range(11, 21))
        self.assertEqual(wrong, 0, "a player was assigned to the WRONG team (UNKNOWN is acceptable, wrong is not)")

    def test_non_burgundy_white_teams_still_split_without_hint_match(self):
        t = {i: (200, 80, 20) for i in range(1, 8)}; t.update({i: (30, 200, 240) for i in range(8, 15)})  # blue vs yellow
        ta = TeamAssigner(); feed(ta, t); m = ta.fit()
        self.assertIsNotNone(m); self.assertFalse(m.hint_matched)
        labs = {ta.team_of(i).label for i in range(1, 8)}; labs2 = {ta.team_of(i).label for i in range(8, 15)}
        self.assertEqual(len(labs), 1); self.assertEqual(len(labs2), 1); self.assertNotEqual(labs, labs2)

    def test_too_few_samples_is_unknown(self):
        ta = TeamAssigner(); feed(ta, self.two_teams(), n_frames=3); ta.fit()
        self.assertEqual(ta.team_of(1).label, UNKNOWN); self.assertIn("few samples", ta.team_of(1).reason)

    def test_never_fitted_is_unknown(self):
        self.assertEqual(TeamAssigner().team_of(99).label, UNKNOWN)

    def test_identical_kits_are_unknown_not_guessed(self):
        ta = TeamAssigner(); feed(ta, {i: WHITE for i in range(1, 21)}); self.assertIsNone(ta.fit())
        self.assertTrue(all(ta.team_of(i).label == UNKNOWN for i in range(1, 21)))
        self.assertIn("status", "status"); self.assertNotEqual(ta.model_status, "ok")

    def test_outlier_colour_is_unknown(self):
        t = self.two_teams(); t[99] = YELLOW                      # e.g. a referee wrongly labelled 'player'
        ta = TeamAssigner(); feed(ta, t); ta.fit()
        self.assertEqual(ta.team_of(99).label, UNKNOWN)
        self.assertEqual(ta.team_of(1).label, TEAM_1)             # real teams unaffected by the outlier

    def test_mixed_history_track_is_unknown(self):
        """Simulates an ID switch: one track id carries both burgundy and white evidence."""
        ta = TeamAssigner(); feed(ta, self.two_teams())
        rng = np.random.default_rng(9)
        for f in range(14):
            fr = pitch(seed=100 + f); b = draw_player(fr, 300, 300, BURGUNDY if f % 2 else WHITE, rng)
            ta.add_observation(500, fr, b, .9)
        ta.fit(); self.assertEqual(ta.team_of(500).label, UNKNOWN)

    def test_ambiguous_and_low_score_observations_ignored(self):
        ta = TeamAssigner(); fr = pitch(); b = draw_player(fr, 300, 200, BURGUNDY, np.random.default_rng(0))
        self.assertFalse(ta.add_observation(1, fr, b, .9, ambiguous=True))
        self.assertFalse(ta.add_observation(1, fr, b, .2))
        self.assertTrue(ta.add_observation(1, fr, b, .9))

    def test_grass_only_crop_gives_no_sample(self):
        fr = pitch(); self.assertIsNone(torso_sample(fr, [100, 100, 140, 190]))

    def test_rename_teams(self):
        ta = TeamAssigner(); ta.set_team_name(TEAM_1, " PSG "); self.assertEqual(ta.display_name(TEAM_1), "PSG")
        with self.assertRaises(ValueError): ta.set_team_name(TEAM_1, "   ")
        with self.assertRaises(ValueError): ta.set_team_name("TEAM_3", "x")

    def test_model_reports_quality_and_colours(self):
        ta = TeamAssigner(); feed(ta, self.two_teams()); d = ta.fit().to_dict()
        self.assertTrue(d["colors"][TEAM_1].startswith("#")); self.assertEqual(d["tracks_per_team"], {TEAM_1: 10, TEAM_2: 10})

    def test_lab_helpers(self):
        self.assertGreater(bgr_to_lab(WHITE)[0], 90); self.assertLess(bgr_to_lab((0, 0, 0))[0], 5)
        self.assertEqual(len(lab_to_hex(bgr_to_lab(BURGUNDY))), 7)


class TestSceneCut(unittest.TestCase):
    def textured(self, seed, base):
        rng = np.random.default_rng(seed)
        img = cv2.GaussianBlur((rng.random((360, 640, 3)) * 80).astype(np.float32), (0, 0), 3) + np.array(base, np.float32)
        return np.clip(img, 0, 255).astype(np.uint8)

    def test_detects_hard_cut_between_different_shots(self):
        d = SceneCutDetector(); a = self.textured(1, (40, 130, 50)); b = self.textured(2, (150, 120, 110))   # pitch vs crowd-like
        flags = [d.update(a), d.update(a), d.update(b), d.update(b)]
        self.assertEqual(flags, [False, False, True, False])

    def test_no_cut_on_pan(self):
        d = SceneCutDetector(); big = self.textured(3, (40, 130, 50)); big = np.tile(big, (1, 2, 1))
        flags = [d.update(big[:, s:s + 640]) for s in range(0, 120, 12)]
        self.assertFalse(any(flags))

    def test_no_cut_on_gradual_brightness_change(self):
        d = SceneCutDetector(); a = self.textured(4, (40, 130, 50))
        flags = [d.update(np.clip(a.astype(float) * (1 + 0.02 * i), 0, 255).astype(np.uint8)) for i in range(10)]
        self.assertFalse(any(flags))

    def test_pipeline_resets_trackers_on_cut_and_never_reuses_ids(self):
        pl = TrackingPipeline(640, 25, backend="builtin", use_camera_motion=False, use_appearance=False)
        a = pitch(seed=1); b = self.textured(7, (150, 120, 110)); box = [300, 200, 334, 290]
        ids_before = ids_after = None; cut_frames = []
        for f in range(12):
            frame = a if f < 6 else b
            ft = pl.process(frame, [Detection(box, .9, "player")], f)
            if ft.scene_cut: cut_frames.append(f)
            if f == 5: ids_before = [t.track_id for t in ft.players]
            if f == 11: ids_after = [t.track_id for t in ft.players]
        self.assertEqual(cut_frames, [6]); self.assertEqual(ids_before, [1])
        self.assertEqual(ids_after, [2], "identity across a camera cut must not be silently carried over")

    def test_pipeline_feeds_team_assigner_players_only(self):
        ta = TeamAssigner(); pl = TrackingPipeline(640, 25, backend="builtin", use_camera_motion=False,
                                                    use_appearance=False, detect_scene_cuts=False, team_assigner=ta)
        rng = np.random.default_rng(0)
        for f in range(8):
            fr = pitch(seed=f)
            pb = draw_player(fr, 200, 200, BURGUNDY, rng); rb = draw_player(fr, 400, 200, YELLOW, rng)
            pl.process(fr, [Detection(pb, .9, "player"), Detection(rb, .9, "referee")], f)
        self.assertEqual(len(ta.samples), 1)                          # only the player track, never the referee

if __name__ == "__main__": unittest.main()
