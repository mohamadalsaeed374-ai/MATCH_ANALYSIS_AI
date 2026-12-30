import json, unittest
import numpy as np
from tests.match_sim import *
from src.spatial_analyzer import SpatialAnalyzer, hull_area, PARTIAL_NOTE
from src.metric_types import ESTIMATED, LOW_CONFIDENCE, UNAVAILABLE

# six Team-1 players: rectangle corners 20 x 30 m (area 600) + two interior players
T1 = {1: (40, 20), 2: (60, 20), 3: (60, 50), 4: (40, 50), 5: (50, 30), 6: (48, 40)}
T1_CENTROID = (np.mean([p[0] for p in T1.values()]), np.mean([p[1] for p in T1.values()]))
T2 = {11: (58, 20), 12: (78, 20), 13: (78, 50), 14: (58, 50), 15: (68, 30), 16: (66, 40)}   # same shape shifted +18 m


def play(n, players, **kw):
    s = kw.pop("sim", None) or Sim(); [s.step(players=players, **kw) for _ in range(n)]; return s


class TestHullArea(unittest.TestCase):
    def test_known_shapes(self):
        self.assertAlmostEqual(hull_area(np.array([[0, 0], [10, 0], [10, 10], [0, 10.0]])), 100.0)
        self.assertAlmostEqual(hull_area(np.array([[0, 0], [10, 0], [10, 10], [0, 10], [5, 5.0]])), 100.0)   # interior point changes nothing
        self.assertEqual(hull_area(np.array([[0, 0], [1, 1.0]])), 0.0); self.assertEqual(hull_area(np.array([[0, 0], [1, 1], [2, 2.0]])), 0.0)


class TestTeamShape(unittest.TestCase):
    def test_known_geometry_is_recovered(self):
        s = play(40, T1); r = SpatialAnalyzer().team_shape(s.an, s.team_of, TEAM_1); v = r["value"]
        self.assertEqual(r["kind"], ESTIMATED); self.assertEqual(v["frames_used"], 40); self.assertEqual(v["visible_players"]["median"], 6)
        self.assertAlmostEqual(v["centroid_x_m"]["median"], T1_CENTROID[0], delta=0.6); self.assertAlmostEqual(v["centroid_y_m"]["median"], T1_CENTROID[1], delta=0.6)
        self.assertAlmostEqual(v["lateral_spread_m"]["median"], 30, delta=1.5); self.assertAlmostEqual(v["longitudinal_spread_m"]["median"], 20, delta=1.5)
        self.assertAlmostEqual(v["hull_area_m2"]["median"], 600, delta=40)
        self.assertIn("VISIBLE", r["basis"]); self.assertEqual(r["basis"], PARTIAL_NOTE); json.dumps(r, allow_nan=False)

    def test_fewer_than_five_visible_is_unavailable_with_reason(self):
        s = play(60, {k: T1[k] for k in (1, 2, 3, 4)}); r = SpatialAnalyzer().team_shape(s.an, s.team_of, TEAM_1)
        self.assertEqual(r["kind"], UNAVAILABLE); self.assertIsNone(r["value"]); self.assertIn("max 4", r["reason"])

    def test_threshold_is_exactly_min_visible(self):
        s5 = play(40, {k: T1[k] for k in (1, 2, 3, 4, 5)}); self.assertEqual(SpatialAnalyzer().team_shape(s5.an, s5.team_of, TEAM_1)["kind"], ESTIMATED)
        self.assertEqual(SpatialAnalyzer(min_visible=6).team_shape(s5.an, s5.team_of, TEAM_1)["kind"], UNAVAILABLE)

    def test_few_qualifying_frames_is_low_confidence(self):
        s = play(10, T1); r = SpatialAnalyzer().team_shape(s.an, s.team_of, TEAM_1)
        self.assertEqual(r["kind"], LOW_CONFIDENCE); self.assertIn("qualifying frames", r["reason"]); self.assertIsNotNone(r["value"])

    def test_partial_visibility_is_reported_not_hidden(self):
        s = Sim()
        for f in range(80): s.step(players=T1 if f % 2 == 0 else {k: T1[k] for k in (1, 2, 3)})
        v = SpatialAnalyzer().team_shape(s.an, s.team_of, TEAM_1)["value"]
        self.assertEqual(v["frames_used"], 40); self.assertEqual(v["frames_with_any_player"], 80)

    def test_other_teams_unknown_goalkeepers_and_referees_never_included(self):
        s = play(40, {**T1, **T2, 100: (30, 10), 101: (35, 60)}, gks={50: (8, 34)}, refs={90: (52, 30)})
        a = SpatialAnalyzer(); v = a.team_shape(s.an, s.team_of, TEAM_1)["value"]
        self.assertEqual(v["visible_players"]["median"], 6); self.assertAlmostEqual(v["hull_area_m2"]["median"], 600, delta=40)
        self.assertEqual(a.team_shape(s.an, s.team_of, TEAM_2)["value"]["visible_players"]["median"], 6)

    def test_unknown_team_is_rejected(self):
        s = play(5, T1)
        with self.assertRaises(ValueError): SpatialAnalyzer().team_shape(s.an, s.team_of, UNKNOWN)

    def test_uncalibrated_and_approximate_frames_are_not_used(self):
        s = play(60, T1, cal=NOCAL); r = SpatialAnalyzer().team_shape(s.an, s.team_of, TEAM_1); self.assertEqual(r["kind"], UNAVAILABLE); self.assertIn("no calibrated", r["reason"])
        s = play(60, T1, cal=FOUR); r = SpatialAnalyzer().team_shape(s.an, s.team_of, TEAM_1); self.assertEqual(r["kind"], UNAVAILABLE)     # approximate positions give no hull areas
        s = play(30, T1, cal=FOUR); play(40, T1, sim=s); self.assertEqual(SpatialAnalyzer().team_shape(s.an, s.team_of, TEAM_1)["value"]["frames_used"], 40)

    def test_frame_range_selects_time_window(self):
        s = Sim(); play(30, T1, sim=s); play(30, {k: (p[0] + 10, p[1]) for k, p in T1.items()}, sim=s); a = SpatialAnalyzer(min_frames_for_estimate=10)
        c1 = a.team_shape(s.an, s.team_of, TEAM_1, (0, 29))["value"]["centroid_x_m"]["median"]; c2 = a.team_shape(s.an, s.team_of, TEAM_1, (30, 59))["value"]["centroid_x_m"]["median"]
        self.assertAlmostEqual(c2 - c1, 10, delta=1.0)

    def test_series_is_downsampled_and_well_formed(self):
        s = play(600, T1); v = SpatialAnalyzer(series_points=100).team_shape(s.an, s.team_of, TEAM_1)["value"]
        self.assertLessEqual(len(v["series"]), 100); self.assertTrue(all(len(row) == len(v["series_columns"]) for row in v["series"]))
        self.assertEqual(v["frames_used"], 600)

    def test_no_players_at_all_is_unavailable(self):
        r = SpatialAnalyzer().team_shape(Sim().an, lambda t: TEAM_1, TEAM_1); self.assertEqual(r["kind"], UNAVAILABLE); self.assertIsNone(r["value"])


class TestSeparation(unittest.TestCase):
    def test_centroid_distance_between_teams(self):
        s = play(40, {**T1, **T2}); r = SpatialAnalyzer().separation(s.an, s.team_of, (TEAM_1, TEAM_2))
        self.assertEqual(r["kind"], ESTIMATED); self.assertAlmostEqual(r["value"]["centroid_distance_m"]["median"], 18.0, delta=1.0)
        self.assertEqual(r["basis"], PARTIAL_NOTE); json.dumps(r, allow_nan=False)

    def test_unavailable_when_one_team_barely_visible(self):
        s = play(40, {**T1, **{k: T2[k] for k in (11, 12, 13)}}); r = SpatialAnalyzer().separation(s.an, s.team_of, (TEAM_1, TEAM_2))
        self.assertEqual(r["kind"], UNAVAILABLE); self.assertIsNone(r["value"])

    def test_requires_calibration(self):
        s = play(40, {**T1, **T2}, cal=NOCAL); self.assertEqual(SpatialAnalyzer().separation(s.an, s.team_of, (TEAM_1, TEAM_2))["kind"], UNAVAILABLE)

if __name__ == "__main__": unittest.main()
