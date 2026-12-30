import json, os, tempfile, unittest
import numpy as np, cv2
from tests.match_sim import *
from src.heatmap_generator import HeatmapGenerator, render_heatmap, save_heatmap_png, team_of_from_assigner, VISIBILITY_NOTE
from src.metric_types import MEASURED, UNAVAILABLE
from src.pitch_model import PitchModel


def jitter(sim, centers, n=200, spread=0.6, cal=None, rng=None):
    rng = rng or np.random.default_rng(0)
    for _ in range(n):
        pl = {i: (c[0] + rng.normal(0, spread), c[1] + rng.normal(0, spread)) for i, c in centers.items()}
        sim.step(players=pl, cal=cal)
    return sim


class TestHeatmapBasics(unittest.TestCase):
    def test_density_concentrates_where_the_player_was(self):
        s = jitter(Sim(), {1: (30, 20)}); h = HeatmapGenerator().for_track(s.an, "player", 1)
        self.assertTrue(h.available); self.assertEqual(h.quality, "calibrated"); self.assertEqual(h.n_samples, 200)
        self.assertEqual(h.grid.shape, (68, 105)); self.assertAlmostEqual(float(h.grid.sum()), 1.0, places=6)
        self.assertLess(np.hypot(h.peak_xy()[0] - 30, h.peak_xy()[1] - 20), 2.5); self.assertLess(np.hypot(*(np.array(h.centroid_xy()) - [30, 20])), 1.0)
        d = h.to_dict(); self.assertEqual(d["kind"], MEASURED); self.assertIn(VISIBILITY_NOTE, d["notes"]); json.dumps(d, allow_nan=False)

    def test_too_few_samples_is_unavailable_not_a_blob(self):
        s = jitter(Sim(), {1: (30, 20)}, n=10); h = HeatmapGenerator().for_track(s.an, "player", 1)
        self.assertFalse(h.available); self.assertIsNone(h.grid); self.assertIn("usable samples", h.reason)
        d = h.to_dict(); self.assertEqual(d["kind"], UNAVAILABLE); self.assertIsNone(d["grid"]); self.assertNotIn("peak_xy", d)

    def test_unknown_track_and_uncalibrated_pitch_are_unavailable(self):
        s = jitter(Sim(), {1: (30, 20)}, n=60, cal=NOCAL)
        self.assertFalse(HeatmapGenerator().for_track(s.an, "player", 1).available); self.assertFalse(HeatmapGenerator().for_track(s.an, "player", 999).available)

    def test_approximate_samples_excluded_by_default_included_on_request(self):
        s = Sim(); jitter(s, {1: (30, 20)}, n=100, cal=FOUR); jitter(s, {1: (30, 20)}, n=20)
        g = HeatmapGenerator(); h = g.for_track(s.an, "player", 1)
        self.assertFalse(h.available); self.assertEqual(h.n_excluded_approximate, 100); self.assertIn("include_approximate", h.reason)
        h2 = g.for_track(s.an, "player", 1, include_approximate=True)
        self.assertTrue(h2.available); self.assertEqual(h2.quality, "approximate"); self.assertEqual(h2.n_approximate_used, 100)
        self.assertTrue(any("APPROXIMATE" in n for n in h2.notes))
        d2 = h2.to_dict(); self.assertEqual(d2["kind"], "low_confidence"); self.assertTrue(d2["include_approximate"])

    def test_team_heatmap_uses_only_that_teams_players(self):
        s = Sim(); rng = np.random.default_rng(1)
        for _ in range(150):
            pl = {i: (25 + rng.normal(0, .6), 20 + rng.normal(0, .6)) for i in (1, 2)}
            pl.update({i: (80 + rng.normal(0, .6), 50 + rng.normal(0, .6)) for i in (11, 12)}); pl[100] = (50 + rng.normal(0, .6), 34 + rng.normal(0, .6))
            s.step(players=pl, gks={50: (8, 34)}, refs={90: (52, 30)})
        g = HeatmapGenerator(); t1 = g.for_team(s.an, s.team_of, TEAM_1); t2 = g.for_team(s.an, s.team_of, TEAM_2)
        self.assertEqual((t1.identities, t2.identities), (2, 2)); self.assertEqual(t1.n_samples, 300)
        self.assertLess(np.hypot(t1.peak_xy()[0] - 25, t1.peak_xy()[1] - 20), 3); self.assertLess(np.hypot(t2.peak_xy()[0] - 80, t2.peak_xy()[1] - 50), 3)
        self.assertLess(t1.grid[34, 50], 0.002)                          # unknown-team player (id 100), goalkeeper and referee never leak in
        with self.assertRaises(ValueError): g.for_team(s.an, s.team_of, UNKNOWN)

    def test_time_interval_heatmaps(self):
        s = Sim(); rng = np.random.default_rng(2)
        for f in range(200):
            x = 20 if f < 100 else 80; s.step(players={1: (x + rng.normal(0, .6), 34 + rng.normal(0, .6))})
        g = HeatmapGenerator(); a = g.for_track(s.an, "player", 1, frame_range=(0, 99)); b = g.for_track(s.an, "player", 1, frame_range=(100, 199)); full = g.for_track(s.an, "player", 1)
        self.assertLess(a.centroid_xy()[0], 30); self.assertGreater(b.centroid_xy()[0], 70); self.assertAlmostEqual(full.centroid_xy()[0], 50, delta=5)
        self.assertEqual(a.frame_range, (0, 99)); self.assertEqual(a.n_samples, 100)

    def test_uncertain_positions_spread_wider(self):
        pts_sharp = [(i, 50.0, 34.0, "calibrated", 0.5) for i in range(100)]; pts_blur = [(i, 50.0, 34.0, "calibrated", 5.0) for i in range(100)]
        g = HeatmapGenerator(); self.assertGreater(g.build(pts_sharp).grid.max(), 2 * g.build(pts_blur).grid.max())

    def test_points_outside_pitch_are_counted_and_dropped(self):
        pts = [(i, 50.0, 34.0, "calibrated", 1.0) for i in range(40)] + [(i, 200.0, 34.0, "calibrated", 1.0) for i in range(10)]
        h = HeatmapGenerator().build(pts); self.assertEqual(h.n_outside_pitch, 10); self.assertEqual(h.n_samples, 40)

    def test_compare_and_overlap(self):
        g = HeatmapGenerator(); a = g.build([(i, 30.0, 20.0, "calibrated", 1.0) for i in range(60)]); b = g.build([(i, 80.0, 50.0, "calibrated", 1.0) for i in range(60)])
        same = g.compare(a, a); self.assertAlmostEqual(same["overlap"], 1.0, places=3)
        diff = g.compare(a, b); self.assertLess(diff["overlap"], 0.05)
        ab, ba = np.array(g.compare(a, b)["difference_grid"]), np.array(g.compare(b, a)["difference_grid"]); self.assertTrue(np.allclose(ab, -ba))
        na = g.build([]); bad = g.compare(a, na); self.assertEqual(bad["kind"], UNAVAILABLE); self.assertIsNone(bad["difference_grid"])

    def test_zone_shares(self):
        g = HeatmapGenerator(); h = g.build([(i, 15.0, 10.0, "calibrated", 1.0) for i in range(80)])
        z = h.zone_shares(); self.assertAlmostEqual(sum(z["x_thirds_low_to_high"]), 1.0, places=5); self.assertAlmostEqual(sum(z["y_lanes_low_to_high"]), 1.0, places=5)
        self.assertEqual(int(np.argmax(z["x_thirds_low_to_high"])), 0); self.assertNotIn("defensive_third", z)
        z1 = h.zone_shares(+1); self.assertAlmostEqual(z1["defensive_third"], z["x_thirds_low_to_high"][0])
        zm = h.zone_shares(-1); self.assertAlmostEqual(zm["attacking_third"], z["x_thirds_low_to_high"][0])

    def test_custom_pitch(self):
        g = HeatmapGenerator(PitchModel(100, 64, False)); h = g.build([(i, 50.0, 32.0, "calibrated", 1.0) for i in range(50)])
        self.assertEqual(h.grid.shape, (64, 100)); self.assertFalse(h.to_dict()["pitch_dimensions_assumed"])
        self.assertTrue(any("assumed" in n for n in HeatmapGenerator().build([(i, 50.0, 32.0, "calibrated", 1.0) for i in range(50)]).notes))


class TestHeatmapRendering(unittest.TestCase):
    def test_render_and_save(self):
        g = HeatmapGenerator(); h = g.build([(i, 30.0 + (i % 5), 20.0, "calibrated", 1.0) for i in range(100)]); img = render_heatmap(h)
        self.assertEqual(img.dtype, np.uint8); self.assertEqual(img.shape[2], 3)
        un = render_heatmap(g.build([])); self.assertGreater(int(np.abs(img[:, :un.shape[1]].astype(int) - un[:, :img.shape[1]]).sum()), 0)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "h.png"); self.assertTrue(save_heatmap_png(h, p)); self.assertEqual(cv2.imread(p).shape, img.shape)

    def test_heat_is_drawn_where_density_is(self):
        g = HeatmapGenerator(); h = g.build([(i, 20.0, 34.0, "calibrated", 1.0) for i in range(100)]); img = render_heatmap(h, px_per_m=8, margin=36)
        bg = render_heatmap(g.build([]), px_per_m=8, margin=36); x0, y0 = 36, 36 + 30
        hot = img[y0 + 34 * 8, x0 + 20 * 8].astype(int); cold = img[y0 + 34 * 8, x0 + 90 * 8].astype(int)
        self.assertGreater(int(np.abs(hot - bg[y0 + 34 * 8, x0 + 20 * 8]).sum()), 60); self.assertLess(int(np.abs(cold - bg[y0 + 34 * 8, x0 + 90 * 8]).sum()), 30)

if __name__ == "__main__": unittest.main()
