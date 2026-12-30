import json, math, unittest
import numpy as np
from tests.match_sim import *
from tests.test_possession_passes import P, a_to_b
from src.match_statistics import build_match_statistics, player_summary, SPEED_BANDS_KMH, DEADBAND_MPS
from src.metric_types import metric, unavailable, jsonable, KINDS, MEASURED, ESTIMATED, LOW_CONFIDENCE, UNAVAILABLE


def run(v, x0=30.0, n=250, y=30.0, **kw):
    s = Sim(**kw)
    for f in range(n): s.step(players={1: (x0 + v * f / 25.0, y)})
    return s


def summ(s, role="player", tid=1): return player_summary(s.an, s.team_of, role, tid)


class TestMetricTypes(unittest.TestCase):
    def test_unavailable_never_carries_a_value(self):
        self.assertIsNone(metric(UNAVAILABLE, 42.0, "x")["value"]); self.assertIsNone(unavailable("why", extra=1)["value"])
        self.assertEqual(unavailable("why")["reason"], "why")

    def test_invalid_kind_rejected_and_kinds_listed(self):
        with self.assertRaises(ValueError): metric("exact", 1)
        self.assertEqual(set(KINDS), {MEASURED, ESTIMATED, LOW_CONFIDENCE, UNAVAILABLE})

    def test_jsonable_handles_numpy_nan_inf(self):
        d = jsonable({"a": np.float64(1.5), "b": np.int64(3), "c": float("nan"), "d": [float("inf"), np.array([1.0, float("nan")])], "e": (1, 2), "f": np.bool_(True)})
        self.assertEqual(d, {"a": 1.5, "b": 3, "c": None, "d": [None, [1.0, None]], "e": [1, 2], "f": True}); json.dumps(d, allow_nan=False)


class TestPlayerMovement(unittest.TestCase):
    def check_bands(self, ps):
        b = ps["speed_bands"]["value"]; self.assertAlmostEqual(sum(b.values()), 1.0, delta=0.01); self.assertEqual(set(b), {n for n, _, _ in SPEED_BANDS_KMH}); return b

    def test_stationary_player_has_no_phantom_distance(self):
        ps = summ(run(0.0)); self.assertEqual(ps["distance_m"]["kind"], MEASURED); self.assertLess(ps["distance_m"]["value"], 0.5)
        self.assertLess(ps["speed"]["value"]["avg_kmh"], 2.0); self.assertGreaterEqual(self.check_bands(ps)["standing_walking"], 0.99)

    def test_walking(self):
        ps = summ(run(1.2)); self.assertAlmostEqual(ps["distance_m"]["value"], 12.0, delta=2.5); self.assertAlmostEqual(ps["speed"]["value"]["avg_kmh"], 4.3, delta=1.0)
        self.assertGreaterEqual(self.check_bands(ps)["standing_walking"], 0.95); self.assertIn("bias_warning", ps["distance_m"])

    def test_jogging(self):
        ps = summ(run(3.0)); self.assertAlmostEqual(ps["distance_m"]["value"], 29.9, delta=2.0); self.assertGreaterEqual(self.check_bands(ps)["jogging"], 0.95)

    def test_running(self):
        ps = summ(run(5.0)); self.assertAlmostEqual(ps["distance_m"]["value"], 49.8, delta=3.0); self.assertAlmostEqual(ps["speed"]["value"]["avg_kmh"], 18.0, delta=1.5)
        self.assertGreaterEqual(self.check_bands(ps)["running"], 0.95); self.assertLess(ps["speed"]["value"]["max_kmh"], 25.0)
        self.assertFalse(ps["distance_m"]["is_lower_bound"]); self.assertEqual(ps["distance_m"]["coverage"], 1.0)

    def test_sprinting(self):
        ps = summ(run(7.5, x0=22.0)); self.assertAlmostEqual(ps["distance_m"]["value"], 74.7, delta=4.0)
        self.assertGreaterEqual(self.check_bands(ps)["sprinting"], 0.9); self.assertGreater(ps["speed"]["value"]["max_kmh"], 25.2)

    def test_mixed_pace_shows_both_bands(self):
        s = Sim(); x = 30.0
        for f in range(250):
            x += (1.0 if f < 125 else 7.0) / 25.0; s.step(players={1: (x, 30.0)})
        b = self.check_bands(summ(s)); self.assertGreater(b["standing_walking"], 0.3); self.assertGreater(b["sprinting"] + b["high_speed"], 0.3)

    def test_direction_reversal_distance(self):
        s = Sim()
        for f in range(250):
            t = f / 25.0; x = 40 + 5 * t if t < 5 else 65 - 5 * (t - 5); s.step(players={1: (x, 30.0)})
        self.assertAlmostEqual(summ(s)["distance_m"]["value"], 50.0, delta=4.0)

    def test_observed_time_and_identity_confidence(self):
        ps = summ(run(5.0)); self.assertEqual(ps["observed_frames"], 250); self.assertEqual(ps["observed_seconds"]["value"], 10.0)
        self.assertEqual(ps["identity_confidence"]["kind"], MEASURED); self.assertAlmostEqual(ps["identity_confidence"]["value"]["mean"], 0.9, places=2)
        s = Sim(); [s.step(players={1: (30, 30)}, idconf={1: None}) for _ in range(40)]
        self.assertEqual(summ(s)["identity_confidence"]["kind"], UNAVAILABLE); self.assertIsNone(summ(s)["identity_confidence"]["value"])
        s = Sim(); [s.step(players={1: (30, 30)}, idconf={1: 0.3}) for _ in range(40)]; self.assertAlmostEqual(summ(s)["identity_confidence"]["value"]["mean"], 0.3, places=2)

    def test_unknown_fps_hides_speed_and_time_and_flags_missing_deadband(self):
        ps = summ(run(5.0, fps=None))
        for k in ("speed", "speed_bands", "observed_seconds"): self.assertEqual(ps[k]["kind"], UNAVAILABLE); self.assertIsNone(ps[k]["value"])
        d = ps["distance_m"]; self.assertEqual(d["kind"], MEASURED); self.assertIn("fps unknown", d["note"]); self.assertIsNone(d["deadband_mps"])

    def test_uncalibrated_pitch_gives_nothing(self):
        s = Sim()
        for f in range(100): s.step(players={1: (30 + f * .2, 30)}, cal=NOCAL)
        ps = summ(s); self.assertEqual(ps["calibrated_positions"], 0); self.assertEqual(ps["observed_frames"], 100)
        for k in ("distance_m", "speed", "speed_bands"): self.assertEqual(ps[k]["kind"], UNAVAILABLE); self.assertIsNone(ps[k]["value"])

    def test_approximate_only_positions_give_no_distance_or_speed(self):
        s = Sim()
        for f in range(100): s.step(players={1: (30 + f * .2, 30)}, cal=FOUR)
        ps = summ(s); self.assertEqual(ps["calibrated_positions"], 0); self.assertGreater(ps["approximate_positions"], 90)
        self.assertEqual(ps["distance_m"]["kind"], UNAVAILABLE); self.assertEqual(ps["speed"]["kind"], UNAVAILABLE)

    def test_partial_calibration_is_labelled_by_coverage_of_observed_frames(self):
        """Regression: frames without calibration create no trajectory point; coverage must still count them."""
        def go(out):
            s = Sim()
            for f in range(250): s.step(players={1: (30 + 5 * f / 25.0, 30.0)}, cal=NOCAL if out[0] <= f < out[1] else None)
            return summ(s)["distance_m"]
        mostly = go((40, 90)); self.assertEqual(mostly["kind"], MEASURED); self.assertTrue(mostly["is_lower_bound"]); self.assertAlmostEqual(mostly["coverage"], 0.8, delta=0.01)
        half = go((40, 190)); self.assertEqual(half["kind"], LOW_CONFIDENCE); self.assertAlmostEqual(half["coverage"], 0.4, delta=0.01); self.assertIn("40%", half["reason"])
        self.assertLess(half["value"], 49.8 - 10)                                                    # the missing stretch is NOT filled in

    def test_id_switch_jump_is_excluded_from_distance(self):
        s = Sim()
        for f in range(250): s.step(players={1: (30 + 5 * f / 25.0, 30.0 + (25.0 if f > 120 else 0.0))})
        d = summ(s)["distance_m"]; self.assertGreaterEqual(d["rejected_implausible_steps"], 1); self.assertLess(d["value"], 54)

    def test_speeds_never_exceed_physical_cap(self):
        for seed in range(5):
            s = Sim(sigma=2.5, seed=seed); rng = np.random.default_rng(seed)
            for f in range(200): s.step(players={1: (40 + rng.normal(0, 0.3), 30 + rng.normal(0, 0.3))})
            sp = summ(s)["speed"]
            if sp["kind"] != UNAVAILABLE: self.assertLessEqual(sp["value"]["max_kmh"], 12.5 * 3.6 + 1e-6)

    def test_goalkeeper_and_referee_summaries(self):
        s = Sim(); [s.step(players={1: (30, 30)}, gks={50: (8, 34)}, refs={90: (52, 30)}) for _ in range(40)]
        g, r = summ(s, "goalkeeper", 50), summ(s, "referee", 90)
        self.assertEqual((g["role"], g["team"], r["role"], r["team"]), ("goalkeeper", UNKNOWN, "referee", UNKNOWN))


def full_match(**kw):
    fr = []
    for _ in range(3):
        fr += a_to_b() + fly(20, P, (52.4, 30), (69.4, 50)) + hold(25, P, 11, off=(-0.6, 0)) + fly(26, P, (69.4, 50), (61.4, 22)) + hold(25, P, 13, off=(-0.6, 0)) + fly(25, P, (61.4, 22), (40.6, 34))
    s = Sim(**kw)
    for f in fr: s.step(**dict(f, gks={50: (8, 34)}, refs={90: (52, 30)}))
    return s


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = full_match(); cls.st = build_match_statistics(cls.s.an, cls.s.an.teams, attack_direction={TEAM_1: 1, TEAM_2: -1})

    def test_structure_and_json_safety(self):
        st = self.st; json.dumps(st, allow_nan=False)
        self.assertEqual(set(st), {"calibration", "tracking", "ball", "possession", "passes", "teams", "separation", "players", "metric_catalog", "legend"})
        self.assertEqual(set(st["legend"]), set(KINDS))

    def test_calibration_and_tracking_sections(self):
        c = self.st["calibration"]; self.assertEqual(c["calibrated_fraction"], 1.0); self.assertEqual(c["frames_processed"], self.s.f); self.assertTrue(c["pitch_dimensions_assumed"])
        self.assertEqual(self.st["tracking"]["unique_track_identities"]["value"], {"player": 6, "goalkeeper": 1, "referee": 1})
        self.assertIn("TRACK identity", self.st["tracking"]["unique_track_identities"]["note"])

    def test_possession_and_passes(self):
        p = self.st["possession"]["summary"]["possession_share"]; self.assertEqual(p["kind"], ESTIMATED); self.assertAlmostEqual(sum(p["value"].values()), 1.0, places=3)
        self.assertGreater(p["value"][TEAM_1], 0.2); self.assertGreater(p["value"][TEAM_2], 0.1)
        self.assertGreater(self.st["possession"]["summary"]["unassigned_fraction"], 0.0)
        c = self.st["passes"]["count"]; self.assertEqual(c["kind"], ESTIMATED); self.assertGreaterEqual(c["value"], 5)
        self.assertEqual(self.st["passes"]["pass_completion"]["kind"], UNAVAILABLE)

    def test_team_sections(self):
        t1, t2 = self.st["teams"][TEAM_1], self.st["teams"][TEAM_2]
        self.assertEqual(t1["unique_track_identities"]["value"], 3); self.assertEqual(t2["unique_track_identities"]["value"], 3)
        self.assertEqual(t1["passing_network"]["kind"], ESTIMATED); edges = {(e["from"], e["to"]): e["count"] for e in t1["passing_network"]["value"]["edges"]}
        self.assertGreaterEqual(edges[(1, 2)], 2)
        self.assertEqual(t1["pass_direction"]["kind"], ESTIMATED); self.assertGreaterEqual(t1["pass_direction"]["value"]["forward"], 2)
        self.assertEqual(t1["heatmap"]["kind"], MEASURED); self.assertIn("defensive_third", t1["heatmap"]["zones"]); self.assertNotIn("grid", t1["heatmap"])
        self.assertEqual(t1["shape"]["kind"], UNAVAILABLE)                                  # only 3 players per team are visible: never invented
        self.assertEqual(self.st["separation"]["kind"], UNAVAILABLE); self.assertIn("identities whose team", self.st["teams"][UNKNOWN]["unique_track_identities"]["note"])

    def test_ball_statistics(self):
        b = self.st["ball"]; self.assertEqual(b["detection_rate"]["kind"], MEASURED); self.assertGreater(b["detection_rate"]["value"], 0.95)
        self.assertEqual(sum(b["frames"].values()), self.s.f); self.assertIn("airborne", b["note"])

    def test_players_section(self):
        self.assertEqual(set(self.st["players"]), {"player:1", "player:2", "player:3", "player:11", "player:12", "player:13", "goalkeeper:50", "referee:90"})
        self.assertEqual(self.st["players"]["player:1"]["team"], TEAM_1); self.assertEqual(self.st["players"]["player:1"]["distance_m"]["kind"], MEASURED)
        self.assertLess(self.st["players"]["player:1"]["distance_m"]["value"], 1.0)         # these players stand still

    def test_metric_catalog_is_honest(self):
        cat = {c["name"]: c for c in self.st["metric_catalog"]}
        for k in ("pass_completion_rate", "formation", "defensive_pressure"): self.assertEqual(cat[k]["kind"], UNAVAILABLE); self.assertTrue(cat[k]["reason"])
        self.assertEqual(cat["possession"]["kind"], ESTIMATED); self.assertEqual(cat["ball_detection_rate"]["kind"], MEASURED); self.assertEqual(cat["pass_direction_progression"]["kind"], ESTIMATED)

    def test_options_and_determinism(self):
        a = json.dumps(build_match_statistics(self.s.an, self.s.an.teams, attack_direction={TEAM_1: 1, TEAM_2: -1}), sort_keys=True)
        self.assertEqual(a, json.dumps(self.st, sort_keys=True))
        g = build_match_statistics(self.s.an, self.s.an.teams, include_heatmap_grids=True, include_players=False)
        self.assertEqual(g["players"], {}); self.assertEqual(len(g["teams"][TEAM_1]["heatmap"]["grid"]), 68)
        self.assertEqual(g["teams"][TEAM_1]["pass_direction"]["kind"], UNAVAILABLE); self.assertIn("attack direction", g["teams"][TEAM_1]["pass_direction"]["reason"])
        self.assertEqual({c["name"]: c for c in g["metric_catalog"]}["pass_direction_progression"]["kind"], UNAVAILABLE)

    def test_uncalibrated_match_yields_no_football_statistics(self):
        s = Sim()
        fr = a_to_b() + a_to_b()
        for f in fr: s.step(**dict(f, cal=NOCAL))
        st = build_match_statistics(s.an, s.an.teams, attack_direction={TEAM_1: 1}); json.dumps(st, allow_nan=False)
        self.assertEqual(st["calibration"]["uncalibrated_fraction"], 1.0)
        self.assertEqual(st["possession"]["summary"]["possession_share"]["kind"], UNAVAILABLE); self.assertEqual(st["passes"]["count"]["kind"], UNAVAILABLE)
        self.assertEqual(st["teams"][TEAM_1]["heatmap"]["kind"], UNAVAILABLE); self.assertEqual(st["teams"][TEAM_1]["shape"]["kind"], UNAVAILABLE)
        self.assertTrue(all(p["distance_m"]["kind"] == UNAVAILABLE for p in st["players"].values()))
        cat = {c["name"]: c for c in st["metric_catalog"]}; self.assertEqual(cat["positions_on_pitch"]["kind"], UNAVAILABLE); self.assertEqual(cat["distance_and_speed"]["kind"], UNAVAILABLE)
        self.assertEqual(st["ball"]["detection_rate"]["kind"], MEASURED)                  # detections exist regardless of calibration

    def test_approximate_calibration_yields_no_metric_statistics(self):
        s = Sim()
        for f in a_to_b() + a_to_b(): s.step(**dict(f, cal=FOUR))
        st = build_match_statistics(s.an, s.an.teams)
        self.assertEqual(st["calibration"]["approximate_fraction"], 1.0); self.assertEqual(st["possession"]["summary"]["possession_share"]["kind"], UNAVAILABLE)
        self.assertEqual(st["teams"][TEAM_1]["heatmap"]["kind"], UNAVAILABLE); self.assertEqual({c["name"]: c for c in st["metric_catalog"]}["distance_and_speed"]["kind"], UNAVAILABLE)

    def test_no_ball_means_no_possession_or_passes(self):
        s = Sim(); [s.step(players=P) for _ in range(200)]; st = build_match_statistics(s.an, s.an.teams)
        self.assertEqual(st["possession"]["summary"]["possession_share"]["kind"], UNAVAILABLE); self.assertEqual(st["passes"]["count"]["kind"], UNAVAILABLE)
        self.assertEqual(st["ball"]["detection_rate"]["value"], 0.0)

    def test_tiny_match_is_never_called_estimated(self):
        s = Sim(); [s.step(**f) for f in hold(30, P, 1)]; st = build_match_statistics(s.an, s.an.teams)
        self.assertNotEqual(st["possession"]["summary"]["possession_share"]["kind"], ESTIMATED)


# ------------------------------------------------------------------------------ property-based validation
VALUE_KEYS = {"value", "grid", "difference_grid", "peak_xy", "centroid_xy", "max_value", "zones", "overlap", "series", "edges", "nodes"}


def walk(o, path="$"):
    yield path, o
    if isinstance(o, dict):
        for k, v in o.items(): yield from walk(v, f"{path}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o): yield from walk(v, f"{path}[{i}]")


def random_match(seed):
    rng = np.random.default_rng(seed)
    fps = [25.0, None, 30.0][int(rng.integers(3))]
    teams = {i: [TEAM_1, TEAM_2, UNKNOWN][int(rng.choice(3, p=[.4, .4, .2]))] for i in range(1, 9)}
    s = Sim(fps=fps, seed=seed, teams=teams); n = int(rng.integers(40, 220))
    mode_cal = str(rng.choice(["good", "four", "none", "mixed"])); mode_ball = str(rng.choice(["none", "random", "held", "flying"]))
    pos = {i: np.array([rng.uniform(25, 80), rng.uniform(15, 55)]) for i in range(1, 9)}; idc = {i: [None, 0.3, 0.9][int(rng.integers(3))] for i in range(1, 9)}
    seg_cal = CAL
    for f in range(n):
        for i in pos: pos[i] = np.clip(pos[i] + rng.normal(0, 0.25, 2), [25, 15], [80, 55])
        vis = {i: tuple(pos[i]) for i in pos if rng.random() < 0.9}
        if f % 30 == 0: seg_cal = [CAL, FOUR, NOCAL][int(rng.integers(3))]
        cal = {"good": CAL, "four": FOUR, "none": NOCAL, "mixed": seg_cal}[mode_cal]
        holder = vis.get(1)
        ball = None if mode_ball == "none" else (tuple(rng.uniform([25, 15], [80, 55])) if mode_ball == "random" else
              (None if holder is None else (holder[0] + .6, holder[1])) if mode_ball == "held" else (35 + (f % 40), 34.0))
        s.step(players=vis, ball=ball, gks={50: (8, 34)} if rng.random() < 0.5 else None, refs={90: tuple(pos[1] + 2)} if rng.random() < 0.3 else None,
               cal=cal, cut=bool(rng.random() < 0.01), idconf=idc, ball_status="detected" if rng.random() < 0.85 else "predicted")
    return s, (None if rng.random() < 0.5 else {TEAM_1: 1, TEAM_2: -1}), bool(rng.random() < 0.5)


class TestUnavailableMetricsNeverCarryValues(unittest.TestCase):
    def test_property_over_randomised_matches(self):
        n_unavail = n_records = 0
        for seed in range(30):
            s, attack, grids = random_match(seed); st = build_match_statistics(s.an, s.an.teams, attack_direction=attack, include_heatmap_grids=grids)
            text = json.dumps(st, allow_nan=False)                                                     # (a) strictly JSON-safe, no NaN/inf anywhere
            for path, d in walk(st):
                if not isinstance(d, dict) or "kind" not in d: continue
                n_records += 1; self.assertIn(d["kind"], KINDS, f"seed {seed} {path}")                  # (b) every record uses the vocabulary
                if d["kind"] == UNAVAILABLE:
                    n_unavail += 1
                    for k in VALUE_KEYS & set(d): self.assertIsNone(d[k], f"seed {seed}: unavailable record carries {k} at {path}")   # (c) the property
                    self.assertTrue(d.get("reason"), f"seed {seed}: unavailable record without reason at {path}")
                elif "value" in d:
                    self.assertIsNotNone(d["value"], f"seed {seed}: {d['kind']} record with value None at {path}")
        self.assertGreater(n_unavail, 100); self.assertGreater(n_records, 1000)

    def test_property_probability_like_numbers_stay_in_range(self):
        for seed in range(30):
            s, attack, _ = random_match(seed); st = build_match_statistics(s.an, s.an.teams, attack_direction=attack)
            for k in ("calibrated_fraction", "approximate_fraction", "uncalibrated_fraction"): self.assertTrue(0 <= st["calibration"][k] <= 1)
            self.assertAlmostEqual(sum(st["calibration"][k] for k in ("calibrated_fraction", "approximate_fraction", "uncalibrated_fraction")), 1.0, places=3)
            ps = st["possession"]["summary"]; self.assertTrue(0 <= ps["assigned_fraction"] <= 1 if "assigned_fraction" in ps else True)
            sh = ps["possession_share"]["value"]
            if sh: self.assertAlmostEqual(sum(sh.values()), 1.0, places=3); self.assertTrue(all(0 <= v <= 1 for v in sh.values()))
            for p in st["players"].values():
                if p["speed_bands"]["value"]: self.assertAlmostEqual(sum(p["speed_bands"]["value"].values()), 1.0, delta=0.01)
                if p["distance_m"]["value"] is not None: self.assertGreaterEqual(p["distance_m"]["value"], 0)
                if p["speed"]["value"]: self.assertLessEqual(p["speed"]["value"]["max_kmh"], 12.5 * 3.6 + 1e-6)

    def test_property_nothing_is_claimed_without_its_prerequisites(self):
        for seed in range(30):
            s, attack, _ = random_match(seed); st = build_match_statistics(s.an, s.an.teams, attack_direction=attack)
            self.assertNotIn("calibration", {})                                                          # (placeholder to keep structure explicit)
            no_cal = st["calibration"]["calibrated_fraction"] == 0; no_ball = st["ball"]["detection_rate"]["value"] == 0
            cat = {c["name"]: c for c in st["metric_catalog"]}
            if no_cal:
                self.assertEqual(st["possession"]["summary"]["possession_share"]["kind"], UNAVAILABLE, seed); self.assertEqual(st["passes"]["count"]["kind"], UNAVAILABLE, seed)
                self.assertEqual(cat["positions_on_pitch"]["kind"], UNAVAILABLE); self.assertEqual(cat["distance_and_speed"]["kind"], UNAVAILABLE)
                for t in (TEAM_1, TEAM_2): self.assertEqual(st["teams"][t]["heatmap"]["kind"], UNAVAILABLE, seed); self.assertEqual(st["teams"][t]["shape"]["kind"], UNAVAILABLE, seed)
                self.assertTrue(all(p["distance_m"]["kind"] == UNAVAILABLE and p["speed"]["kind"] == UNAVAILABLE for p in st["players"].values()), seed)
            if no_ball: self.assertEqual(st["possession"]["summary"]["possession_share"]["kind"], UNAVAILABLE, seed); self.assertEqual(st["passes"]["count"]["kind"], UNAVAILABLE, seed)
            if not s.an.fps:
                self.assertNotEqual(st["possession"]["summary"]["possession_share"]["kind"], ESTIMATED, seed)
                self.assertTrue(all(p["speed"]["kind"] == UNAVAILABLE and p["observed_seconds"]["kind"] == UNAVAILABLE for p in st["players"].values()), seed)
            if not attack: self.assertEqual(cat["pass_direction_progression"]["kind"], UNAVAILABLE)
            for p in st["passes"]["passes"]:
                self.assertEqual(p["direction"] is None, not attack or p["team"] not in attack, seed)

    def test_property_is_deterministic(self):
        for seed in (3, 11, 19):
            a = json.dumps(build_match_statistics(*[random_match(seed)[0].an] * 1), sort_keys=True); b = json.dumps(build_match_statistics(random_match(seed)[0].an), sort_keys=True)
            self.assertEqual(a, b)

if __name__ == "__main__": unittest.main()
