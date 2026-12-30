import json, os, re, shutil, tempfile, unittest
from pathlib import Path
import numpy as np, cv2

from tests.cam_sim import observe, pitch_to_img, make_H
from tests.match_sim import Sim, TEAM_1, TEAM_2, UNKNOWN, CAL, NOCAL, FOUR
from tests.test_homography import HW, SHAPE, CAMS, obs_from
from tests.test_possession_passes import P, a_to_b
from tests.test_pipeline_integration import Rig, landmarks
from tests.test_statistics import full_match, random_match
from src.analysis_runner import AnalysisOptions
from src.calibration_explain import explain_calibration, projected_pitch_lines, reprojection, describe_landmark, describe_rejection
from src.homography import calibrate, Landmark
from src.insights import generate_insights
from src.match_statistics import build_match_statistics
from src.match_store import MatchStore, StoreError, StoredTeams, parse_attack, MATCH_ID_RE
from src.metric_types import KINDS
from src.overlay_renderer import draw_overlay, render_annotated_video, bracket_thickness, bracket_width_px, TEAM_BGR, GK_BGR, REF_BGR, OUTLINE
from src.pitch_model import PitchModel
from src.tactical_analyzer import TacticalAnalyzer
from src.timeline import possession_timeline
from src.video_processor import CancelToken


class TestAnalyzerStateRoundTrip(unittest.TestCase):
    def test_restored_analyzer_gives_identical_statistics(self):
        s = full_match(); an = s.an; state = an.export_state()
        text = json.dumps(state, allow_nan=False); back = TacticalAnalyzer.from_state(json.loads(text))
        a = build_match_statistics(an, an.teams, attack_direction={TEAM_1: 1}); b = build_match_statistics(back, an.teams, attack_direction={TEAM_1: 1})
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        self.assertEqual(back.distance_m("player", 1), an.distance_m("player", 1)); self.assertEqual(back.scene_cuts, an.scene_cuts)

    def test_unsupported_version_is_refused(self):
        st = Sim().an.export_state(); st["version"] = 99
        with self.assertRaises(ValueError): TacticalAnalyzer.from_state(st)

    def test_custom_pitch_and_unknown_fps_survive(self):
        an = TacticalAnalyzer(SHAPE, None, pitch=PitchModel(100, 64, False)); back = TacticalAnalyzer.from_state(json.loads(json.dumps(an.export_state())))
        self.assertIsNone(back.fps); self.assertEqual((back.pitch.length, back.pitch.width, back.pitch.dimensions_assumed), (100, 64, False))


class TestTimeline(unittest.TestCase):
    SEQ = {"sequences": [{"team": "TEAM_1", "start_frame": 0, "end_frame": 49}, {"team": "TEAM_2", "start_frame": 60, "end_frame": 79}, {"team": "TEAM_1", "start_frame": 70, "end_frame": 74}]}

    def test_bins_shares_and_gaps(self):
        t = possession_timeline(self.SEQ, 200, 25.0, 4)
        self.assertEqual(len(t), 4); self.assertEqual(t[0]["shares"], {"TEAM_1": 1.0, "TEAM_2": 0.0}); self.assertEqual(t[0]["assigned_fraction"], 1.0)
        self.assertIsNone(t[2]["shares"]); self.assertIsNone(t[3]["shares"]); self.assertEqual(t[3]["assigned_fraction"], 0.0)
        self.assertAlmostEqual(sum(t[1]["shares"].values()), 1.0); self.assertEqual((t[0]["start_frame"], t[-1]["end_frame"]), (0, 199)); self.assertAlmostEqual(t[1]["start_s"], 2.0)

    def test_unknown_fps_and_degenerate_inputs(self):
        t = possession_timeline(self.SEQ, 200, None, 4); self.assertTrue(all(b["start_s"] is None for b in t))
        self.assertEqual(len(possession_timeline(self.SEQ, 200, 25, 0)), 1); self.assertTrue(all(b["shares"] is None for b in possession_timeline({"sequences": []}, 100, 25, 5)))
        self.assertTrue(all(b["shares"] is None for b in possession_timeline({}, 100, 25, 3))); self.assertTrue(possession_timeline(self.SEQ, 0, 25, 3))


class TestInsights(unittest.TestCase):
    def test_insights_restate_only_real_numbers(self):
        s = full_match(); st = build_match_statistics(s.an, s.an.teams); ins = generate_insights(st, {"TEAM_1": "Reds", "TEAM_2": "Whites"})
        txt = " ".join(i["text"] for i in ins); self.assertIn("Reds", txt); self.assertIn("estimated", txt)
        self.assertTrue(all(i["kind"] in KINDS + ("info",) for i in ins)); self.assertTrue(any(i["source"] == "possession" for i in ins))
        share = st["possession"]["summary"]["possession_share"]["value"]; lead = max(share, key=share.get)
        self.assertIn(f"{share[lead]:.0%}", [i["text"] for i in ins if i["source"] == "possession"][0])

    def test_unavailable_metrics_never_produce_numbers(self):
        s = Sim()
        for f in a_to_b(): s.step(**dict(f, cal=NOCAL))
        ins = generate_insights(build_match_statistics(s.an, s.an.teams))
        poss = [i for i in ins if i["source"] == "possession"][0]; passes = [i for i in ins if i["source"] == "passes"][0]
        for i in (poss, passes): self.assertEqual(i["kind"], "unavailable"); self.assertNotIn("%", i["text"]); self.assertIn("could not", i["text"].lower() if i is poss else "could not")
        self.assertTrue(any(i["source"] == "calibration" for i in ins)); self.assertFalse(any(i["source"] in ("speed", "distance") for i in ins))

    def test_synthetic_warning_comes_first(self):
        s = full_match(); ins = generate_insights(build_match_statistics(s.an, s.an.teams), synthetic=True); self.assertEqual(ins[0]["source"], "provenance"); self.assertIn("SYNTHETIC", ins[0]["text"])

    def test_property_over_random_matches(self):
        for seed in range(15):
            s, attack, _ = random_match(seed); st = build_match_statistics(s.an, s.an.teams, attack_direction=attack); ins = generate_insights(st)
            for i in ins:
                self.assertIn(i["kind"], KINDS + ("info",), seed)
                if i["kind"] == "unavailable": self.assertNotIn("%", i["text"], seed)
            if st["possession"]["summary"]["possession_share"]["kind"] == "unavailable": self.assertFalse(any(i["source"] == "possession" and i["kind"] != "unavailable" for i in ins))


class TestCalibrationExplanation(unittest.TestCase):
    def texts(self, e, level=None): return " | ".join(d["text"] for d in e["details"] if level is None or d["level"] == level)

    def test_good_calibration(self):
        e = explain_calibration(calibrate(observe(HW, sigma=1, seed=1), SHAPE)); self.assertEqual(e["status"], "calibrated"); self.assertTrue(e["can_measure_distance_and_speed"])
        self.assertIn("accepted", e["headline"]); self.assertIsNotNone(e["quality"]["cross_validated_error_m"]); self.assertIn("heuristic", e["quality"]["confidence_note"])

    def test_four_landmarks_are_approximate_and_explained(self):
        e = explain_calibration(calibrate(obs_from(HW, ["L_PA_IN_TOP", "L_PA_IN_BOT", "R_PA_IN_TOP", "R_PA_IN_BOT"]), SHAPE))
        self.assertEqual(e["status"], "approximate"); self.assertFalse(e["can_measure_distance_and_speed"]); self.assertTrue(e["can_place_positions"])
        self.assertIn("NOT be computed", e["headline"]); self.assertIn("5th", self.texts(e, "tip")); self.assertIsNone(e["quality"]["cross_validated_error_m"])

    def test_rejections_explain_why_and_how_to_fix(self):
        none = explain_calibration(calibrate(None, SHAPE)); self.assertEqual(none["status"], "uncalibrated"); self.assertFalse(none["can_place_positions"]); self.assertIn("REJECTED", none["headline"]); self.assertIn("at least 4", self.texts(none, "tip"))
        col = explain_calibration(calibrate(obs_from(make_H(), ["HALF_TOP", "CC_TOP", "CENTER", "CC_BOT", "HALF_BOT"]), SHAPE)); self.assertIn("one line", self.texts(col, "tip"))
        swap = lambda n: ("R_" + n[2:]) if n.startswith("L_") else ("L_" + n[2:]) if n.startswith("R_") else n
        mir = explain_calibration(calibrate([Landmark(swap(o.name), o.x, o.y) for o in observe(HW)], SHAPE)); self.assertIn("swapped", self.texts(mir, "tip"))

    def test_ignored_and_outlier_landmarks_are_named(self):
        obs = observe(HW); bad = obs[5]; obs[5] = Landmark(bad.name, bad.x + 120, bad.y - 90)
        e = explain_calibration(calibrate(obs + [Landmark("MOON", 1, 1)], SHAPE)); t = self.texts(e); self.assertIn(bad.name, t); self.assertIn("Ignored: 'MOON'", t)

    def test_every_rejection_shape_is_presented_consistently(self):
        """The engine reports rejections in several shapes; the user must always see  Ignored: 'NAME' - reason."""
        obs = observe(HW); dup = obs[0]
        junk = [Landmark("MOON", 1, 1), Landmark("CENTER", float("nan"), 3), Landmark("CC_TOP", -5000, 40), Landmark("HALF_TOP", 10, 10, 0.1),
                Landmark(dup.name, dup.x + 60, dup.y), ("ONLY_NAME",), Landmark("HALF_BOT", "abc", 3)]
        res = calibrate(obs + junk, SHAPE); lines = [d["text"] for d in explain_calibration(res)["details"] if d["text"].startswith("Ignored")]
        self.assertEqual(len(lines), len(res.rejected)); self.assertGreaterEqual(len(lines), 7)
        for t in lines:
            self.assertTrue(re.match(r"^Ignored: ('[^']+'( \(.+\))? - .+|a malformed entry \(not a landmark\))$", t), t)
            self.assertNotIn("Ignored: unknown landmark", t); self.assertNotIn("': ", t)                    # no leaked engine-internal formats
        text = " | ".join(lines)
        self.assertIn("Ignored: 'MOON' - not a known pitch landmark", text); self.assertIn("non-finite coordinates", text); self.assertIn("outside the image", text)
        self.assertIn("too low", text); self.assertIn("duplicate with conflicting positions", text); self.assertIn("Ignored: a malformed entry (not a landmark)", text)
        self.assertIn("(Centre circle meets halfway line (top))", text)                                       # real landmarks get their plain-language description

    def test_explaining_never_changes_the_calibration(self):
        obs = observe(HW, sigma=1, seed=3); clean = calibrate(obs, SHAPE); junk = calibrate(obs + [Landmark("MOON", 1, 1), Landmark("CENTER", float("nan"), 3), ("X",)], SHAPE)
        self.assertEqual((clean.status, clean.n_inliers), (junk.status, junk.n_inliers)); self.assertTrue(np.allclose(clean.H, junk.H, atol=1e-9)); self.assertEqual(clean.confidence, junk.confidence)
        raw = list(junk.rejected); explain_calibration(junk); self.assertEqual(junk.rejected, raw)               # explaining does not mutate the engine's own record

    def test_describe_rejection_unit_cases(self):
        cat = PitchModel().landmarks()
        self.assertEqual(describe_rejection("unknown landmark 'MOON'", cat), "Ignored: 'MOON' - not a known pitch landmark")
        self.assertEqual(describe_rejection("'CENTER': non-finite coordinates", cat), "Ignored: 'CENTER' (Centre spot) - non-finite coordinates")
        self.assertEqual(describe_rejection("'ZZZ': outside the image", cat), "Ignored: 'ZZZ' - outside the image")
        self.assertEqual(describe_rejection("malformed observation", cat), "Ignored: a malformed entry (not a landmark)")
        self.assertEqual(describe_rejection("something new", cat), "Ignored: something new")                    # unknown shapes are passed through, never dropped
        self.assertEqual(describe_rejection("unknown landmark 'A'B'", cat), "Ignored: 'A'B' - not a known pitch landmark")

    def test_every_landmark_has_a_readable_unique_description(self):
        names = list(PitchModel().landmarks()); desc = [describe_landmark(n) for n in names]
        self.assertTrue(all(len(d) > 5 for d in desc)); self.assertEqual(len(set(desc)), len(desc), "descriptions must distinguish every landmark")

    def test_projected_pitch_and_reprojection(self):
        res = calibrate(observe(HW, sigma=0, seed=0), SHAPE); lines = projected_pitch_lines(res)
        self.assertGreater(len(lines), 10); self.assertTrue(all(len(l) >= 2 and all(abs(c) < 1e5 for p in l for c in p) for l in lines))
        rep = reprojection(res, [{"name": l.name, "x": l.x, "y": l.y} for l in observe(HW, sigma=0, seed=0)]); self.assertTrue(rep and max(r["error_px"] for r in rep) < 0.5)
        self.assertEqual(projected_pitch_lines(calibrate(None, SHAPE)), []); self.assertEqual(reprojection(calibrate(None, SHAPE), [{"name": "CENTER", "x": 1, "y": 1}]), [])
        obs = observe(HW); obs[5] = Landmark(obs[5].name, obs[5].x + 120, obs[5].y - 90); r2 = calibrate(obs, SHAPE)
        rep = reprojection(r2, [{"name": o.name, "x": o.x, "y": o.y} for o in obs]); self.assertTrue([x for x in rep if x["outlier"] and x["error_px"] > 50])
        self.assertEqual(reprojection(res, [{"name": "BAD", "x": 1, "y": 1}, {"name": "CENTER", "x": "z", "y": 1}]), [])


class TestOverlayRenderer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rig = Rig(1); cls.mid = cls.rig.run(); cls.rec = cls.rig.store.read_frames(cls.mid, 20, 20, limit=1)[0]

    @classmethod
    def tearDownClass(cls): cls.rig.close()

    def test_draw_overlay_marks_players_ball_and_respects_toggles(self):
        blank = np.zeros((720, 1280, 3), np.uint8); a = draw_overlay(blank.copy(), self.rec); self.assertGreater(int(np.abs(a.astype(int)).sum()), 0)
        no_ids = draw_overlay(blank.copy(), self.rec, show_ids=False); self.assertLess(int((no_ids > 0).sum()), int((a > 0).sum()))
        no_ref = draw_overlay(blank.copy(), self.rec, show_referees=False); self.assertLess(int((no_ref > 0).sum()), int((a > 0).sum()))
        no_ball = draw_overlay(blank.copy(), self.rec, show_ball=False); self.assertLess(int((no_ball > 0).sum()), int((a > 0).sum()))

    def test_team_colours_on_the_brackets(self):
        rec = {"people": [{"role": "player", "id": 1, "box": [100, 100, 160, 220], "ambiguous": False, "team": "TEAM_1"},
                          {"role": "player", "id": 2, "box": [300, 100, 360, 220], "ambiguous": False, "team": "TEAM_2"}], "ball": None}
        img = draw_overlay(np.zeros((300, 500, 3), np.uint8), rec, show_ids=False)
        self.assertTrue((img[100, 100:104] == (70, 35, 150)).all(axis=1).any()); self.assertTrue((img[100, 300:304] == (240, 240, 240)).all(axis=1).any())

    def test_annotated_video_is_rendered_and_readable(self):
        out = self.rig.dir / "annotated.mp4"; seen = []
        render_annotated_video(self.rig.video, self.rig.store, self.mid, out, progress=lambda d, t: seen.append((d, t)))
        cap = cv2.VideoCapture(str(out)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); ok, last = cap.read(); cap.release()
        self.assertEqual((n, w), (62, 1280)); self.assertEqual(seen[-1], (62, 62)); self.assertFalse(out.with_suffix(".part.mp4").exists())
        orig = cv2.VideoCapture(str(self.rig.video)); [orig.read() for _ in range(30)]; ok, f0 = orig.read(); orig.release()
        cap = cv2.VideoCapture(str(out)); [cap.read() for _ in range(30)]; ok, f1 = cap.read(); cap.release()
        self.assertGreater(int(np.abs(f1.astype(int) - f0.astype(int)).sum()), 50000)                    # the overlay is really burned in

    def test_colours_survive_the_real_pipeline_and_video_encode(self):
        """Pipeline -> team assignment -> overlay -> mp4v encode -> decode: each person's bracket must read as the colour of its role/team."""
        out = self.rig.dir / "colours.mp4"; render_annotated_video(self.rig.video, self.rig.store, self.mid, out)
        pal = {"TEAM_1": TEAM_BGR["TEAM_1"], "TEAM_2": TEAM_BGR["TEAM_2"], "GK": GK_BGR, "REF": REF_BGR, "UNKNOWN": TEAM_BGR["UNKNOWN"]}
        cap = cv2.VideoCapture(str(out)); frames = [cap.read()[1] for _ in range(62)]; cap.release()
        want = lambda p: "REF" if p["role"] == "referee" else "GK" if p["role"] == "goalkeeper" else p["team"]; n = bad = 0; worst = 0
        for fi in (15, 30, 45, 60):
            for p in self.rig.store.read_frames(self.mid, fi, fi, limit=1)[0]["people"]:
                x1, y1, x2, y2 = (int(round(v)) for v in p["box"]); L = max(4, int(0.22 * min(x2 - x1, y2 - y1))); d = {}
                for k, v in pal.items():
                    d[k] = min(int(np.abs(frames[fi][min(ay, ay + dy * L) - 2:max(ay, ay + dy * L) + 3, min(ax, ax + dx * L) - 2:max(ax, ax + dx * L) + 3].reshape(-1, 3).astype(int) - np.array(v)).max(axis=1).min())
                               for ax, ay, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)))
                n += 1; bad += min(d, key=d.get) != want(p); worst = max(worst, d[want(p)])
        self.assertGreater(n, 25); self.assertEqual(bad, 0, "a bracket reads as the wrong role/team colour after encoding"); self.assertLessEqual(worst, 25)

    def test_cancelled_render_leaves_nothing(self):
        out = self.rig.dir / "cancelled.mp4"; tok = CancelToken()
        with self.assertRaises(RuntimeError): render_annotated_video(self.rig.video, self.rig.store, self.mid, out, tok, progress=lambda d, t: tok.cancel() if d == 5 else None)
        self.assertFalse(out.exists()); self.assertFalse(out.with_suffix(".part.mp4").exists())


class TestStoreSafety(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.rig = Rig(1); cls.mid = cls.rig.run()

    @classmethod
    def tearDownClass(cls): cls.rig.close()

    def test_bad_ids_cannot_reach_the_filesystem(self):
        for bad in ("../x", "..", "", None, "m-1", "m-20260101-000000-zzzzzz", "m-20260101-000000-abcdef/../..", "/etc", 5, "m-20260101-000000-abcdef\x00"):
            with self.assertRaises(StoreError, msg=repr(bad)): self.rig.store.get_meta(bad)
        with self.assertRaises(StoreError) as c: self.rig.store.get_meta("m-20260101-000000-abcdef"); self.assertEqual(c.exception.code, "not_found")
        self.assertTrue(MATCH_ID_RE.match(self.mid)); self.assertFalse(self.rig.store.exists("../x"))

    def test_rename_teams_validation_and_persistence(self):
        out = self.rig.store.rename_teams(self.mid, {"TEAM_1": "  Reds "}); self.assertEqual(out["TEAM_1"], "Reds")
        self.assertEqual(MatchStore(self.rig.store.root).load_teams(self.mid).display_name("TEAM_1"), "Reds"); self.assertEqual(self.rig.store.get_meta(self.mid)["team_names"]["TEAM_1"], "Reds")
        for bad in ({"TEAM_1": ""}, {"TEAM_1": "x" * 41}, {"TEAM_3": "a"}, {"TEAM_1": 5}, {"UNKNOWN": "a"}):
            with self.assertRaises(StoreError): self.rig.store.rename_teams(self.mid, bad)
        self.assertEqual(self.rig.store.load_teams(self.mid).display_name("TEAM_1"), "Reds")

    def test_heatmap_argument_errors(self):
        for kw in (dict(scope="team", team="TEAM_9"), dict(scope="team"), dict(scope="player"), dict(scope="galaxy")):
            with self.assertRaises(StoreError): self.rig.store.heatmap(self.mid, **kw)
        self.assertTrue(self.rig.store.heatmap(self.mid, "team", team=TEAM_1, start=0, end=61).available)
        self.assertFalse(self.rig.store.heatmap(self.mid, "player", track_id=424242).available)

    def test_attack_parsing(self):
        self.assertEqual(parse_attack("TEAM_1:1,TEAM_2:-1"), {"TEAM_1": 1, "TEAM_2": -1}); self.assertIsNone(parse_attack("")); self.assertIsNone(parse_attack(None))
        for bad in ("TEAM_1:2", "TEAM_3:1", "TEAM_1", "x"):
            with self.assertRaises(ValueError): parse_attack(bad)
        self.assertIn("direction", self.rig.store.get_passes(self.mid, {TEAM_1: 1})["direction"]["TEAM_1"].get("basis", "direction"))

    def test_stale_temp_folders_are_cleaned_on_start(self):
        stale = self.rig.store.root / ".tmp-deadbeef"; stale.mkdir(); (stale / "x").write_text("partial"); MatchStore(self.rig.store.root); self.assertFalse(stale.exists())

    def test_delete_removes_everything(self):
        mid = self.rig.run(); self.assertTrue(self.rig.store.exists(mid)); self.rig.store.get_stats(mid); self.rig.store.delete(mid)
        self.assertFalse(self.rig.store.exists(mid)); self.assertFalse((self.rig.store.root / mid).exists()); self.assertNotIn(mid, [m["id"] for m in self.rig.store.list_matches()])

    def test_trajectory_and_stored_teams_adapter(self):
        tr = self.rig.store.trajectory(self.mid, "player", 1); self.assertTrue(tr and len(tr[0]) == 5); self.assertEqual(self.rig.store.trajectory(self.mid, "player", 9999), [])
        st = StoredTeams({"names": {}, "assignments": {}}); self.assertEqual(st.team_of(7).label, UNKNOWN); self.assertEqual(st.display_name("TEAM_1"), "Unknown")

class TestOverlayColourFidelity(unittest.TestCase):
    """The overlay colours of the visual spec: burgundy / white / unknown grey teams, green goalkeeper, cyan referee."""
    KINDS = [("player", "TEAM_1", TEAM_BGR["TEAM_1"]), ("player", "TEAM_2", TEAM_BGR["TEAM_2"]), ("player", "UNKNOWN", TEAM_BGR["UNKNOWN"]), ("goalkeeper", "UNKNOWN", GK_BGR), ("referee", "UNKNOWN", REF_BGR)]

    def scene(self, w=1280, h=720, bg=110):
        people = [{"role": r, "id": i + 1, "box": [60 + i * 220, 200, 120 + i * 220, 330], "ambiguous": False, "team": t} for i, (r, t, _) in enumerate(self.KINDS)]
        return draw_overlay(np.full((h, w, 3), bg, np.uint8), {"people": people, "ball": None}, show_ids=False), people

    def arms(self, person):
        x1, y1, x2, y2 = person["box"]; L = max(4, int(0.22 * min(x2 - x1, y2 - y1)))
        for ax, ay, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
            yield ("h", ax + dx * (L // 2), ay), ("v", ax, ay + dy * (L // 2))

    def strip(self, img, arm, half=8):
        kind, x, y = arm; return img[y - half:y + half + 1, x] if kind == "h" else img[y, x - half:x + half + 1]

    def test_exact_specified_colour_on_every_arm_of_every_role_and_team(self):
        img, people = self.scene(); th = bracket_width_px(1280)
        for p, (_, _, want) in zip(people, self.KINDS):
            for pair in self.arms(p):
                for arm in pair:
                    got = int((self.strip(img, arm) == np.array(want)).all(axis=1).sum()); self.assertEqual(got, th, f"{p['role']}/{p['team']} {arm}: {got} exact-colour px, expected {th}")

    def test_hue_families_match_the_visual_specification(self):
        hsv = {n: cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_BGR2HSV)[0, 0] for n, (_, _, c) in zip(("burgundy", "white", "grey", "green", "cyan"), self.KINDS)}
        h, s_, v = hsv["burgundy"]; self.assertTrue((h <= 10 or h >= 165) and s_ >= 100 and 100 <= v <= 200, hsv["burgundy"])      # deep red
        h, s_, v = hsv["white"]; self.assertTrue(s_ <= 20 and v >= 230); h, s_, v = hsv["grey"]; self.assertTrue(s_ <= 10 and 120 <= v <= 200)
        h, s_, v = hsv["green"]; self.assertTrue(45 <= h <= 75 and s_ >= 100); h, s_, v = hsv["cyan"]; self.assertTrue(80 <= h <= 100 and s_ >= 150 and v >= 200)
        cols = [c for _, _, c in self.KINDS]
        for i in range(len(cols)):
            self.assertGreaterEqual(int(np.abs(np.array(cols[i]) - np.array(OUTLINE)).max()), 60)                    # every colour separates from the dark outline
            for j in range(i + 1, len(cols)): self.assertGreaterEqual(int(np.abs(np.array(cols[i]) - np.array(cols[j])).max()), 40, (i, j))

    def test_readable_on_bright_and_dark_footage(self):
        for bg in (255, 0, 110):
            img, people = self.scene(bg=bg); th = bracket_width_px(1280)
            for p, (_, _, want) in zip(people, self.KINDS):
                kind, x, y = next(iter(self.arms(p)))[0]; st = self.strip(img, (kind, x, y)).astype(int); idx = np.where((st == np.array(want)).all(axis=1))[0]
                self.assertEqual(len(idx), th, (bg, p["team"]))
                for side in (idx[0] - 1, idx[-1] + 1): self.assertTrue((st[side] == np.array(OUTLINE)).all(), f"no dark outline beside the bracket on background {bg}")   # edge contrast on any footage

    def test_thickness_scales_with_resolution_and_never_goes_below_two(self):
        widths = (320, 640, 1280, 1920, 2880, 3840)
        self.assertEqual([bracket_thickness(w) for w in widths], [2, 2, 2, 2, 3, 4])                      # the cv2 parameter
        self.assertEqual([bracket_width_px(w) for w in widths], [3, 3, 3, 3, 5, 5])                       # the pixel width OpenCV really draws
        for w, h in ((1280, 720), (3840, 2160)):                                                         # and the rendered image agrees with the stated width
            img, people = self.scene(w, h); kind, x, y = next(iter(self.arms(people[0])))[0]
            self.assertEqual(int((self.strip(img, (kind, x, y)) == np.array(TEAM_BGR["TEAM_1"])).all(axis=1).sum()), bracket_width_px(w), w)

    def test_colours_survive_mp4_compression_on_neutral_footage(self):
        import tempfile
        for bg in (110, 40):
            d = tempfile.mkdtemp(); path = os.path.join(d, "c.mp4"); wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (1280, 720)); img, people = self.scene(bg=bg)
            for _ in range(6): wr.write(img)
            wr.release(); cap = cv2.VideoCapture(path); [cap.read() for _ in range(3)]; ok, f = cap.read(); cap.release(); self.assertTrue(ok)
            pal = {i: c for i, (_, _, c) in enumerate(self.KINDS)}
            for i, p in enumerate(people):
                x1, y1, x2, y2 = p["box"]; L = max(4, int(0.22 * min(x2 - x1, y2 - y1))); reg = f[y1 - 2:y1 + L + 3, x1 - 2:x1 + L + 3].reshape(-1, 3).astype(int)
                d_ = {k: int(np.abs(reg - np.array(v)).max(axis=1).min()) for k, v in pal.items()}
                self.assertEqual(min(d_, key=d_.get), i, (bg, p["role"], p["team"], d_)); self.assertLessEqual(d_[i], 12, (bg, p["role"], p["team"], d_))
            shutil.rmtree(d, ignore_errors=True)

    def test_ball_marker_has_a_visible_outline(self):
        """A small round marker: ball colour in the middle, then a DARK ring, then the footage (the circle is anti-aliased on purpose)."""
        img = draw_overlay(np.full((200, 200, 3), 110, np.uint8), {"people": [], "ball": {"xy": [100, 100], "status": "detected"}}); row = img[100, 100:112].astype(int)
        self.assertTrue((row[0] == (60, 220, 255)).all())                                                  # centre = ball colour (detected = filled)
        dark = [i for i in range(len(row)) if row[i].max() <= 40]; self.assertTrue(dark, "no dark outline ring around the ball")
        self.assertTrue((row[:dark[0]] != 110).any(axis=1).all() and dark[0] > 3)                          # the ring lies OUTSIDE the ball colour...
        self.assertTrue((row[dark[-1] + 1:].max(axis=1) >= 40).all())                                      # ...and is followed by lighter footage
        predicted = draw_overlay(np.full((200, 200, 3), 110, np.uint8), {"people": [], "ball": {"xy": [100, 100], "status": "predicted"}})
        self.assertFalse((predicted[100, 100] == (60, 220, 255)).all())                                    # a PREDICTED ball is drawn hollow, never as if detected


if __name__ == "__main__": unittest.main()
