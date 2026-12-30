"""END-TO-END pipeline tests on SYNTHETIC data: video file -> detector -> tracking -> team assignment -> calibration ->
tactical analysis -> statistics -> persistence -> reopen. Passing here proves the plumbing, NOT accuracy on real football footage."""
import json, os, shutil, tempfile, unittest
from pathlib import Path
import numpy as np, cv2

from tests.cam_sim import observe
from tests.match_sim import hold, fly, TEAM_1, TEAM_2, UNKNOWN
from tests.test_homography import HW
from tests.test_possession_passes import P, a_to_b
from tests.synthetic_detector import SyntheticTestDetector, render_scene
from src.homography import apply_h
from src.analysis_runner import (AnalysisOptions, AnalysisError, AnalysisCancelled, analyze_into_store, run_analysis, _provenance)
from src.detections import iou_matrix
from src.match_store import MatchStore, StoreError
from src.match_statistics import build_match_statistics
from src.tactical_analyzer import TacticalAnalyzer
from src.video_processor import CancelToken, VideoInfo

EXTRA = dict(gks={50: (14, 34)}, refs={90: (45, 56)})


def scene(n_cycles=2):
    return [dict(f, **EXTRA) for f in (a_to_b() * n_cycles)]


def landmarks(sigma=1.0, seed=1):
    return [{"name": l.name, "x": l.x, "y": l.y} for l in observe(HW, sigma=sigma, seed=seed)]


class Rig:
    """Renders the scripted match to a real mp4 once and offers helpers."""
    def __init__(self, n_cycles=2):
        self.dir = Path(tempfile.mkdtemp()); self.video = self.dir / "scene.mp4"; self.frames = scene(n_cycles)
        self.gt = render_scene(self.video, self.frames); self.store = MatchStore(self.dir / "matches")

    def det(self, stride=1, **kw): return SyntheticTestDetector(self.gt, stride, **kw)

    def run(self, options=None, detector=None, **kw):
        o = options or AnalysisOptions(anchors=[{"frame": 0, "landmarks": landmarks()}], pitch_dimensions_confirmed=True)
        return analyze_into_store(self.store, self.video, o, detector or self.det(), display_name="scene.mp4", **kw)

    def close(self): shutil.rmtree(self.dir, ignore_errors=True)


class TestFullPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rig = Rig(2); cls.mid = cls.rig.run(); cls.meta = cls.rig.store.get_meta(cls.mid)
        cls.stats = cls.rig.store.get_stats(cls.mid)

    @classmethod
    def tearDownClass(cls): cls.rig.close()

    def gt_map(self, frame=15):
        """track id -> ground-truth role/team group, matched by box overlap at one frame."""
        rec = self.rig.store.read_frames(self.mid, frame, frame, limit=1)[0]; gt = self.rig.gt[frame]
        out = {}
        for p in rec["people"]:
            m = iou_matrix(np.array([p["box"]]), np.array([g.box for g in gt]))[0]; j = int(m.argmax())
            if m[j] > 0.5: out[(p["role"], p["id"])] = (gt[j].box.mean(0), p)
        return out

    def test_provenance_marks_the_analysis_synthetic(self):
        self.assertTrue(self.meta["synthetic"]); self.assertEqual(self.meta["provenance"]["kind"], "synthetic_test")
        self.assertTrue(self.meta["warnings"][0].startswith("SYNTHETIC TEST DATA"))
        self.assertEqual(self.rig.store.list_matches()[0]["synthetic"], True)

    def test_every_stage_ran(self):
        m = self.meta; self.assertEqual(m["frames_processed"], 124); self.assertEqual(m["video"]["width"], 1280)
        self.assertIn(m["tracker_backend"], ("builtin", "ultralytics-botsort", "ultralytics-bytetrack"))
        self.assertEqual(m["calibration_log"][0]["adopted"], True); self.assertEqual(m["calibration_log"][0]["result"]["status"], "calibrated")
        self.assertEqual(self.stats["calibration"]["calibrated_fraction"], 1.0); self.assertEqual(self.stats["tracking"]["unique_track_identities"]["value"],
                                                                                                    {"player": 6, "goalkeeper": 1, "referee": 1})

    def test_teams_are_assigned_correctly_from_the_video_pixels(self):
        """Teams come from jersey colours in the rendered video. Ground truth: scripted ids 1-3 wear burgundy (TEAM_1), 11-13 white (TEAM_2)."""
        from tests.cam_sim import pitch_to_img
        teams = self.rig.store.load_teams(self.mid); self.assertEqual(self.meta["team_status"], "ok")
        pos = {1: (40, 34), 2: (53, 30), 3: (53, 44), 11: (70, 50), 12: (75, 20), 13: (62, 22)}; wrong = unknown = checked = 0
        for (role, tid), (_, p) in self.gt_map().items():
            if role != "player": continue
            foot = np.array([(p["box"][0] + p["box"][2]) / 2, p["box"][3]])          # which scripted player is this tracker id?
            gid = min(pos, key=lambda g: np.hypot(*(np.array(pitch_to_img(HW, pos[g])) - foot)))
            want = TEAM_1 if gid <= 10 else TEAM_2; got = teams.team_of(tid).label; checked += 1
            if got == UNKNOWN: unknown += 1
            elif got != want: wrong += 1
        self.assertEqual((checked, wrong, unknown), (6, 0, 0), "every tracked player must land in the right team")

    def test_tactical_positions_match_the_scripted_truth(self):
        an = self.rig.store.load_analyzer(self.mid); errs = []
        truth = {(75, 20), (70, 50), (62, 22), (40, 34), (53, 30), (53, 44), (14, 34), (45, 56)}
        for key, pts in an.trajectories.items():
            cal = np.array([[p[1], p[2]] for p in pts if p[3] == "calibrated"]); self.assertGreater(len(cal), 60)
            m = cal.mean(0); errs.append(min(np.hypot(m[0] - t[0], m[1] - t[1]) for t in truth))
        self.assertLess(max(errs), 1.5, errs)

    def test_possession_passes_and_ball(self):
        p = self.stats["possession"]["summary"]["possession_share"]; self.assertIn(p["kind"], ("estimated", "low_confidence")); self.assertEqual(p["value"]["TEAM_1"], 1.0)
        c = self.stats["passes"]["count"]; self.assertGreaterEqual(c["value"], 1); self.assertEqual(self.stats["passes"]["pass_completion"]["kind"], "unavailable")
        self.assertGreater(self.stats["ball"]["detection_rate"]["value"], 0.95)

    def test_static_players_do_not_accumulate_phantom_distance(self):
        for k, pl in self.stats["players"].items(): self.assertLess(pl["distance_m"]["value"], 1.5, k)

    def test_saved_analysis_reopens_without_the_video_or_rerunning(self):
        d = Path(tempfile.mkdtemp()); rig = Rig(1)
        try:
            mid = rig.run(); before = {"stats": rig.store.get_stats(mid), "meta": rig.store.get_meta(mid),
                                       "heat": rig.store.heatmap(mid, "team", team=TEAM_1).to_dict(), "passes": rig.store.get_passes(mid),
                                       "poss": rig.store.get_possession(mid), "frames": rig.store.read_frames(mid, 0, None, limit=5000)}
            os.remove(rig.video)                                                                   # the source video is gone
            again = MatchStore(rig.store.root)                                                     # brand-new store: no caches
            self.assertEqual(again.get_meta(mid), before["meta"]); self.assertEqual(again.get_stats(mid), before["stats"])
            self.assertEqual(again.heatmap(mid, "team", team=TEAM_1).to_dict(), before["heat"]); self.assertEqual(again.get_passes(mid), before["passes"])
            self.assertEqual(again.get_possession(mid), before["poss"]); self.assertEqual(again.read_frames(mid, 0, None, limit=5000), before["frames"])
            fresh = build_match_statistics(again.load_analyzer(mid), again.load_teams(mid))        # recomputed from restored state == saved stats
            self.assertEqual(json.dumps(fresh, sort_keys=True), json.dumps(before["stats"], sort_keys=True))
        finally: rig.close(); shutil.rmtree(d, ignore_errors=True)

    def test_frame_records(self):
        recs = self.rig.store.read_frames(self.mid, 0, None, limit=5000); self.assertEqual(len(recs), 124)
        self.assertEqual([r["f"] for r in recs], list(range(124))); self.assertAlmostEqual(recs[25]["t"], 1.0, places=3)
        full = [r for r in recs[5:] if len(r["people"]) == 8]; self.assertGreater(len(full), 100)
        cal = [p for r in recs[5:] for p in r["people"] if p["status"] == "calibrated"]; self.assertGreater(len(cal), 600)
        self.assertTrue(all(p["pitch_xy"] is not None for p in cal)); self.assertTrue(any(r["ball"] for r in recs))
        self.assertTrue(all(p["team"] in (TEAM_1, TEAM_2) for r in recs[10:] for p in r["people"] if p["role"] == "player"))
        self.assertTrue(all(p["team"] == UNKNOWN for r in recs for p in r["people"] if p["role"] != "player"))
        self.assertEqual(len(self.rig.store.read_frames(self.mid, 10, 30, step=5)), 5); self.assertEqual(len(self.rig.store.read_frames(self.mid, 0, None, limit=7)), 7)
        self.assertEqual(self.rig.store.read_frames(self.mid, 500, 600), []); self.assertEqual(self.rig.store.read_frames(self.mid, 30, 10), [])
        r = self.rig.store.frame_at(self.mid, 60); self.assertEqual((r["f"], r["gap"]), (60, 0)); self.assertIsNone(self.rig.store.frame_at(self.mid, -1))
        self.assertEqual(self.rig.store.frame_at(self.mid, 9999)["f"], 123)

    def test_json_files_are_strictly_valid(self):
        for name in ("meta.json", "stats.json", "state.json", "teams.json", "frames_index.json"):
            json.loads((self.rig.store.root / self.mid / name).read_text(), parse_constant=lambda c: self.fail(f"{name} contains {c}"))


class TestCalibrationInThePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.rig = Rig(1)

    @classmethod
    def tearDownClass(cls): cls.rig.close()

    def positions(self, mid):
        recs = self.rig.store.read_frames(mid, 0, None, limit=5000); return recs, [p for r in recs for p in r["people"]]

    def test_no_calibration_means_no_positions_but_tracking_and_teams_still_work(self):
        mid = self.rig.run(AnalysisOptions()); recs, ppl = self.positions(mid); st = self.rig.store.get_stats(mid)
        self.assertTrue(ppl and all(p["pitch_xy"] is None and p["status"] == "unavailable" for p in ppl)); self.assertTrue(all(len(p["box"]) == 4 for p in ppl))
        self.assertTrue(any("no pitch calibration" in w for w in self.rig.store.get_meta(mid)["warnings"]))
        self.assertEqual(st["possession"]["summary"]["possession_share"]["kind"], "unavailable"); self.assertEqual(st["passes"]["count"]["kind"], "unavailable")
        self.assertEqual(st["teams"]["TEAM_1"]["heatmap"]["kind"], "unavailable"); self.assertTrue(all(p["distance_m"]["kind"] == "unavailable" for p in st["players"].values()))
        self.assertEqual(self.rig.store.heatmap(mid, "team", team=TEAM_1).available, False)
        self.assertEqual(self.rig.store.load_teams(mid).team_of(next(p["id"] for p in ppl if p["role"] == "player")).label in (TEAM_1, TEAM_2), True)
        self.assertGreater(st["ball"]["detection_rate"]["value"], 0.9)                       # ball detection does not depend on calibration

    def test_rejected_calibrations_are_never_used(self):
        few = landmarks()[:3]; names = {l["name"] for l in landmarks()}
        swap = lambda n: ("R_" + n[2:]) if n.startswith("L_") else ("L_" + n[2:]) if n.startswith("R_") else n
        mirrored = [dict(l, name=swap(l["name"])) for l in landmarks()]
        for label, lms, reason in (("too few", few, "at least 4"), ("mirrored", mirrored, "MIRRORED")):
            mid = self.rig.run(AnalysisOptions(anchors=[{"frame": 0, "landmarks": lms}])); meta = self.rig.store.get_meta(mid); log = meta["calibration_log"][0]
            self.assertFalse(log["adopted"], label); self.assertEqual(log["result"]["status"], "uncalibrated"); self.assertTrue(any(reason in r for r in log["result"]["reasons"]), label)
            self.assertTrue(any("every calibration attempt was rejected" in w for w in meta["warnings"]))
            self.assertTrue(all(p["pitch_xy"] is None for p in self.positions(mid)[1]), label)

    def test_late_anchor_applies_from_its_frame(self):
        mid = self.rig.run(AnalysisOptions(anchors=[{"frame": 30, "landmarks": landmarks()}])); recs, _ = self.positions(mid)
        before = [p for r in recs if r["f"] < 30 for p in r["people"]]; after = [p for r in recs if r["f"] >= 30 for p in r["people"]]
        # the anchor is now also propagated backwards: earlier frames get positions that agree with the anchor's own frame
        self.assertTrue(all(p["pitch_xy"] is not None for p in before)); self.assertTrue(any(p["status"] == "calibrated" for p in after))
        # ...and they are accurate: compare every one with the scripted truth of that exact frame
        errs = []
        for r in recs:
            if r["f"] >= 30: continue
            gt = [g for g in self.rig.gt[r["f"]] if g.role != "ball"]
            for p in r["people"]:
                m = iou_matrix(np.array([p["box"]]), np.array([g.box for g in gt]))[0]; j = int(m.argmax()); self.assertGreater(m[j], 0.5)
                x1, _, x2, y2 = gt[j].box; truth = apply_h(np.linalg.inv(HW), [[(x1 + x2) / 2, y2]])[0][0]
                errs.append(float(np.hypot(*(np.array(p["pitch_xy"]) - truth))))
        self.assertGreater(len(errs), 100); self.assertLess(max(errs), 1.5)
        self.assertEqual(self.rig.store.get_meta(mid)["calibration_log"][0]["applied_frame"], 30)

    def test_anchor_inside_a_stride_gap_is_never_applied_to_a_different_frame(self):
        mid = self.rig.run(AnalysisOptions(stride=2, anchors=[{"frame": 31, "landmarks": landmarks()}]), detector=self.rig.det(stride=2))
        entry = self.rig.store.get_meta(mid)["calibration_log"][0]
        self.assertFalse(entry["adopted"]); self.assertIsNone(entry["applied_frame"]); self.assertIn("stride", entry["skip_reason"])
        mid2 = self.rig.run(AnalysisOptions(stride=2, anchors=[{"frame": 32, "landmarks": landmarks()}]), detector=self.rig.det(stride=2))
        self.assertEqual(self.rig.store.get_meta(mid2)["calibration_log"][0]["applied_frame"], 32)

    def test_a_worse_second_anchor_does_not_replace_a_good_one(self):
        mid = self.rig.run(AnalysisOptions(anchors=[{"frame": 0, "landmarks": landmarks()}, {"frame": 20, "landmarks": landmarks()[:3]}]))
        log = self.rig.store.get_meta(mid)["calibration_log"]; self.assertTrue(log[0]["adopted"]); self.assertFalse(log[1]["adopted"])
        recs, _ = self.positions(mid); self.assertTrue(all(p["status"] == "calibrated" for r in recs[25:] for p in r["people"]))

    def test_unconfirmed_pitch_size_is_flagged_everywhere(self):
        mid = self.rig.run(AnalysisOptions(anchors=[{"frame": 0, "landmarks": landmarks()}])); meta = self.rig.store.get_meta(mid)
        self.assertTrue(any("pitch size assumed" in w for w in meta["warnings"])); self.assertTrue(self.rig.store.get_stats(mid)["calibration"]["pitch_dimensions_assumed"])
        mid2 = self.rig.run(AnalysisOptions(anchors=[{"frame": 0, "landmarks": landmarks()}], pitch_dimensions_confirmed=True)); self.assertFalse(self.rig.store.get_stats(mid2)["calibration"]["pitch_dimensions_assumed"])


class TestStrideFpsAndFailures(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.rig = Rig(1)

    @classmethod
    def tearDownClass(cls): cls.rig.close()

    def leftovers(self): return [p.name for p in self.rig.store.root.iterdir() if p.name.startswith(".tmp-")]

    def test_stride_changes_effective_rate_and_frame_numbers(self):
        mid = self.rig.run(AnalysisOptions(stride=2, anchors=[{"frame": 0, "landmarks": landmarks()}]), detector=self.rig.det(stride=2)); m = self.rig.store.get_meta(mid)
        self.assertEqual(m["frames_processed"], 31); self.assertAlmostEqual(m["effective_fps"], 12.5); self.assertTrue(any("stride 2" in w for w in m["warnings"]))
        recs = self.rig.store.read_frames(mid, 0, None, limit=500); self.assertEqual([r["f"] for r in recs], list(range(0, 62, 2))); self.assertAlmostEqual(recs[3]["t"], 6 / 25, places=3)
        self.assertEqual(self.rig.store.get_stats(mid)["calibration"]["frames_processed"], 31)

    def test_unknown_frame_rate_is_reported_and_speed_is_unavailable(self):
        import src.analysis_runner as ar
        real = ar.probe
        ar.probe = lambda p: VideoInfo(**{**real(p).to_dict(), "fps": 0.0, "duration_s": 0.0})
        try: mid = self.rig.run()
        finally: ar.probe = real
        m = self.rig.store.get_meta(mid); st = self.rig.store.get_stats(mid)
        self.assertFalse(m["video"]["fps_known"]); self.assertTrue(any("frame rate unknown" in w for w in m["warnings"]))
        self.assertTrue(all(r["t"] is None for r in self.rig.store.read_frames(mid, 0, None, limit=100)))
        self.assertTrue(all(p["speed"]["kind"] == "unavailable" and p["observed_seconds"]["kind"] == "unavailable" for p in st["players"].values()))
        self.assertNotEqual(st["possession"]["summary"]["possession_share"]["kind"], "estimated")
        mid2 = self.rig.run(AnalysisOptions(fps_override=25.0, anchors=[{"frame": 0, "landmarks": landmarks()}])); self.assertTrue(self.rig.store.get_meta(mid2)["video"]["fps_known"])

    def test_cancel_leaves_no_trace_and_does_not_touch_saved_matches(self):
        saved = self.rig.run(); n = len(self.rig.store.list_matches()); tok = CancelToken(); det = self.rig.det()
        with self.assertRaises(AnalysisCancelled): self.rig.run(detector=det, token=tok, progress=lambda d, t, i: tok.cancel() if d == 10 else None)
        self.assertEqual(len(self.rig.store.list_matches()), n); self.assertEqual(self.leftovers(), []); self.assertTrue(self.rig.store.exists(saved))
        self.assertEqual(self.rig.store.get_stats(saved)["calibration"]["frames_processed"], 62)

    def test_pause_and_resume_complete_normally(self):
        import threading, time
        tok = CancelToken(); res = {}
        t = threading.Thread(target=lambda: res.setdefault("mid", self.rig.run(token=tok, progress=lambda d, tt, i: tok.pause() if d == 5 else None))); t.start()
        time.sleep(0.6); self.assertTrue(t.is_alive()); tok.resume(); t.join(timeout=60); self.assertIn("mid", res)

    def test_detector_failure_leaves_no_trace(self):
        n = len(self.rig.store.list_matches())
        with self.assertRaises(RuntimeError): self.rig.run(detector=self.rig.det(fail_at=7))
        self.assertEqual(len(self.rig.store.list_matches()), n); self.assertEqual(self.leftovers(), [])

    def test_model_missing_is_a_clear_error(self):
        from src.detector_factory import create_detector
        from src.detector import ModelMissingError
        class Missing:
            kind = "yolo"; is_synthetic = False
            def detect(self, f): raise ModelMissingError("Real detection is unavailable: test")
        with self.assertRaises(AnalysisError) as c: self.rig.run(detector=Missing())
        self.assertEqual(c.exception.code, "model_missing"); self.assertEqual(self.leftovers(), [])

    def test_detector_must_declare_its_kind(self):
        class Anonymous:
            def detect(self, f): return []
        with self.assertRaises(AnalysisError) as c: self.rig.run(detector=Anonymous())
        self.assertEqual(c.exception.code, "invalid_detector"); self.assertEqual(self.leftovers(), [])

    def test_corrupt_video_is_reported(self):
        bad = self.rig.dir / "bad.mp4"; bad.write_bytes(b"not a video" * 50)
        with self.assertRaises(AnalysisError) as c: analyze_into_store(self.rig.store, bad, AnalysisOptions(), self.rig.det())
        self.assertEqual(c.exception.code, "video_unreadable"); self.assertEqual(self.leftovers(), [])

    def test_max_frames_limits_the_run(self):
        mid = self.rig.run(AnalysisOptions(max_frames=20, anchors=[{"frame": 0, "landmarks": landmarks()}])); self.assertEqual(self.rig.store.get_meta(mid)["frames_processed"], 20)

    def test_progress_reports_total_and_monotonic_counts(self):
        seen = []; self.rig.run(progress=lambda d, t, i: seen.append((d, t, i)))
        self.assertEqual(seen[-1][:2], (62, 62)); self.assertEqual([s[0] for s in seen], list(range(1, 63)))


class TestProvenanceAndDetectorTransparency(unittest.TestCase):
    def test_synthetic_flag_logic(self):
        class Y: kind = "yolo"; is_synthetic = False
        class Y2: kind = "yolo"; is_synthetic = True
        self.assertFalse(_provenance(Y())["synthetic"]); self.assertTrue(_provenance(Y2())["synthetic"]); self.assertTrue(_provenance(SyntheticTestDetector([[]]))["synthetic"])

    def test_real_detector_unavailable_is_explained_with_install_steps(self):
        from src.detector_factory import detector_status, create_detector, INSTALL_HINT
        from src.detector import ModelMissingError
        with tempfile.TemporaryDirectory() as d:
            st = detector_status(weights=str(Path(d) / "nope.pt"), find_spec=lambda n: None)
            self.assertFalse(st["available"]); self.assertIn("PyTorch is not installed", st["reason"]); self.assertIn("Ultralytics is not installed", st["reason"])
            self.assertIn("model weights not found", st["reason"]); self.assertEqual(st["hint"], INSTALL_HINT); self.assertFalse(st["gpu"]["cuda_available"])
            with self.assertRaises(ModelMissingError) as c: create_detector(status=st)
            self.assertIn("pip install", str(c.exception))
            w = Path(d) / "m.pt"; w.write_bytes(b"x")
            ok = detector_status(weights=str(w), find_spec=lambda n: object(), cuda_probe=lambda: (True, "RTX 4050", None))
            self.assertTrue(ok["available"]); self.assertIsNone(ok["reason"]); self.assertEqual(ok["gpu"]["device_name"], "RTX 4050")

    def test_device_resolution_and_cpu_fallback(self):
        from src.detector_factory import resolve_device
        self.assertEqual(resolve_device("auto", False), ("cpu", [])); self.assertEqual(resolve_device("auto", True), ("cuda:0", [])); self.assertEqual(resolve_device("cpu", True), ("cpu", []))
        dev, warn = resolve_device("cuda", False); self.assertEqual(dev, "cpu"); self.assertIn("running on CPU", warn[0])
        with self.assertRaises(ValueError): resolve_device("tpu", True)

    def test_the_real_detector_class_declares_itself_real(self):
        from src.detector import YoloDetector
        self.assertEqual((YoloDetector.kind, YoloDetector.is_synthetic), ("yolo", False))

    def test_in_this_environment_real_detection_is_unavailable(self):
        from src.detector_factory import detector_status
        try:
            import torch, ultralytics; self.skipTest("real dependencies installed")
        except ImportError:
            self.assertFalse(detector_status()["available"])


class TestOptionsValidation(unittest.TestCase):
    def bad(self, **kw):
        with self.assertRaises(ValueError, msg=str(kw)): AnalysisOptions.from_dict(kw)

    def test_weights_can_only_be_a_plain_pt_file_name(self):
        for w in ("../x.pt", "/etc/passwd", "C:\\evil.pt", "a/b.pt", "..\\x.pt", "model.exe", ".hidden.pt", "x.pt/../y.pt", 5, ""): self.bad(weights=w)
        self.assertEqual(AnalysisOptions.from_dict({"weights": "football_yolo.pt"}).weights, "football_yolo.pt")

    def test_ranges_types_and_unknown_keys(self):
        for kw in ({"stride": 0}, {"stride": 31}, {"stride": 1.5}, {"stride": True}, {"stride": float("nan")}, {"backend": "magic"}, {"device": "tpu"}, {"pitch_length": 50},
                   {"pitch_width": 200}, {"fps_override": 0}, {"fps_override": "25"}, {"max_frames": 0}, {"bogus": 1}, {"anchors": "x"}, {"anchors": [{"frame": -1, "landmarks": []}]},
                   {"anchors": [{"landmarks": []}]}, {"anchors": [{"frame": 0, "landmarks": [], "extra": 1}]}, {"anchors": [{"frame": 0, "landmarks": "x"}]}, {"anchors": [{"frame": 0, "landmarks": []}] * 51}):
            self.bad(**kw)
        o = AnalysisOptions.from_dict({"stride": 3, "anchors": [{"frame": 10, "landmarks": []}, {"frame": 2, "landmarks": []}]}); self.assertEqual([a["frame"] for a in o.anchors], [2, 10])

    def test_garbage_landmark_values_reach_calibration_not_a_crash(self):
        o = AnalysisOptions.from_dict({"anchors": [{"frame": 0, "landmarks": [{"name": "CENTER", "x": "abc", "y": None}, {"name": 5, "x": 1, "y": 2}, "junk"]}]})
        self.assertEqual(len(o.anchors[0]["landmarks"]), 2)

if __name__ == "__main__": unittest.main()
