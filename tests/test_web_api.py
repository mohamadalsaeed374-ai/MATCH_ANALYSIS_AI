"""Web API tests through Flask's test client. Analysis jobs use the TEST-ONLY synthetic detector injected via create_app(detector_factory=...):
everything they produce is SYNTHETIC TEST DATA and says so."""
import io, json, re, shutil, tempfile, threading, time, unittest
from pathlib import Path
import cv2, numpy as np

import config
from tests.cam_sim import observe
from tests.test_homography import HW, SHAPE, obs_from
from tests.test_pipeline_integration import Rig, landmarks
from tests.synthetic_detector import SyntheticTestDetector
from src.detector import ModelMissingError
from src.exports import _cell
from src.video_processor import iter_frames
from src.web.app import create_app

RIG = Rig(1)                                  # one rendered synthetic match video shared by all tests (62 frames, 1280x720, 25 fps)
VIDEO_BYTES = RIG.video.read_bytes()


def tearDownModule(): RIG.close()


class Client:
    """Adds the application's mandatory header to mutating calls (like the real front end does)."""
    def __init__(self, app): self.c = app.test_client()
    def get(self, url, **kw): return self.c.get(url, **kw)
    def _m(self, name, url, kw):
        kw.setdefault("headers", {}); kw["headers"].setdefault("X-MAI-Client", "1"); return getattr(self.c, name)(url, **kw)
    def post(self, url, **kw): return self._m("post", url, kw)
    def put(self, url, **kw): return self._m("put", url, kw)
    def delete(self, url, **kw): return self._m("delete", url, kw)
    def upload(self, name="match.mp4", data=VIDEO_BYTES, **kw): return self.post(f"/api/upload?filename={name}", data=data, content_type="application/octet-stream", **kw)


def synth_factory(slow=0.0, fail=None):
    def make(opts):
        if fail: raise fail
        d = SyntheticTestDetector(RIG.gt, opts.stride)
        if slow:
            orig = d.detect
            def detect(frame): time.sleep(slow); return orig(frame)
            d.detect = detect
        return d
    return make


class Base(unittest.TestCase):
    def setUp(self): self.dir = Path(tempfile.mkdtemp()); self.new_app()
    def tearDown(self): shutil.rmtree(self.dir, ignore_errors=True)
    def new_app(self, **kw):
        kw.setdefault("detector_factory", synth_factory()); self.app = create_app(self.dir, **kw); self.c = Client(self.app); self.mai = self.app.extensions["mai"]
    def video(self): return self.c.upload().get_json()["id"]
    def analyze(self, vid, options=None, wait=True):
        o = {"anchors": [{"frame": 0, "landmarks": landmarks()}], "pitch_dimensions_confirmed": True}; o.update(options or {})
        r = self.c.post("/api/analyze", json={"video_id": vid, "options": o}); self.assertEqual(r.status_code, 202, r.get_data(as_text=True)); j = r.get_json()
        return self.mai.jobs.wait(j["id"], 120).to_dict() if wait else j


class TestSecurity(Base):
    def test_only_loopback_hosts_are_served(self):
        for ok in ("localhost", "localhost:5000", "127.0.0.1:5000", "127.0.0.1", "[::1]:5000"):
            self.assertEqual(self.c.get("/api/health", base_url=f"http://{ok}").status_code, 200, ok)
        for bad in ("evil.example.com", "localhost.evil.com", "127.0.0.1.evil.com", "192.168.1.5:5000", "0.0.0.0:5000"):
            r = self.c.get("/api/health", base_url=f"http://{bad}"); self.assertEqual(r.status_code, 403, bad); self.assertEqual(r.get_json()["error"]["code"], "bad_host")

    def test_mutating_requests_need_the_client_header_and_same_origin(self):
        raw = self.app.test_client()
        for m, u in (("post", "/api/analyze"), ("put", "/api/settings"), ("delete", "/api/videos/0123456789abcdef"), ("post", "/api/upload?filename=a.mp4")):
            r = getattr(raw, m)(u, json={}); self.assertEqual((r.status_code, r.get_json()["error"]["code"]), (403, "missing_client_header"), u)
        r = raw.put("/api/settings", json={"device": "cpu"}, headers={"X-MAI-Client": "1", "Origin": "http://evil.example.com"}); self.assertEqual(r.get_json()["error"]["code"], "bad_origin")
        self.assertEqual(raw.put("/api/settings", json={"device": "cpu"}, headers={"X-MAI-Client": "1", "Origin": "http://localhost"}).status_code, 200)
        self.assertEqual(raw.get("/api/health").status_code, 200)                                  # reads never need the header

    def test_security_headers(self):
        r = self.c.get("/api/health"); self.assertIn("default-src 'self'", r.headers["Content-Security-Policy"]); self.assertIn("script-src 'self'", r.headers["Content-Security-Policy"])
        self.assertNotIn("http", r.headers["Content-Security-Policy"].replace("'self'", "")); self.assertEqual(r.headers["X-Content-Type-Options"], "nosniff"); self.assertEqual(r.headers["Cache-Control"], "no-store")

    def test_errors_are_json_and_never_leak_internals(self):
        r = self.c.get("/api/nope"); self.assertEqual((r.status_code, r.is_json), (404, True)); self.assertEqual(self.c.delete("/api/health").status_code, 405)
        def boom(*a, **k): raise Exception("secret /etc/passwd detail")
        self.mai.store.get_stats = boom; mid_like = "m-20260101-000000-abcdef"
        self.mai.store.get_meta = lambda m: {"x": 1}; r = self.c.get(f"/api/matches/{mid_like}/stats"); self.assertEqual(r.status_code, 500)
        self.assertNotIn("secret", r.get_data(as_text=True)); self.assertEqual(r.get_json()["error"]["code"], "internal_error")

    def test_static_traversal_is_blocked(self):
        for u in ("/static/../config.py", "/static/%2e%2e/config.py", "/static/..%2fconfig.py", "/static/css/../../app.py"):
            self.assertIn(self.c.get(u).status_code, (400, 404), u)

    def test_launcher_binds_loopback_only(self):
        src = (config.BASE_DIR / "app.py").read_text(); self.assertIn('host="127.0.0.1"', src); self.assertNotIn("0.0.0.0", src); self.assertNotIn("--host", src)

    def test_oversized_json_is_refused(self):
        self.assertEqual(self.c.post("/api/calibration/check", data="x" * (config.MAX_JSON_BYTES + 10), content_type="application/json").status_code, 413)
        self.assertEqual(self.c.post("/api/calibration/check", data="not json", content_type="application/json").status_code, 400)


class TestSystemAndSettings(Base):
    def test_identity_is_exact(self):
        j = self.c.get("/api/system").get_json()["app"]
        self.assertEqual(j["identity"], ["MATCH ANALYSIS AI", "Developed & Owned by Mohammed Alsaeed", "Supervised by Eng. Hasan Hajjar", "Copyright © 2026 Mohammed Alsaeed. All Rights Reserved."])

    def test_real_detection_unavailable_is_reported_honestly(self):
        try: import torch, ultralytics; self.skipTest("real dependencies present")
        except ImportError: pass
        self.new_app(detector_factory=None); j = self.c.get("/api/system").get_json()
        self.assertFalse(j["real_detection_available"]); self.assertFalse(j["analysis_possible"]); self.assertFalse(j["test_detector_active"]); self.assertIn("Real detection is unavailable", j["real_detection_message"])
        self.assertIn("pip install", j["detector"]["hint"]); self.assertIsNone(j["test_detector_message"])

    def test_analysis_is_refused_without_real_detector_and_no_job_is_created(self):
        try: import torch, ultralytics; self.skipTest("real dependencies present")
        except ImportError: pass
        self.new_app(detector_factory=None); vid = self.video(); r = self.c.post("/api/analyze", json={"video_id": vid})
        self.assertEqual(r.status_code, 409); e = r.get_json()["error"]; self.assertEqual(e["code"], "model_missing"); self.assertIn("pip install", e["hint"]); self.assertEqual(self.c.get("/api/jobs").get_json()["jobs"], [])

    def test_injected_test_detector_is_announced(self):
        j = self.c.get("/api/system").get_json(); self.assertTrue(j["test_detector_active"]); self.assertIn("SYNTHETIC", j["test_detector_message"]); self.assertTrue(j["analysis_possible"])

    def test_no_request_can_select_a_detector(self):
        vid = self.video(); self.assertEqual(self.c.post("/api/analyze", json={"video_id": vid, "options": {"detector": "synthetic"}}).status_code, 400)
        self.assertEqual(self.c.put("/api/settings", json={"detector": "synthetic"}).status_code, 400)

    def test_settings_roundtrip_validation_and_persistence(self):
        self.assertEqual(self.c.get("/api/settings").get_json()["device"], "auto")
        r = self.c.put("/api/settings", json={"device": "cpu", "default_stride": 3, "pitch_length": 100.0}); self.assertEqual(r.status_code, 200)
        self.new_app(); s = self.c.get("/api/settings").get_json(); self.assertEqual((s["device"], s["default_stride"], s["pitch_length"]), ("cpu", 3, 100.0))
        for bad in ({"device": "tpu"}, {"default_stride": 0}, {"default_stride": 1.5}, {"default_stride": True}, {"bogus": 1}, {"pitch_length": 500}, {"pitch_length": True},
                    {"show_approximate_positions": "yes"}, {"tracker_backend": "x"}, [], "x"):
            self.assertEqual(self.c.put("/api/settings", json=bad).status_code, 400, bad)
        self.assertEqual(self.c.get("/api/settings").get_json()["device"], "cpu")                        # failed updates changed nothing

    def test_corrupt_settings_file_falls_back_to_defaults(self):
        (self.dir / "settings.json").write_text("{not json"); self.new_app(); self.assertEqual(self.c.get("/api/settings").get_json()["device"], "auto")
        self.assertIn("unreadable", self.c.get("/api/system").get_json()["settings_warning"])

    def test_landmark_catalogue(self):
        j = self.c.get("/api/pitch/landmarks").get_json(); self.assertEqual(len(j["landmarks"]), 31); self.assertEqual(j["pitch_m"], [105.0, 68.0])
        self.assertTrue(all(l["label"] and l["group"] in ("left", "right", "centre") for l in j["landmarks"]))


class TestUploadAndVideos(Base):
    def files(self): return sorted(p.name for p in (self.dir / "input_videos").iterdir())

    def test_valid_upload_and_metadata(self):
        r = self.c.upload("match.mp4"); m = r.get_json(); self.assertEqual(r.status_code, 201)
        self.assertEqual((m["width"], m["height"], m["frame_count"], m["fps_known"]), (1280, 720, 62, True)); self.assertAlmostEqual(m["fps"], 25, delta=0.5); self.assertAlmostEqual(m["duration_s"], 2.48, delta=0.1)
        self.assertFalse(m["browser_playable_hint"])                                       # mp4v is not browser-playable: must be reported
        self.assertRegex(m["id"], r"^[0-9a-f]{16}$"); self.assertEqual(self.files(), [m["id"] + ".json", m["id"] + ".mp4"])

    def test_filenames_never_reach_the_filesystem(self):
        for name in ("../../evil name.mp4", "..\\..\\x.mp4", "C:\\Windows\\sys.mp4", "a<>b|c.mp4", "x;rm -rf.mp4", "%2e%2e/x.mp4"):
            m = self.c.upload(name).get_json(); self.assertNotIn("..", m["display_name"]); self.assertNotIn("/", m["display_name"]); self.assertNotIn("\\", m["display_name"])
        self.assertTrue(all(re.match(r"^[0-9a-f]{16}\.(mp4|json)$", f) for f in self.files()), self.files()); self.assertEqual(self.c.upload("a b.MP4").status_code, 201)

    def test_unsupported_and_corrupt_files_are_rejected_without_leftovers(self):
        for n in ("virus.exe", "noext", "a.mp4.exe", ".mp4x", "x.png"): self.assertEqual(self.c.upload(n).status_code, 415, n)
        r = self.c.upload("bad.mp4", data=b"not a video" * 100); self.assertEqual((r.status_code, r.get_json()["error"]["code"]), (422, "unreadable_video")); self.assertEqual(self.c.upload("e.mp4", data=b"", environ_overrides={"CONTENT_LENGTH": "0"}).status_code, 400); self.assertEqual(self.c.upload("e2.mp4", data=b"").status_code, 411)
        self.assertEqual(self.files(), [])

    def test_upload_size_limit(self):
        self.new_app(max_upload_bytes=5000); r = self.c.upload("big.mp4"); self.assertEqual((r.status_code, r.get_json()["error"]["code"]), (413, "too_large")); self.assertEqual(self.files(), [])

    def test_list_get_delete(self):
        a = self.video(); b = self.video(); self.assertEqual({v["id"] for v in self.c.get("/api/videos").get_json()["videos"]}, {a, b})
        self.assertEqual(self.c.get(f"/api/videos/{a}").get_json()["id"], a); self.assertEqual(self.c.delete(f"/api/videos/{a}").status_code, 200)
        self.assertEqual(self.c.get(f"/api/videos/{a}").status_code, 404); self.assertEqual(self.files(), [b + ".json", b + ".mp4"])
        for bad in ("zzzz", "0123456789abcdeg", "0123456789abcdef"): self.assertEqual(self.c.get(f"/api/videos/{bad}").status_code, 404); self.assertEqual(self.c.delete(f"/api/videos/{bad}").status_code, 404)

    def test_range_requests_support_seeking(self):
        vid = self.video(); full = self.c.get(f"/api/videos/{vid}/file"); self.assertEqual((full.status_code, len(full.data)), (200, len(VIDEO_BYTES))); self.assertEqual(full.mimetype, "video/mp4")
        r = self.c.get(f"/api/videos/{vid}/file", headers={"Range": "bytes=0-99"}); self.assertEqual((r.status_code, len(r.data)), (206, 100)); self.assertEqual(r.data, VIDEO_BYTES[:100]); self.assertTrue(r.headers["Content-Range"].startswith("bytes 0-99/"))
        r = self.c.get(f"/api/videos/{vid}/file", headers={"Range": "bytes=1000-"}); self.assertEqual((r.status_code, r.data), (206, VIDEO_BYTES[1000:]))
        self.assertEqual(self.c.get(f"/api/videos/{vid}/file", headers={"Range": f"bytes={len(VIDEO_BYTES) + 5}-"}).status_code, 416); self.assertEqual(full.headers["Accept-Ranges"], "bytes")

    def test_frame_preview(self):
        vid = self.video(); r = self.c.get(f"/api/videos/{vid}/frame?index=30&max_width=640"); self.assertEqual((r.status_code, r.mimetype), (200, "image/jpeg"))
        img = cv2.imdecode(np.frombuffer(r.data, np.uint8), cv2.IMREAD_COLOR); self.assertEqual(img.shape[:2], (360, 640)); self.assertEqual(r.headers["X-Frame-Original-Size"], "1280x720")
        ref = next(f for i, f in iter_frames(RIG.video) if i == 30); ref = cv2.resize(ref, (640, 360), interpolation=cv2.INTER_AREA); self.assertLess(float(np.abs(img.astype(int) - ref.astype(int)).mean()), 8)
        for u in ("index=62", "index=-1", "index=abc", "max_width=100", "max_width=5000"): self.assertEqual(self.c.get(f"/api/videos/{vid}/frame?{u}").status_code, 400, u)
        self.assertEqual(cv2.imdecode(np.frombuffer(self.c.get(f"/api/videos/{vid}/frame").data, np.uint8), 1).shape[:2], (720, 1280))


class TestCalibrationEndpoint(Base):
    def check(self, lms, **kw):
        d = {"landmarks": lms, "image_width": 1280, "image_height": 720, **kw}; return self.c.post("/api/calibration/check", json=d)

    def test_good_approximate_and_rejected_calibrations(self):
        j = self.check(landmarks()).get_json(); self.assertEqual(j["result"]["status"], "calibrated"); self.assertTrue(j["explanation"]["can_measure_distance_and_speed"]); self.assertGreater(len(j["pitch_lines"]), 10); self.assertTrue(j["reprojection"])
        four = [{"name": l.name, "x": l.x, "y": l.y} for l in obs_from(HW, ["L_PA_IN_TOP", "L_PA_IN_BOT", "R_PA_IN_TOP", "R_PA_IN_BOT"])]
        j = self.check(four).get_json(); self.assertEqual(j["result"]["status"], "approximate"); self.assertFalse(j["explanation"]["can_measure_distance_and_speed"]); self.assertIn("NOT be computed", j["explanation"]["headline"])
        j = self.check(landmarks()[:2]).get_json(); self.assertEqual(j["result"]["status"], "uncalibrated"); self.assertEqual((j["pitch_lines"], j["reprojection"]), ([], [])); self.assertTrue(any(d["level"] == "tip" for d in j["explanation"]["details"]))

    def test_bad_landmark_content_never_crashes(self):
        junk = landmarks() + [{"name": "NOPE", "x": 1, "y": 1}, {"name": "CENTER", "x": "a", "y": None}, "x", 5, {"x": 1}]; self.assertEqual(self.check(junk).status_code, 200)
        self.assertEqual(self.check([]).get_json()["result"]["status"], "uncalibrated")

    def test_ignored_landmarks_are_explained_consistently_by_the_api(self):
        junk = landmarks() + [{"name": "MOON", "x": 1, "y": 1}, {"name": "CENTER", "x": "a", "y": None}, "x"]
        d = self.check(junk).get_json()["explanation"]["details"]; lines = [x["text"] for x in d if x["text"].startswith("Ignored")]
        self.assertIn("Ignored: 'MOON' - not a known pitch landmark", lines); self.assertTrue(all(re.match(r"^Ignored: ('[^']+'.* - .+|a malformed entry \(not a landmark\))$", t) for t in lines), lines)
        self.assertEqual(self.check(junk).get_json()["result"]["status"], "calibrated")                # ignoring bad entries does not weaken the calibration

    def test_argument_validation(self):
        for kw in ({"image_width": "x"}, {"image_width": 5}, {"image_height": 99999}, {"pitch_length": 5}, {"pitch_width": "wide"}):
            self.assertEqual(self.check(landmarks(), **kw).status_code, 400, kw)
        self.assertEqual(self.check("x").status_code, 400); self.assertEqual(self.check([{}] * 41).status_code, 400); self.assertEqual(self.c.post("/api/calibration/check", json={}).status_code, 400)

    def test_confirmed_pitch_size_changes_the_warning(self):
        a = self.check(landmarks()).get_json()["result"]; b = self.check(landmarks(), pitch_dimensions_confirmed=True).get_json()["result"]
        self.assertTrue(a["pitch_dimensions_assumed"]); self.assertFalse(b["pitch_dimensions_assumed"])


class TestJobs(Base):
    def test_full_job_lifecycle_and_progress(self):
        vid = self.video(); j = self.analyze(vid)
        self.assertEqual((j["state"], j["stage"], j["progress"]["percent"], j["progress"]["frames_done"], j["progress"]["frames_total"]), ("complete", "complete", 100.0, 62, 62)); self.assertIsNone(j["error"])
        m = self.c.get(f"/api/matches/{j['match_id']}").get_json(); self.assertTrue(m["meta"]["synthetic"]); self.assertEqual(m["meta"]["video_id"], vid)
        self.assertEqual([x["id"] for x in self.c.get("/api/matches").get_json()["matches"]], [j["match_id"]]); self.assertEqual(self.c.get(f"/api/jobs/{j['id']}").get_json()["state"], "complete")

    def test_second_job_is_refused_while_one_is_running_and_cancel_is_safe(self):
        self.new_app(detector_factory=synth_factory(slow=0.05)); vid = self.video(); j = self.analyze(vid, wait=False)
        self.assertEqual(self.c.post("/api/analyze", json={"video_id": vid}).status_code, 409); self.assertEqual(self.c.delete(f"/api/videos/{vid}").status_code, 409)
        time.sleep(0.4); r = self.c.post(f"/api/jobs/{j['id']}/cancel"); self.assertIn(r.get_json()["state"], ("cancelling", "cancelled")); done = self.mai.jobs.wait(j["id"], 30).to_dict()
        self.assertEqual(done["state"], "cancelled"); self.assertIsNone(done["match_id"]); self.assertEqual(self.c.get("/api/matches").get_json()["matches"], [])
        self.assertEqual([p.name for p in (self.dir / "matches").iterdir()], []); self.assertEqual(self.c.post("/api/analyze", json={"video_id": vid, "options": {"anchors": []}}).status_code, 202)
        self.mai.jobs.wait(self.c.get("/api/jobs").get_json()["jobs"][0]["id"], 60)

    def test_pause_stops_progress_and_resume_completes(self):
        self.new_app(detector_factory=synth_factory(slow=0.03)); j = self.analyze(self.video(), wait=False); time.sleep(0.5)
        self.assertEqual(self.c.post(f"/api/jobs/{j['id']}/pause").get_json()["state"], "paused"); time.sleep(0.2); a = self.c.get(f"/api/jobs/{j['id']}").get_json()["progress"]["frames_done"]
        time.sleep(0.5); b = self.c.get(f"/api/jobs/{j['id']}").get_json()["progress"]["frames_done"]; self.assertLessEqual(b - a, 1); self.assertEqual(self.c.post(f"/api/jobs/{j['id']}/pause").status_code, 409)
        self.assertEqual(self.c.post(f"/api/jobs/{j['id']}/resume").get_json()["state"], "running"); self.assertEqual(self.c.post(f"/api/jobs/{j['id']}/resume").status_code, 409)
        self.assertEqual(self.mai.jobs.wait(j["id"], 60).to_dict()["state"], "complete")

    def test_cancel_while_paused(self):
        self.new_app(detector_factory=synth_factory(slow=0.03)); j = self.analyze(self.video(), wait=False); time.sleep(0.4); self.c.post(f"/api/jobs/{j['id']}/pause"); time.sleep(0.2)
        self.c.post(f"/api/jobs/{j['id']}/cancel"); self.assertEqual(self.mai.jobs.wait(j["id"], 30).to_dict()["state"], "cancelled"); self.assertEqual(self.c.get("/api/matches").get_json()["matches"], [])

    def test_failures_are_reported_as_json_without_tracebacks(self):
        self.new_app(detector_factory=synth_factory(fail=ModelMissingError("Real detection is unavailable: test"))); j = self.analyze(self.video())
        self.assertEqual(j["state"], "failed"); self.assertEqual(j["error"]["code"], "model_missing"); self.assertIn("README", j["error"]["hint"])
        self.new_app(detector_factory=synth_factory(fail=RuntimeError("GPU exploded at /secret/path"))); j = self.analyze(self.video()); self.assertEqual(j["error"]["code"], "analysis_failed"); self.assertNotIn("Traceback", json.dumps(j))
        self.assertEqual(self.c.get("/api/matches").get_json()["matches"], [])

    def test_option_validation_and_unknown_ids(self):
        vid = self.video()
        for opts in ({"stride": 0}, {"weights": "../x.pt"}, {"weights": "/etc/passwd"}, {"bogus": 1}, {"device": "tpu"}, {"anchors": "x"}, {"detector": "synthetic"}):
            r = self.c.post("/api/analyze", json={"video_id": vid, "options": opts}); self.assertEqual((r.status_code, r.get_json()["error"]["code"]), (400, "bad_options"), opts)
        for body in ({"video_id": "0123456789abcdef"}, {"video_id": "../x"}, {}, {"video_id": 5}): self.assertEqual(self.c.post("/api/analyze", json=body).status_code, 404, body)
        self.assertEqual(self.c.get("/api/jobs/nope").status_code, 404); self.assertEqual(self.c.post("/api/jobs/nope/cancel").status_code, 404); self.assertEqual(self.c.get("/api/jobs").get_json()["jobs"], [])

    def test_settings_supply_defaults_to_the_job(self):
        self.c.put("/api/settings", json={"default_stride": 2}); j = self.analyze(self.video(), {"pitch_dimensions_confirmed": True}); m = self.c.get(f"/api/matches/{j['match_id']}").get_json()["meta"]
        self.assertEqual((m["stride"], m["frames_processed"]), (2, 31)); j2 = self.analyze(self.video(), {"stride": 1}); self.assertEqual(self.c.get(f"/api/matches/{j2['match_id']}").get_json()["meta"]["stride"], 1)


class TestMatchEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp()); cls.app = create_app(cls.dir, detector_factory=synth_factory()); cls.c = Client(cls.app); cls.mai = cls.app.extensions["mai"]
        cls.vid = cls.c.upload().get_json()["id"]
        r = cls.c.post("/api/analyze", json={"video_id": cls.vid, "options": {"anchors": [{"frame": 0, "landmarks": landmarks()}], "pitch_dimensions_confirmed": True}})
        cls.mid = cls.mai.jobs.wait(r.get_json()["id"], 120).match_id; cls.u = f"/api/matches/{cls.mid}"

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.dir, ignore_errors=True)

    def j(self, path): r = self.c.get(self.u + path); self.assertEqual(r.status_code, 200, path + r.get_data(as_text=True)[:200]); return r.get_json()

    def test_stats_and_insights(self):
        st = self.j("/stats"); self.assertEqual(st["calibration"]["calibrated_fraction"], 1.0); self.assertEqual(st["passes"]["pass_completion"]["kind"], "unavailable")
        d = self.j("/stats?attack=TEAM_1:1,TEAM_2:-1"); self.assertEqual(d["teams"]["TEAM_1"]["pass_direction"]["kind"], "estimated"); self.assertEqual(st["teams"]["TEAM_1"]["pass_direction"]["kind"], "unavailable")
        for bad in ("TEAM_1:2", "x", "TEAM_9:1"): self.assertEqual(self.c.get(f"{self.u}/stats?attack={bad}").status_code, 400)
        ins = self.j("/insights")["insights"]; self.assertEqual(ins[0]["source"], "provenance"); self.assertIn("SYNTHETIC", ins[0]["text"]); self.assertTrue(all(i["kind"] in ("measured", "estimated", "low_confidence", "unavailable", "info") for i in ins))

    def test_frames_pagination_and_validation(self):
        j = self.j("/frames?start=10&end=20"); self.assertEqual((j["count"], j["frames"][0]["f"], j["frames"][-1]["f"]), (11, 10, 20)); self.assertEqual(self.j("/frames?limit=5")["count"], 5); self.assertEqual(self.j("/frames?step=10")["count"], 7)
        self.assertEqual(self.j("/frames?start=999")["count"], 0)
        for q in ("limit=0", "limit=99999", "step=0", "start=-1", "start=abc", "end=-3"): self.assertEqual(self.c.get(f"{self.u}/frames?{q}").status_code, 400, q)
        f = self.j("/frame/40"); self.assertEqual((f["f"], f["gap"]), (40, 0)); self.assertEqual(self.j("/frame/5000")["f"], 61)
        self.assertEqual(self.c.get("/api/matches/m-20260101-000000-abcdef/frames").status_code, 404); self.assertEqual(self.c.get("/api/matches/..%2f..%2fetc/frames").status_code, 404); self.assertEqual(self.c.get(f"{self.u}/frame/-1").status_code, 404)

    def test_trajectory(self):
        tid = next(p["id"] for p in self.j("/frames?start=20&end=20")["frames"][0]["people"] if p["role"] == "player"); t = self.j(f"/trajectory?role=player&id={tid}")
        self.assertTrue(t["points"] and len(t["points"][0]) == 5); self.assertEqual(self.j("/trajectory?id=99999")["points"], [])
        self.assertEqual(self.c.get(f"{self.u}/trajectory?role=ghost&id=1").status_code, 400); self.assertEqual(self.c.get(f"{self.u}/trajectory?role=player").status_code, 400)

    def test_heatmaps(self):
        h = self.j("/heatmap?scope=team&team=TEAM_1"); self.assertTrue(h["available"]); self.assertEqual((len(h["grid"]), len(h["grid"][0])), (68, 105)); self.assertEqual(h["kind"], "measured"); self.assertEqual(h["quality"], "calibrated")
        self.assertNotIn("grid", self.j("/heatmap?scope=team&team=TEAM_1&grid=0")); self.assertIn("defensive_third", self.j("/heatmap?scope=team&team=TEAM_1&attack=TEAM_1:1")["zones"])
        u = self.j("/heatmap?scope=player&id=424242"); self.assertEqual((u["available"], u["kind"], u["grid"]), (False, "unavailable", None)); self.assertTrue(u["reason"])
        w = self.j("/heatmap?scope=team&team=TEAM_2&start=0&end=30&grid=0"); self.assertEqual(w["frame_range"], [0, 30]); self.assertLessEqual(w["n_samples"], h["n_samples"])
        for q in ("scope=team&team=TEAM_9", "scope=team", "scope=player", "scope=moon", "scope=player&id=1&role=ghost", "scope=team&team=TEAM_1&approx=maybe", "scope=team&team=TEAM_1&start=-1"):
            self.assertEqual(self.c.get(f"{self.u}/heatmap?{q}").status_code, 400, q)
        r = self.c.get(f"{self.u}/heatmap.png?scope=team&team=TEAM_1"); self.assertEqual((r.status_code, r.mimetype), (200, "image/png")); self.assertIsNotNone(cv2.imdecode(np.frombuffer(r.data, np.uint8), 1))
        r = self.c.get(f"{self.u}/heatmap.png?scope=player&id=424242"); self.assertEqual(r.status_code, 200)                         # unavailable heatmaps still render honestly

    def test_passes_possession_calibration(self):
        p = self.j("/passes"); self.assertGreaterEqual(p["passes"]["count"]["value"], 1); self.assertEqual(p["networks"]["TEAM_2"]["kind"], "unavailable"); self.assertFalse(p["include_low_confidence"]); self.assertTrue(self.j("/passes?include_low=1")["include_low_confidence"])
        po = self.j("/possession?bins=6"); self.assertEqual(len(po["timeline"]), 6); self.assertEqual(po["possession"]["summary"]["possession_share"]["value"]["TEAM_1"], 1.0)
        self.assertEqual(self.c.get(f"{self.u}/possession?bins=0").status_code, 400); c = self.j("/calibration"); self.assertTrue(c["log"][0]["adopted"]); self.assertTrue(any("SYNTHETIC" in w for w in c["warnings"]))

    def test_rename_teams(self):
        r = self.c.put(f"{self.u}/teams", json={"names": {"TEAM_1": "Reds"}}); self.assertEqual(r.get_json()["names"]["TEAM_1"], "Reds"); self.assertEqual(self.j("")["meta"]["team_names"]["TEAM_1"], "Reds")
        self.assertTrue(any("Reds" in i["text"] for i in self.j("/insights")["insights"] if i["source"] == "possession"))
        for bad in ({"names": {"TEAM_1": ""}}, {"names": {"TEAM_3": "x"}}, {"names": "x"}, {}): self.assertEqual(self.c.put(f"{self.u}/teams", json=bad).status_code, 400, bad)

    def test_html_report_is_safe_labelled_and_honest(self):                                                  # Stage 3.7 endpoint
        r = self.c.get(f"{self.u}/report.html"); self.assertEqual(r.status_code, 200); self.assertIn("text/html", r.headers["Content-Type"])
        t = r.get_data(as_text=True)
        for line in ("MATCH ANALYSIS AI", "Developed & Owned by Mohammed Alsaeed", "Supervised by Eng. Hasan Hajjar", "Copyright"): self.assertIn(line.replace("&", "&amp;") if line.startswith("Developed") else line, t)
        self.assertIn("SYNTHETIC TEST DATA", t); self.assertIn("never as zero", t); self.assertNotIn("<script", t.lower()); self.assertNotIn("NaN", t)
        self.assertEqual(self.c.get("/api/matches/does-not-exist/report.html").status_code, 404)

    def test_json_export_carries_identity_and_provenance(self):
        r = self.c.get(f"{self.u}/export.json"); self.assertIn("attachment", r.headers["Content-Disposition"]); d = json.loads(r.get_data(as_text=True), parse_constant=lambda c: self.fail(c))
        self.assertEqual(d["identity"], {"application": "MATCH ANALYSIS AI", "developed_and_owned_by": "Developed & Owned by Mohammed Alsaeed", "supervision": "Supervised by Eng. Hasan Hajjar", "copyright": "Copyright © 2026 Mohammed Alsaeed. All Rights Reserved."})
        self.assertEqual((d["data_provenance"], d["synthetic_test_data"]), ("synthetic_test", True)); self.assertIn("SYNTHETIC TEST DATA", d["synthetic_warning"]); self.assertIn("unavailable", d["notice"])
        self.assertEqual(set(d), {"identity", "data_provenance", "synthetic_test_data", "synthetic_warning", "notice", "metric_kinds", "match", "statistics", "insights", "passes"})

    def test_csv_exports(self):
        import csv
        for name, minrows in (("players", 6), ("passes", 1), ("trajectories", 100)):
            r = self.c.get(f"{self.u}/export/{name}.csv"); self.assertEqual((r.status_code, r.mimetype), (200, "text/csv")); rows = list(csv.reader(io.StringIO(r.get_data(as_text=True))))
            self.assertEqual(rows[0][0], "data_provenance"); self.assertGreaterEqual(len(rows) - 1, minrows); self.assertTrue(all(len(x) == len(rows[0]) for x in rows)); self.assertTrue(all(x[0] == "synthetic_test" for x in rows[1:]))
            body = "\n".join(r.get_data(as_text=True).lower().splitlines()[1:]); self.assertNotIn("nan", body); self.assertNotIn("none", body); self.assertNotIn("inf", body)   # data rows only: the header says "provenance"
        self.assertEqual(_cell("=1+1"), "'=1+1"); self.assertEqual(_cell("@x"), "'@x"); self.assertEqual(_cell(None), ""); self.assertEqual(_cell(3.5), 3.5)

    def test_unavailable_values_export_as_empty_cells_never_zero(self):
        import csv
        d = Path(tempfile.mkdtemp()); app = create_app(d, detector_factory=synth_factory()); c = Client(app); vid = c.upload().get_json()["id"]
        try:
            r = c.post("/api/analyze", json={"video_id": vid, "options": {}}); mid = app.extensions["mai"].jobs.wait(r.get_json()["id"], 120).match_id        # NO calibration
            rows = list(csv.DictReader(io.StringIO(c.get(f"/api/matches/{mid}/export/players.csv").get_data(as_text=True))))
            self.assertTrue(rows and all(x["distance_m"] == "" and x["distance_kind"] == "unavailable" and x["avg_speed_kmh"] == "" for x in rows))
        finally: shutil.rmtree(d, ignore_errors=True)

    def test_annotated_video_job(self):
        self.assertEqual(self.c.get(f"{self.u}/annotated.mp4").status_code, 404); self.assertFalse(self.j("")["has_annotated"])
        r = self.c.post(f"{self.u}/annotated"); self.assertEqual(r.status_code, 202); j = self.mai.jobs.wait(r.get_json()["id"], 120).to_dict(); self.assertEqual((j["state"], j["kind"]), ("complete", "annotation"))
        g = self.c.get(f"{self.u}/annotated.mp4"); self.assertEqual((g.status_code, g.mimetype), (200, "video/mp4")); p = self.dir / "x.mp4"; p.write_bytes(g.data); cap = cv2.VideoCapture(str(p)); self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 62); cap.release()
        self.assertTrue(self.j("")["has_annotated"])

    def test_results_survive_an_application_restart(self):
        before = self.c.get(f"{self.u}/stats").get_data(); again = Client(create_app(self.dir, detector_factory=synth_factory()))
        self.assertEqual(again.get(f"{self.u}/stats").get_data(), before); self.assertEqual([m["id"] for m in again.get("/api/matches").get_json()["matches"]], [self.mid]); self.assertEqual(again.get(f"{self.u}/frames?limit=3").get_json()["count"], 3)

    def test_zz_delete_match_and_missing_video(self):
        r = self.c.post("/api/analyze", json={"video_id": self.vid, "options": {"anchors": [{"frame": 0, "landmarks": landmarks()}]}}); m2 = self.mai.jobs.wait(r.get_json()["id"], 120).match_id
        self.assertEqual(self.c.delete(f"/api/matches/{m2}").status_code, 200); self.assertEqual(self.c.get(f"/api/matches/{m2}").status_code, 404); self.assertEqual(self.c.get(f"/api/matches/{m2}/stats").status_code, 404)
        self.c.delete(f"/api/videos/{self.vid}"); r = self.c.post(f"{self.u}/annotated"); self.assertEqual((r.status_code, r.get_json()["error"]["code"]), (409, "video_missing"))

if __name__ == "__main__": unittest.main()
