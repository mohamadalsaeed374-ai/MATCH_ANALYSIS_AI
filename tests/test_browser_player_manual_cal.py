"""Real-Chromium tests for player continuity and manual calibration.
The video files decoded by Chromium/OpenCV are real H.264 MP4 files generated for tests.
Any detector used to create a completed analysis record is TEST-ONLY and produces SYNTHETIC-labelled results;
these tests do NOT claim football accuracy or real match-footage validation."""
from __future__ import annotations
import json, shutil, subprocess, tempfile, time, unittest
from pathlib import Path

from src.web.app import create_app
from tests.browser_support import LiveServer, PageWatcher, browser_unavailable_reason
from tests.test_pipeline_integration import Rig, landmarks
from tests.test_homography import HW, obs_from
from tests.synthetic_detector import SyntheticTestDetector

WHY = browser_unavailable_reason()

# Eight well-spread landmarks inside a 1920x1080 frame (computed from a pinhole camera fixture).
POINTS_1920 = [
    ("L_GA_IN_BOT", 1623.44, 497.21),
    ("R_PA_IN_BOT", 501.81, 449.52),
    ("HALF_BOT", 960.50, 405.79),
    ("R_CORNER_BOT", 365.07, 410.81),
    ("L_PA_IN_TOP", 1669.60, 676.50),
    ("R_PEN_SPOT", 319.25, 541.34),
    ("CENTER", 961.36, 540.67),
    ("L_PEN_SPOT", 1601.38, 539.37),
]


def make_h264(src: Path, out: Path, size=None):
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-c:v", "libx264", "-preset", "ultrafast",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    if size:
        cmd += ["-vf", f"scale={size[0]}:{size[1]}"]
    cmd.append(str(out))
    subprocess.run(cmd, check=True, timeout=120)
    return out


class BrowserPlaybackAndManualCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if WHY:
            raise unittest.SkipTest(WHY)
        from playwright.sync_api import sync_playwright
        cls.rig = Rig(3)
        cls.tmp_root = Path(tempfile.mkdtemp())
        cls.h264 = make_h264(cls.rig.video, cls.tmp_root / "playable.mp4")
        cls.slow = {"on": False}

        def factory(opts):
            d = SyntheticTestDetector(cls.rig.gt * 3, opts.stride)
            if cls.slow["on"]:
                orig = d.detect
                def slow_detect(frame):
                    time.sleep(0.035)
                    return orig(frame)
                d.detect = slow_detect
            return d

        cls.factory = factory
        cls.app = create_app(cls.tmp_root / "analysis_data", detector_factory=factory)
        c = cls.app.test_client(); H = {"X-MAI-Client": "1"}; OCT = "application/octet-stream"
        cls.vid = c.post("/api/upload?filename=playable.mp4", data=cls.h264.read_bytes(), headers=H, content_type=OCT).get_json()["id"]
        # An APPROXIMATE-only analysis (4 exact landmarks) for testing approximate heatmap honesty.
        four = [{"name": l.name, "x": l.x, "y": l.y} for l in obs_from(HW, ["L_PA_IN_TOP", "L_PA_IN_BOT", "R_PA_IN_TOP", "R_PA_IN_BOT"])]
        ra = c.post("/api/analyze", json={"video_id": cls.vid, "options": {"anchors": [{"frame": 0, "landmarks": four}], "pitch_dimensions_confirmed": True}}, headers=H)
        job_a = cls.app.extensions["mai"].jobs.wait(ra.get_json()["id"], 120)
        assert job_a.state == "complete", job_a.to_dict()
        cls.approx_mid = job_a.match_id
        time.sleep(1.1)  # distinct created_utc second so newest-match sorting is deterministic

        r = c.post("/api/analyze", json={"video_id": cls.vid, "options": {"anchors": [{"frame": 0, "landmarks": landmarks()}], "pitch_dimensions_confirmed": True}}, headers=H)
        job = cls.app.extensions["mai"].jobs.wait(r.get_json()["id"], 120)
        assert job.state == "complete", job.to_dict()
        cls.mid = job.match_id

        cls.srv = LiveServer(cls.app).__enter__()
        cls.pw = sync_playwright().start()
        cls.browser = cls.pw.chromium.launch()

        # Separate app with NO detector factory: proves manual calibration works without a detection model.
        cls.manual_dir = Path(tempfile.mkdtemp())
        cls.manual_app = create_app(cls.manual_dir, detector_factory=None)
        mc = cls.manual_app.test_client()
        src1080 = make_h264(cls.rig.video, cls.manual_dir / "src1080.mp4", (1920, 1080))
        cls.mvid = mc.post("/api/upload?filename=1080p.mp4", data=src1080.read_bytes(), headers=H, content_type=OCT).get_json()["id"]
        cls.manual_srv = LiveServer(cls.manual_app).__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.slow["on"] = False
        try:
            cls.browser.close(); cls.pw.stop()
        finally:
            cls.srv.__exit__(None, None, None); cls.manual_srv.__exit__(None, None, None)
            cls.rig.close(); shutil.rmtree(cls.tmp_root, ignore_errors=True); shutil.rmtree(cls.manual_dir, ignore_errors=True)

    def test_playback_continues_through_job_polling_and_ui_updates_without_recreation(self):
        ctx = self.browser.new_context(viewport={"width": 1440, "height": 1000})
        self.addCleanup(ctx.close)
        page = ctx.new_page()
        watch = PageWatcher(page, self.srv.url)
        page.goto(f"{self.srv.url}/#/video")
        page.wait_for_selector("#match-select")
        page.select_option("#match-select", self.mid)
        page.wait_for_selector(".synced-player video", timeout=20000)
        self._wait_ready(page)
        page.evaluate("""() => {
          const v = document.querySelector('.synced-player video');
          window.__originalVideoEl = v; window.__loadStarts = 0; window.__metaLoads = 0;
          v.addEventListener('loadstart', () => window.__loadStarts++);
          v.addEventListener('loadedmetadata', () => window.__metaLoads++);
        }""")
        page.locator(".sp-controls button").first.click()  # Play
        self._wait_until(lambda: page.evaluate("document.querySelector('.synced-player video').currentTime") > 0.8, 8, "video playback to start")

        # Run a background analysis so store polling emits job/progress changes while the user watches another analysis.
        self.slow["on"] = True
        c = self.app.test_client()
        r = c.post("/api/analyze", json={"video_id": self.vid, "options": {"max_frames": 120}}, headers={"X-MAI-Client": "1"})
        self.assertEqual(r.status_code, 202)
        jid = r.get_json()["id"]
        try:
            t0 = page.evaluate("document.querySelector('.synced-player video').currentTime")
            time.sleep(4.8)  # spans at least two 2-second global polling intervals
            info = page.evaluate("""() => {
              const v = document.querySelector('.synced-player video');
              return {sameNode: v === window.__originalVideoEl, t: v.currentTime, paused: v.paused,
                      loadStarts: window.__loadStarts, metaLoads: window.__metaLoads, count: document.querySelectorAll('.synced-player video').length};
            }""")
            self.assertTrue(info["sameNode"], info)
            self.assertEqual(info["count"], 1)
            self.assertFalse(info["paused"], info)
            self.assertGreater(info["t"] - t0, 3.2, f"playback jumped/restarted during polling: start={t0}, info={info}")
            self.assertLessEqual(info["loadStarts"], 1, info)
        finally:
            self.slow["on"] = False
            c.post(f"/api/jobs/{jid}/cancel", headers={"X-MAI-Client": "1"})
            self.app.extensions["mai"].jobs.wait(jid, 30)

        # Re-selecting the SAME analysis (metadata reload) must not recreate the playing video either.
        before_reload = page.evaluate("document.querySelector('.synced-player video').currentTime")
        page.evaluate("(id) => { const s = document.querySelector('#match-select'); s.value = id; s.dispatchEvent(new Event('change', { bubbles: true })); }", self.mid)
        time.sleep(1.4)
        self.assertTrue(page.evaluate("document.querySelector('.synced-player video') === window.__originalVideoEl"))
        self.assertGreater(page.evaluate("document.querySelector('.synced-player video').currentTime"), before_reload + 0.8)

        # Pause, resume, seek and frame step work without resetting to zero or reloading src.
        page.locator(".sp-controls button").first.click()  # Pause
        self._wait_until(lambda: page.evaluate("document.querySelector('.synced-player video').paused"), 5, "pause")
        t_pause = page.evaluate("document.querySelector('.synced-player video').currentTime")
        page.locator(".sp-controls button").nth(2).click()  # step forward by stride
        self._wait_until(lambda: page.evaluate("document.querySelector('.synced-player video').currentTime") > t_pause, 5, "seek forward while paused")
        page.locator(".sp-controls button").first.click()  # Play again
        self._wait_until(lambda: page.evaluate("!document.querySelector('.synced-player video').paused"), 5, "resume playback")
        self.assertGreater(page.evaluate("document.querySelector('.synced-player video').currentTime"), t_pause)
        self.assertTrue(page.evaluate("document.querySelector('.synced-player video') === window.__originalVideoEl"))
        self.assertEqual({k: v for k, v in watch.problems().items() if v}, {})

    def _wait_ready(self, page):
        self._wait_until(lambda: page.evaluate("(() => { const v=document.querySelector('.synced-player video'); return !!v && v.readyState>=1; })()"), 10, "video metadata")

    def _wait_until(self, cond, timeout, label):
        end = time.time() + timeout
        while time.time() < end:
            try:
                if cond(): return
            except Exception:
                pass
            time.sleep(0.1)
        self.fail(f"timed out waiting for {label}")

    def test_manual_calibration_1080p_coordinates_persist_reload_and_work_without_model(self):
        sysj = self.manual_app.test_client().get("/api/system").get_json()
        self.assertFalse(sysj["real_detection_available"], "test premise: detection model unavailable")

        ctx = self.browser.new_context(viewport={"width": 1600, "height": 1100})
        self.addCleanup(ctx.close)
        page = ctx.new_page()
        watch = PageWatcher(page, self.manual_srv.url)
        page.goto(f"{self.manual_srv.url}/#/video")
        page.get_by_role("button", name="Calibrate", exact=True).click()
        page.wait_for_selector(".cal-overlay")
        self._wait_until(lambda: page.locator('.cal-panel').get_attribute('data-loading') == 'false', 10, "saved calibration profile load to finish")
        self._wait_until(lambda: page.evaluate("(() => { const i=document.querySelector('.cal-frame'); return !!i && i.complete && i.naturalWidth>0; })()"), 10, "calibration frame image")

        for name, ox, oy in POINTS_1920:
            page.get_by_text(name, exact=True).first.click()
            box = page.locator(".cal-overlay").bounding_box()
            # Click on the scaled preview; application must store ORIGINAL 1920x1080 video coordinates.
            page.mouse.click(box["x"] + ox / 1920.0 * box["width"], box["y"] + oy / 1080.0 * box["height"])

        self.assertEqual(page.locator(".placed-row").count(), len(POINTS_1920), page.locator('.cal-panel').inner_text())
        page.get_by_role("button", name="Check fit", exact=True).click()
        self._wait_until(lambda: "CALIBRATED" in page.locator(".cal-result").inner_text(), 10, "calibrated manual fit")

        page.get_by_role("button", name="Save calibration to this video", exact=True).click()
        self._wait_until(lambda: self.manual_app.test_client().get(f"/api/videos/{self.mvid}/calibration").get_json()["anchors"], 10, "saved calibration on server")
        prof = self.manual_app.test_client().get(f"/api/videos/{self.mvid}/calibration").get_json()
        self.assertEqual(prof["coordinate_space"], "original_video")
        self.assertEqual(len(prof["anchors"]), 1)
        saved_lms = {l["name"]: l for l in prof["anchors"][0]["landmarks"]}
        for name, ox, oy in POINTS_1920:
            self.assertAlmostEqual(saved_lms[name]["x"], ox, delta=4.0, msg=f"{name} x was not stored in original video pixels")
            self.assertAlmostEqual(saved_lms[name]["y"], oy, delta=4.0, msg=f"{name} y was not stored in original video pixels")

        # Leave the view and hard-reload: saved calibration must be restored from disk, not page memory.
        page.goto(f"{self.manual_srv.url}/#/overview")
        page.wait_for_selector(".view-root[data-route='overview']")
        page.goto(f"{self.manual_srv.url}/#/video")
        page.wait_for_selector("[data-route='video']")
        page.get_by_role("button", name="Calibrate", exact=True).click()
        self._wait_until(lambda: "Saved calibration" in page.locator(".cal-panel").inner_text(), 10, "restored saved calibration label")
        page.reload()
        page.wait_for_selector("[data-route='video']")
        page.get_by_role("button", name="Calibrate", exact=True).click()
        self._wait_until(lambda: page.locator(".placed-row").count() == len(POINTS_1920), 10, "saved landmarks restored onto frame")

        # A fresh bad calibration shows rejection reasons and CANNOT overwrite the previously saved good profile.
        page.get_by_role("button", name="Clear frame points", exact=True).click()
        for nm, rx in (("L_CORNER_TOP", 0.2), ("L_PA_IN_TOP", 0.4), ("R_PA_IN_TOP", 0.6), ("R_CORNER_TOP", 0.8)):
            page.get_by_text(nm, exact=True).first.click()
            box = page.locator(".cal-overlay").bounding_box()
            page.mouse.click(box["x"] + rx * box["width"], box["y"] + 0.5 * box["height"])
        page.get_by_role("button", name="Check fit", exact=True).click()
        self._wait_until(lambda: "REJECTED" in page.locator(".cal-result").inner_text(), 10, "rejected calibration explanation")
        self.assertTrue(page.get_by_role("button", name="Save calibration to this video", exact=True).is_disabled())
        self.assertGreater(page.locator(".cal-result .cal-details li").count(), 0)
        still = self.manual_app.test_client().get(f"/api/videos/{self.mvid}/calibration").get_json()
        self.assertEqual(len(still["anchors"]), 1)
        self.assertEqual(len(still["anchors"][0]["landmarks"]), len(POINTS_1920))
        self.assertEqual({k: v for k, v in watch.problems().items() if v}, {})

    def test_heatmap_scopes_player_all_and_approximate_honesty_in_browser(self):
        ctx = self.browser.new_context(viewport={"width": 1500, "height": 1000})
        self.addCleanup(ctx.close)
        page = ctx.new_page()
        watch = PageWatcher(page, self.srv.url)
        page.goto(f"{self.srv.url}/#/heatmaps")
        page.wait_for_selector(".hm-scope")
        page.select_option("#match-select", self.approx_mid)
        page.select_option(".hm-scope", "all")
        self._wait_until(lambda: "unavailable" in page.locator("#view").inner_text().lower() or page.locator(".heatmap-img").count() > 0, 10, "initial all-players heatmap")
        # Default excludes approximate positions, so it is unavailable rather than presenting a guessed density.
        self.assertEqual(page.locator(".heatmap-img").count(), 0, page.locator("#view").inner_text())
        page.locator(".hm-approx").check()
        self._wait_until(lambda: page.locator(".heatmap-img").count() > 0 and "APPROXIMATE" in page.locator("#view").inner_text(), 10, "approximate heatmap enabled and labelled")
        self.assertIn("not precise measurements", page.locator("#view").inner_text())
        self.assertIn("approx=1", page.locator(".heatmap-img").get_attribute("src"))
        self.assertIn("approximate included by option: yes", page.locator("#view").inner_text())
        self.assertEqual(page.locator("#view a[download]").get_attribute("download").endswith(".png"), True)

        # Calibrated match: All players and Individual track selectors both produce real backend grids without errors.
        page.select_option("#match-select", self.mid)
        self._wait_until(lambda: page.locator(".heatmap-img").count() > 0 or "unavailable" in page.locator("#view").inner_text().lower(), 10, "calibrated heatmap after match switch")
        page.select_option(".hm-scope", "all")
        self._wait_until(lambda: page.locator(".heatmap-img").count() > 0 and "Samples:" in page.locator("#view").inner_text(), 10, "All players heatmap")
        page.select_option(".hm-scope", "player")
        page.wait_for_selector(".hm-track")
        self._wait_until(lambda: page.locator(".heatmap-img").count() > 0 and "Samples:" in page.locator("#view").inner_text(), 10, "individual player heatmap")
        self.assertEqual({k: v for k, v in watch.problems().items() if v}, {})


if __name__ == "__main__":
    unittest.main()
