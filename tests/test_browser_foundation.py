"""REAL-BROWSER tests (Playwright + headless Chromium) of the dashboard foundation.
Every analysis used here is SYNTHETIC TEST DATA (a test-only detector injected into the app factory). These tests verify the interface, NOT football accuracy."""
import time
import json, re, shutil, tempfile, unittest
from pathlib import Path

from tests.browser_support import LiveServer, PageWatcher, browser_unavailable_reason, launch_chromium
from tests.test_pipeline_integration import Rig, landmarks
from tests.synthetic_detector import SyntheticTestDetector
from src.web.app import create_app

WHY = browser_unavailable_reason(); ROUTES = [("overview", "Overview"), ("video", "Video Analysis"), ("tracking", "Player Tracking"), ("ball", "Ball Tracking"), ("tactical", "Tactical Pitch"), ("heatmaps", "Heatmaps"),
                                            ("passing", "Passing Network"), ("possession", "Possession"), ("players", "Player Statistics"), ("reports", "Reports"), ("settings", "Settings"), ("readiness", "System Readiness"), ("about", "About")]
IDENTITY = ["MATCH ANALYSIS AI", "Developed & Owned by Mohammed Alsaeed", "Supervised by Eng. Hasan Hajjar", "Copyright © 2026 Mohammed Alsaeed. All Rights Reserved."]
SHOTS = Path(__file__).resolve().parent.parent / "docs" / "screenshots"


@unittest.skipIf(WHY, f"browser tests skipped: {WHY}")
class BrowserCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from playwright.sync_api import sync_playwright
        cls.rig = Rig(1); cls.dirs = []
        cls.mk = lambda cls_, **kw: None
        cls.app, cls.srv, cls.good, cls.bad = cls.make_app(cls.rig, with_matches=True)
        cls.pw = sync_playwright().start(); cls.browser = launch_chromium(cls.pw)
        cls.empty_app = create_app(cls.tmp(), detector_factory=lambda o: SyntheticTestDetector(cls.rig.gt, o.stride)); cls.empty_srv = LiveServer(cls.empty_app).__enter__()
        cls.real_app = create_app(cls.tmp()); cls.real_srv = LiveServer(cls.real_app).__enter__()

    @classmethod
    def tmp(cls): d = Path(tempfile.mkdtemp()); cls.dirs.append(d); return d

    @classmethod
    def make_app(cls, rig, with_matches):
        app = create_app(cls.tmp(), detector_factory=lambda o: SyntheticTestDetector(rig.gt, o.stride)); c = app.test_client(); H = {"X-MAI-Client": "1"}
        vid = c.post("/api/upload?filename=demo.mp4", data=rig.video.read_bytes(), headers=H, content_type="application/octet-stream").get_json()["id"]; ids = []
        for opts in ({}, {"anchors": [{"frame": 0, "landmarks": landmarks()}], "pitch_dimensions_confirmed": True}):          # first: NO calibration, then calibrated (newest = default)
            j = c.post("/api/analyze", json={"video_id": vid, "options": opts}, headers=H).get_json(); ids.append(app.extensions["mai"].jobs.wait(j["id"], 120).match_id); time.sleep(1.1)      # match ids sort by second + random suffix: keep "newest" deterministic
        return app, LiveServer(app).__enter__(), ids[1], ids[0]

    @classmethod
    def tearDownClass(cls):
        cls.browser.close(); cls.pw.stop()
        for s in (cls.srv, cls.empty_srv, cls.real_srv): s.__exit__(None, None, None)
        cls.rig.close(); [shutil.rmtree(d, ignore_errors=True) for d in cls.dirs]

    def open(self, url, route="overview", viewport=(1600, 900), allow=(), ready=".kpi-card", **ctx_kw):
        ctx = self.browser.new_context(viewport={"width": viewport[0], "height": viewport[1]}, **ctx_kw); self.addCleanup(ctx.close); page = ctx.new_page(); self.watch = PageWatcher(page, url, allow)
        page.goto(f"{url}/#/{route}"); page.wait_for_selector(ready or "#view .view-root", timeout=15000); page.wait_for_load_state("networkidle"); return page

    def wait_until(self, cond, timeout=10.0, what="condition"):
        """Polls from Python. (page.wait_for_function evaluates a STRING in the page, which our strict CSP correctly forbids: the CSP is not weakened for tests.)"""
        import time; end = time.time() + timeout
        while time.time() < end:
            try:
                if cond(): return
            except Exception: pass
            time.sleep(0.1)
        self.fail(f"timed out waiting for {what}")

    def poss_dash(self, page): return page.locator(".poss-val").count() > 0 and page.locator(".poss-val").first.inner_text() == "\u2014"

    def clean(self): self.assertEqual({k: v for k, v in self.watch.problems().items() if v}, {})


class TestRoutesAndIdentity(BrowserCase):
    def test_all_thirteen_sections_open_without_a_single_console_error(self):
        page = self.open(self.srv.url)
        for rid, title in ROUTES:
            page.goto(f"{self.srv.url}/#/{rid}"); page.wait_for_selector(f"#view .view-root[data-route='{rid}']", timeout=8000); page.wait_for_load_state("networkidle")
            self.assertEqual(page.inner_text("h1.page-title"), title); self.assertEqual(page.get_attribute("#nav .nav-item.active", "data-route"), rid); self.assertEqual(page.title(), f"{title} · MATCH ANALYSIS AI")
            self.assertEqual(page.get_attribute("#nav .nav-item.active", "aria-current"), "page")
        self.clean()

    def test_sidebar_identity_is_exact_and_always_visible(self):
        page = self.open(self.srv.url); lines = [l.strip() for l in page.inner_text(".identity").split("\n") if l.strip()]
        self.assertEqual(lines[:3], IDENTITY[:3]); self.assertEqual(lines[3], IDENTITY[3]); self.assertTrue(page.is_visible(".identity"))
        page.goto(f"{self.srv.url}/#/about"); page.wait_for_selector(".identity-official"); about = [l.strip() for l in page.inner_text(".identity-official").split("\n") if l.strip()]; self.assertEqual(about, IDENTITY)
        body = page.inner_text("body"); self.assertIn("Project Owner & Developer", body); self.assertIn("Project Supervisor", body); self.assertNotRegex(body.lower(), r"co-?owner|partner|co-?developer"); self.clean()

    def test_clicking_each_nav_link_navigates(self):
        page = self.open(self.srv.url)
        for rid, title in ROUTES:
            page.get_by_role("link", name=title, exact=True).click(); page.wait_for_selector(f"#view .view-root[data-route='{rid}']"); self.assertTrue(page.url.endswith(f"#/{rid}"))
        self.clean()

    def test_no_section_is_a_placeholder(self):
        """Every sidebar section has a real view. (An earlier checkpoint was labelled complete while Player Tracking and Ball Tracking
        were still placeholders, because the old test only looked at sections it assumed were unbuilt.)"""
        page = self.open(self.srv.url)
        for rid, title in ROUTES:
            page.goto(f"{self.srv.url}/#/{rid}"); page.wait_for_load_state("networkidle"); page.wait_for_timeout(600)
            self.assertEqual(page.locator(".stage-notice").count(), 0, f"{rid} is still a placeholder")
            self.assertNotIn("is built in Stage", page.inner_text("#view"), rid)
            self.assertIn(title, page.inner_text("#view h1, #view .page-title, #view"), rid)
        self.clean()

    def test_tracking_ball_passing_and_heatmap_views_show_the_real_backend_data(self):
        page = self.open(self.srv.url); page.select_option("#match-select", self.good)
        page.goto(f"{self.srv.url}/#/tracking"); page.locator("#view table tbody tr").first.wait_for()
        self.assertEqual(page.locator("#view table tbody tr").count(), 8)                       # 6 players + goalkeeper + referee in the synthetic scene
        t = page.inner_text("#view"); self.assertIn("Track identities", t); self.assertIn("fragmentation", t)
        page.goto(f"{self.srv.url}/#/ball"); page.locator("canvas.ball-timeline").wait_for(); t = page.inner_text("#view")
        self.assertIn("Detection rate", t); self.assertIn("98.4%", t); self.assertIn("detected 61", t.lower())
        page.goto(f"{self.srv.url}/#/passing"); page.locator("#view canvas").wait_for(); t = page.inner_text("#view")
        self.assertEqual(page.locator("#view table tbody tr").count(), 1)                       # the single estimated pass is LISTED (it used to read "none recorded")
        self.assertNotIn("No individual passes", t); self.assertIn("network: 1 edge", t); self.assertNotIn("1.0\nESTIMATED", t.replace(" ", ""))
        page.goto(f"{self.srv.url}/#/heatmaps"); page.get_by_text("ZONE SHARES", exact=False).first.wait_for(); t = page.inner_text("#view")
        self.assertIsNone(re.search(r"\d\.\d{8,}", t), "raw floats leaked into the zone shares")
        self.clean()

    def test_system_readiness_screen_shows_real_status_and_never_a_false_ready(self):               # Stage 3.9
        page = self.open(self.srv.url, route="readiness", ready="#rd-hero"); self.assertEqual(page.locator(".stage-notice").count(), 0)
        rep = self.app.test_client().get("/api/prerun").get_json(); hero = page.locator("#rd-hero")
        self.assertEqual(hero.get_attribute("data-state"), rep["overall"]["state"])                   # the screen shows exactly what the backend measured
        for gid in ("application", "python", "dependencies", "yolo", "gpu_cpu", "video", "storage", "readiness"): self.assertEqual(page.locator(f'.rd-list[data-group="{gid}"]').count(), 1, gid)
        for t in ("Application Status", "Python Environment", "Dependencies Status", "YOLO Model Status", "GPU / CPU Status", "Video Processing Status", "Storage Status", "Analysis Readiness"): self.assertIn(t, page.inner_text("#view"))
        n = sum(len(g["checks"]) for g in rep["groups"]); self.assertEqual(page.locator(".rd-row").count(), n)
        if not any(f["id"] == "real_analysis" and f["status"] == "PASS" for f in rep["features"]): self.assertNotEqual(hero.get_attribute("data-state"), "READY")
        for st in ("FAIL", "WARNING"):
            for r in page.locator(f'.rd-row[data-status="{st}"]').all():
                if st == "FAIL": self.assertIn("How to fix", r.inner_text())
        page.locator("#rd-rerun").click(); page.locator("#rd-hero").wait_for(); page.set_viewport_size({"width": 700, "height": 900}); self.assertTrue(page.locator("#rd-hero").is_visible())
        page.locator("#rd-deep").click()
        page.wait_for_function("() => { const w = document.querySelector('.rd-when'); return !!w && w.innerText.includes('deep'); }", timeout=15000)   # the old text stays until the request ends (Stage 4.2-A: was a race)
        self.assertIn("deep", page.locator(".rd-when").inner_text()); self.clean()

    def test_video_section_shows_upload_ui(self):
        page = self.open(self.srv.url)
        page.goto(f"{self.srv.url}/#/video"); page.wait_for_selector(".dropzone, .upload-active, .upload-done")
        t = page.inner_text("#view")
        self.assertIn("Video Analysis", t); self.assertIn("Upload", t)
        self.assertEqual(page.locator(".stage-notice").count(), 0)
        self.clean()

    def test_unknown_or_hostile_hashes_fall_back_to_the_overview(self):
        page = self.open(self.srv.url)
        for h in ("#/nope", "#/../../etc/passwd", "#/%3Cscript%3E", "", "#/OVERVIEW"):
            page.goto(f"{self.srv.url}/{h}"); page.wait_for_selector("#view .view-root"); self.assertEqual(page.inner_text("h1.page-title"), "Overview", h)
        self.clean()


class TestStatesAndHonesty(BrowserCase):
    def test_synthetic_data_is_labelled_everywhere(self):
        page = self.open(self.srv.url); self.assertIn("SYNTHETIC TEST DATA", page.inner_text(".notice.synthetic")); self.assertTrue(page.is_visible(".chip.synthetic"))
        self.assertIn("[SYNTHETIC TEST DATA]", page.inner_text("#match-select option:checked")); self.assertIn("System ready", page.inner_text("#status-left"))
        self.assertEqual(page.locator(".notice.synthetic").count(), 1, "the banner must not repeat itself")

    def test_empty_state_when_there_is_no_analysis(self):
        page = self.open(self.empty_srv.url, ready=".state"); self.assertEqual(page.inner_text("#view h3"), "No analysis yet"); self.assertEqual(page.locator(".kpi-card").count(), 0)
        self.assertTrue(page.is_disabled("#match-select")); self.assertIn("No analyses yet", page.inner_text("#match-select")); self.assertTrue(page.is_disabled("#status-right button:has-text('Export JSON')"))
        page.get_by_role("button", name="Go to Video Analysis").click(); page.wait_for_selector(".dropzone, .upload-active, .upload-done"); self.assertTrue(page.url.endswith("#/video")); self.clean()

    def test_real_detection_unavailable_is_stated_with_install_steps(self):
        try: import torch, ultralytics; self.skipTest("real dependencies installed")
        except ImportError: pass
        page = self.open(self.real_srv.url, ready=".state"); n = page.inner_text(".notice.warn"); self.assertIn("Real detection is not available", n); self.assertIn("pip install", n); self.assertEqual(page.locator(".notice.synthetic").count(), 0)
        self.assertIn("Analysis unavailable", page.inner_text("#status-left")); self.assertNotIn("System ready", page.inner_text("#status-left")); self.clean()

    def test_api_failure_shows_an_error_state_and_recovers_on_retry(self):
        ctx = self.browser.new_context(viewport={"width": 1600, "height": 900}); self.addCleanup(ctx.close); page = ctx.new_page(); self.watch = PageWatcher(page, self.srv.url, allow_status=(500,))
        page.route("**/api/matches/*/stats*", lambda r: r.fulfill(status=500, content_type="application/json", body=json.dumps({"error": {"code": "internal_error", "message": "unexpected server error"}})))
        page.goto(f"{self.srv.url}/#/overview"); page.wait_for_selector(".state.error", timeout=10000); t = page.inner_text(".state.error")
        self.assertIn("Could not load this analysis", t); self.assertIn("unexpected server error", t); self.assertIn("internal_error", t); self.assertEqual(page.locator(".kpi-card").count(), 0)
        page.get_by_role("link", name="About", exact=True).click(); page.wait_for_selector(".about-brand"); page.go_back(); page.wait_for_selector(".state.error")      # the app keeps working around the failure
        page.unroute("**/api/matches/*/stats*"); page.get_by_role("button", name="Try again").click(); page.wait_for_selector(".kpi-card", timeout=10000); self.assertEqual(page.locator(".state.error").count(), 0)
        self.assertEqual(self.watch.page_errors, [])

    def test_server_down_is_reported_not_hidden(self):
        ctx = self.browser.new_context(); self.addCleanup(ctx.close); page = ctx.new_page(); page.route("**/api/**", lambda r: r.abort())
        page.goto(f"{self.srv.url}/#/overview"); page.wait_for_selector(".notice.bad", timeout=10000); self.assertIn("not responding", page.inner_text(".notice.bad")); self.assertIn("Server unreachable", page.inner_text("#status-left"))
        self.assertEqual(page.locator(".kpi-card").count(), 0)

    def test_unavailable_metrics_are_an_em_dash_never_zero(self):
        page = self.open(self.srv.url); page.select_option("#match-select", self.bad); self.wait_until(lambda: self.poss_dash(page), what="unavailable possession")
        for el in page.locator(".poss-val").all(): self.assertEqual(el.inner_text(), "\u2014")
        un = page.locator(".metric.is-unavailable"); self.assertEqual(un.count(), 3, "possession, passes and top speed are unavailable without a calibrated pitch")
        for i in range(un.count()):
            vals = [v.strip() for v in un.nth(i).locator(".m-value, .poss-val").all_inner_texts()]; self.assertTrue(vals); self.assertTrue(all(v == "\u2014" for v in vals), vals)
            self.assertIn("UNAVAILABLE", un.nth(i).inner_text()); self.assertIn("Why:", un.nth(i).inner_text())
        self.assertEqual(page.locator(".panel:has-text('Not detected') .dash").count(), 4); self.assertIn("Possession unavailable", page.inner_text("#view"))
        body = page.inner_text("#view"); [self.assertNotIn(bad, body) for bad in ("NaN", "undefined", "null", "Infinity")]
        self.assertEqual(page.locator(".metric.is-unavailable .poss-val").count(), 2); self.assertEqual(page.locator(".bar.t1 > i").first.evaluate("e => e.style.width"), "0%")          # an unavailable share draws NO bar (not a half-full one)
        self.clean()

    def test_available_metrics_show_their_real_values_and_evidence_levels(self):
        page = self.open(self.srv.url); kp = {c.locator(".m-label").first.inner_text().split("\n")[0].strip(): c.inner_text() for c in page.locator(".kpi-card").all()}
        self.assertIn("100%", kp["Pitch calibrated"]); self.assertIn("MEASURED", kp["Pitch calibrated"]); self.assertIn("MEASURED", kp["Ball detection rate"]); self.assertIn("ESTIMATED", kp["Passes detected"])
        self.assertIn("LOW CONFIDENCE", kp["Possession"]); self.assertIn("100.0%", kp["Possession"]); self.assertEqual(page.locator(".insights li").count() >= 4, True); self.clean()

    def test_switching_analyses_never_shows_stale_data(self):
        page = self.open(self.srv.url)
        for _ in range(3):
            page.select_option("#match-select", self.bad); page.select_option("#match-select", self.good)            # rapid switching
        self.wait_until(lambda: any("Pitch calibrated" in t and "100%" in t for t in page.locator(".kpi-card").all_inner_texts()), what="the calibrated analysis")
        self.assertEqual(page.input_value("#match-select"), self.good); self.assertNotIn("Possession could not", page.inner_text("#view")); self.clean()

    def test_selected_analysis_survives_a_reload(self):
        page = self.open(self.srv.url); page.select_option("#match-select", self.bad); self.wait_until(lambda: self.poss_dash(page), what="unavailable possession"); page.reload(); page.wait_for_selector(".kpi-card")
        self.assertEqual(page.input_value("#match-select"), self.bad)


class TestLayoutAccessibilitySecurity(BrowserCase):
    def test_responsive_sidebar_collapses_but_keeps_accessible_names(self):
        page = self.open(self.srv.url, viewport=(1000, 800)); w = page.evaluate("document.querySelector('.sidebar').getBoundingClientRect().width"); self.assertLessEqual(w, 80)
        self.assertFalse(page.is_visible(".identity")); self.assertFalse(page.is_visible(".nav-label")); self.assertEqual(page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), True)
        for _, title in ROUTES: self.assertTrue(page.get_by_role("link", name=title, exact=True).is_visible(), title)          # icon-only links still have names
        wide = self.open(self.srv.url, viewport=(1600, 900)); self.assertGreaterEqual(wide.evaluate("document.querySelector('.sidebar').getBoundingClientRect().width"), 240); self.assertTrue(wide.is_visible(".identity")); self.clean()

    def test_no_horizontal_overflow_at_common_laptop_and_desktop_widths(self):
        for w, h in ((1366, 768), (1440, 900), (1920, 1080), (900, 700)):
            page = self.open(self.srv.url, viewport=(w, h)); self.assertTrue(page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), f"overflow at {w}px")
        self.assertEqual(page.locator(".kpi-row").evaluate("e => getComputedStyle(e).gridTemplateColumns.split(' ').length"), 2)       # 900px -> 2 columns

    def test_keyboard_and_semantic_structure(self):
        page = self.open(self.srv.url); page.keyboard.press("Tab"); self.assertEqual(page.evaluate("document.activeElement.className"), "skip-link"); self.assertEqual(page.get_attribute("html", "lang"), "en")
        for sel in ("aside[aria-label]", "nav#nav", "main#view", "header.topbar", "footer.statusbar"): self.assertEqual(page.locator(sel).count(), 1, sel)
        for el in page.locator("button, a.btn, select").all(): self.assertTrue((el.inner_text().strip() or el.get_attribute("aria-label") or el.get_attribute("title") or ""), "a control has no accessible name")
        self.assertEqual(page.locator("img:not([alt])").count(), 0); self.assertEqual(page.get_attribute("main#view", "aria-live"), "polite"); self.clean()

    def test_the_page_makes_no_external_requests_and_loads_every_module(self):
        ctx = self.browser.new_context(); self.addCleanup(ctx.close); page = ctx.new_page(); urls = []; page.on("request", lambda r: urls.append(r.url))
        page.goto(f"{self.srv.url}/#/overview"); page.wait_for_selector(".kpi-card"); page.wait_for_load_state("networkidle")
        self.assertTrue(urls and all(u.startswith(self.srv.url) or u.startswith("data:") for u in urls), [u for u in urls if not u.startswith(self.srv.url)]); self.assertTrue(any(u.endswith("/static/js/views/overview.js") for u in urls))

    def test_content_security_policy_really_blocks_inline_script(self):
        page = self.open(self.srv.url); msgs = []; page.on("console", lambda m: msgs.append(m.text))
        try: page.add_script_tag(content="window.__inline_ran = true")
        except Exception: pass
        page.wait_for_timeout(300); self.assertIsNone(page.evaluate("window.__inline_ran")); self.assertTrue(any("Content Security Policy" in m for m in msgs), msgs)

    def test_data_is_rendered_as_text_never_as_html(self):
        payload = "<img src=x onerror=window.__pwn=1>"; c = self.app.test_client()
        c.put(f"/api/matches/{self.good}/teams", json={"names": {"TEAM_1": payload}}, headers={"X-MAI-Client": "1"})
        try:
            page = self.open(self.srv.url); page.select_option("#match-select", self.good)      # the page opens the newest analysis, which may be the deliberately broken one
            page.locator(".poss-row", has_text=payload).first.wait_for(); self.assertIn(payload, page.inner_text(".poss-row"))   # wait for the NAME, not just the row (rows render before the match meta arrives); self.assertEqual(page.locator(".poss-row img").count(), 0); self.assertIsNone(page.evaluate("window.__pwn"))
            self.assertEqual(page.locator("#view img[src='x']").count(), 0)
        finally: c.put(f"/api/matches/{self.good}/teams", json={"names": {"TEAM_1": "Team 1"}}, headers={"X-MAI-Client": "1"})

    def test_export_json_button_downloads_a_real_labelled_file(self):
        page = self.open(self.srv.url)
        with page.expect_download() as d: page.get_by_role("link", name="Export JSON").click()
        data = json.loads(Path(d.value.path()).read_text()); self.assertEqual(data["identity"]["developed_and_owned_by"], "Developed & Owned by Mohammed Alsaeed"); self.assertTrue(data["synthetic_test_data"]); self.assertIn("match-m-", d.value.suggested_filename)

    def test_status_bar_buttons_perform_real_navigation(self):
        page = self.open(self.srv.url); page.get_by_role("button", name="New analysis").click(); page.wait_for_selector("[data-route='video']"); self.assertTrue(page.url.endswith("#/video"))
        page.get_by_role("button", name="Reports").click(); page.wait_for_selector("[data-route='reports']"); self.assertTrue(page.url.endswith("#/reports")); self.assertIn("Idle", page.inner_text("#status-left"))


class TestScreenshots(BrowserCase):
    def test_zz_capture_screenshots_of_the_running_dashboard(self):
        # Write to a temporary directory so running the test suite never rewrites tracked docs/screenshots.
        out_dir = Path(tempfile.mkdtemp(prefix="mai-browser-shots-")); self.addCleanup(shutil.rmtree, out_dir, True); made = []
        def shot(name, page, full=False): p = out_dir / name; page.screenshot(path=str(p), full_page=full); made.append(p)
        pg = self.open(self.srv.url, viewport=(1600, 1500)); pg.wait_for_timeout(500); shot("stage2-overview-synthetic.png", pg)
        pg.select_option("#match-select", self.bad); self.wait_until(lambda: self.poss_dash(pg), what="unavailable possession"); pg.wait_for_timeout(400); shot("stage2-overview-unavailable-metrics.png", pg)
        pg.goto(f"{self.srv.url}/#/about"); pg.wait_for_selector(".about-brand"); pg.set_viewport_size({"width": 1600, "height": 1000}); shot("stage2-about.png", pg)
        e = self.open(self.empty_srv.url, viewport=(1600, 900), ready=".state"); shot("stage2-empty-state.png", e)
        r = self.open(self.real_srv.url, viewport=(1600, 900), ready=".state"); shot("stage2-real-detection-unavailable.png", r)
        n = self.open(self.srv.url, viewport=(1000, 900)); n.wait_for_timeout(400); shot("stage2-collapsed-sidebar-1000px.png", n)
        for p in made: self.assertTrue(p.is_file() and p.stat().st_size > 15000, p.name)

if __name__ == "__main__": unittest.main()
