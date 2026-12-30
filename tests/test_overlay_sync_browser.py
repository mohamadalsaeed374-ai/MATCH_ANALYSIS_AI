"""Overlay regressions on a video longer than the frame cache: sync during playback, no stale boxes while the network is
slow, canvas aligned with the picture in normal and wide windows. SYNTHETIC TEST DATA. Skips without Playwright/Chromium."""
import tempfile, time, unittest
from pathlib import Path

import cv2
import numpy as np

from src.detections import Detection
from src.web.app import create_app
from tests.browser_support import LiveServer, launch_chromium, browser_unavailable_reason

WHY = browser_unavailable_reason()
# A minimal page that mounts the real player with the real stylesheets, so the test does not depend on the app shell.
HARNESS = ('<!doctype html><meta charset="utf-8"><link rel="stylesheet" href="/static/css/tokens.css">'
           '<link rel="stylesheet" href="/static/css/views.css"><body style="margin:0"><div id="host"></div>'
           '<script type="module" src="/overlay-harness.js"></script>')
SCRIPT = ("import { mountSyncedPlayer } from '/static/js/components/synced_player.js';"
          "const q = new URLSearchParams(location.search);"
          "const res = await (await fetch(`/api/matches/${q.get('m')}`)).json();"
          "mountSyncedPlayer(document.getElementById('host'), { matchId: q.get('m'), videoId: q.get('v'), meta: res.meta || res });")
HEAD = {"X-MAI-Client": "1"}
N, FPS = 750, 25
INK = "()=>{const c=document.querySelector('.sp-overlay');const d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;let n=0;for(let i=3;i<d.length;i+=4)if(d[i])n++;return n}"
STATE = "()=>{const s=document.querySelector('.sp-status').textContent;const m=s.match(/^Frame (\\d+)/);return [Math.floor(document.querySelector('video').currentTime*25),m?Number(m[1]):null,s]}"
GEOM = """()=>{const v=document.querySelector('video'),c=document.querySelector('.sp-overlay');const a=v.getBoundingClientRect(),b=c.getBoundingClientRect();
const s=Math.min(a.width/v.videoWidth,a.height/v.videoHeight),w=v.videoWidth*s,h=v.videoHeight*s;
return {bars:a.width-w,err:Math.max(Math.abs(b.left-(a.left+(a.width-w)/2)),Math.abs(b.top-(a.top+(a.height-h)/2)),Math.abs(b.width-w),Math.abs(b.height-h))}}"""


def boxes(i):
    return [[40 + (k * 140 + i * 4) % 1100, 100 + (k % 4) * 150, 80 + (k * 140 + i * 4) % 1100, 190 + (k % 4) * 150] for k in range(8)]


class Det:
    kind = "synthetic_test"

    def __init__(self):
        self.i = 0

    def detect(self, frame):
        out = [Detection(np.array(b, float), 0.9, "player") for b in boxes(self.i)]
        self.i += 1
        return out


class OverlaySync(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if WHY:
            raise unittest.SkipTest(WHY)
        from playwright.sync_api import sync_playwright
        tmp = Path(tempfile.mkdtemp())
        path = tmp / "long.webm"
        out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"VP80"), FPS, (1280, 720))
        for i in range(N):
            frame = np.full((720, 1280, 3), (40, 140, 40), np.uint8)
            for x1, y1, x2, y2 in boxes(i):
                cv2.rectangle(frame, (x1, y1), (x2, y2), (230, 230, 230), -1)
            out.write(frame)
        out.release()
        app = create_app(tmp / "data", detector_factory=lambda o: Det())
        client = app.test_client()
        vid = client.post("/api/upload?filename=long.webm", data=path.read_bytes(), headers=HEAD,
                          content_type="application/octet-stream").get_json()["id"]
        job = client.post("/api/analyze", json={"video_id": vid, "options": {"backend": "builtin"}}, headers=HEAD).get_json()
        cls.query = f"m={app.extensions['mai'].jobs.wait(job['id'], 300).match_id}&v={vid}"
        cls.srv = LiveServer(app); cls.srv.__enter__()
        cls.pw = sync_playwright().start(); cls.browser = launch_chromium(cls.pw)

    @classmethod
    def tearDownClass(cls):
        cls.browser.close(); cls.pw.stop(); cls.srv.__exit__(None, None, None)

    def open(self, width=1280):
        page = self.browser.new_page(viewport={"width": width, "height": 900}, bypass_csp=True)
        self.addCleanup(page.close)
        self.errors = []; self.requests = []
        page.on("pageerror", lambda e: self.errors.append(str(e)))
        page.on("request", lambda r: "/frames?" in r.url and self.requests.append(r.url))
        page.route("**/overlay-harness.html*", lambda r: r.fulfill(content_type="text/html", body=HARNESS))
        page.route("**/overlay-harness.js", lambda r: r.fulfill(content_type="text/javascript", body=SCRIPT))
        page.goto(f"{self.srv.url}/overlay-harness.html?{self.query}")
        page.wait_for_function("document.querySelector('video.sp-video')?.videoWidth > 0", timeout=30000)
        return page

    def seek(self, page, f):
        page.fill(".sp-controls .frame-input", str(f)); page.press(".sp-controls .frame-input", "Enter")
        page.locator(".sp-controls .frame-input").blur()

    def test_boxes_follow_playback_past_frame_400(self):
        page = self.open()
        self.seek(page, 150)
        page.wait_for_function("document.querySelector('.sp-status').textContent.startsWith('Frame 150 ')", timeout=15000)
        self.requests.clear()
        page.click(".sp-controls >> text=Play")
        lags = []
        for _ in range(12):
            time.sleep(1)
            video, drawn, status = page.evaluate(STATE)
            self.assertIsNotNone(drawn, status)
            lags.append(abs(video - drawn))
        self.assertGreater(video, 400)
        self.assertLessEqual(max(lags), 2, lags)
        self.assertLessEqual(len(self.requests), 6)
        self.assertEqual(self.errors, [])

    def test_no_stale_boxes_when_playback_outruns_a_slow_network(self):
        page = self.open()
        held = []
        page.route("**/frames?start=200&*", lambda route: held.append(route))     # frames 200..299 arrive late
        self.seek(page, 150)
        page.wait_for_function("document.querySelector('.sp-status').textContent.startsWith('Frame 150 ')", timeout=15000)
        page.click(".sp-controls >> text=Play")
        page.wait_for_function("document.querySelector('video').currentTime*25 > 215", timeout=20000)
        self.assertTrue(page.evaluate(STATE)[2].startswith("Loading tracking data"), page.evaluate(STATE))
        self.assertEqual(page.evaluate(INK), 0, "boxes of an older frame are still on screen")
        page.unroute("**/frames?start=200&*")
        for route in held:
            route.continue_()
        page.wait_for_function("document.querySelector('.sp-status').textContent.startsWith('Frame ')", timeout=15000)
        time.sleep(1)
        video, drawn, status = page.evaluate(STATE)
        self.assertLessEqual(abs(video - drawn), 2, status)
        self.assertGreater(page.evaluate(INK), 0)

    def test_a_delayed_seek_never_shows_boxes_of_a_different_picture(self):
        page = self.open()
        self.seek(page, 50)
        page.wait_for_function("document.querySelector('.sp-status').textContent.startsWith('Frame 50 ')", timeout=15000)
        held = []
        page.route("**/frames?start=600&*", lambda route: held.append(route))
        self.seek(page, 600)
        time.sleep(2)
        video, drawn, status = page.evaluate(STATE)
        self.assertTrue(drawn is None and page.evaluate(INK) == 0 or abs(video - drawn) <= 1, (video, status))
        page.unroute("**/frames?start=600&*")
        for route in held:
            route.continue_()
        page.wait_for_function("document.querySelector('.sp-status').textContent.startsWith('Frame 600 ')", timeout=15000)

    def test_canvas_matches_picture_in_normal_and_wide_windows(self):
        for width in (1100, 1900):
            page = self.open(width)
            time.sleep(1)
            g = page.evaluate(GEOM)
            if width == 1900:
                self.assertGreater(g["bars"], 50, "the wide window must actually produce black bars")
            self.assertLessEqual(g["err"], 1.5, (width, g))


if __name__ == "__main__":
    unittest.main()
