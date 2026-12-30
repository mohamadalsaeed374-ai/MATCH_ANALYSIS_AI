# Stage 3.1 evidence collection (read-only against the extracted checkpoint). Reproduce: cd <extracted>/MATCH_ANALYSIS_AI; PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 stage31_measure.py
import json, os, platform, random, shutil, subprocess, sys, tempfile, traceback
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, os.getcwd())
from playwright.sync_api import sync_playwright
from tests.test_pipeline_integration import Rig, landmarks
from tests.synthetic_detector import SyntheticTestDetector
from tests.browser_support import LiveServer
from src.web.app import create_app
H_ = {"X-MAI-Client": "1"}; OCT = "application/octet-stream"; d = Path(tempfile.mkdtemp())
def sec(t): print(f"\n===== {t} =====", flush=True)
ff = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()[0]
sec("ENVIRONMENT"); print(f"python {platform.python_version()} | opencv {cv2.__version__} | numpy {np.__version__} | {ff[:60]} | {platform.platform()}")
# ---------------- A. payload sizes ----------------
sec("A. PAYLOAD SIZES (synthetic analysis: 62 frames, 8 person-records per frame)")
try:
    rig = Rig(1); app = create_app(d / "a", detector_factory=lambda o: SyntheticTestDetector(rig.gt, o.stride)); c = app.test_client()
    vid = c.post("/api/upload?filename=demo.mp4", data=rig.video.read_bytes(), headers=H_, content_type=OCT).get_json()["id"]
    j = c.post("/api/analyze", json={"video_id": vid, "options": {"anchors": [{"frame": 0, "landmarks": landmarks()}]}}, headers=H_).get_json(); mid = app.extensions["mai"].jobs.wait(j["id"], 120).match_id; U = f"/api/matches/{mid}"
    fr = c.get(U + "/frames?start=0&end=61&limit=3000"); recs = fr.get_json()["frames"]; npl = sum(len(r["people"]) for r in recs); pf = len(fr.data) / len(recs)
    print(f"/frames: {len(fr.data):,} bytes for {len(recs)} records = {pf:,.1f} B/record; {npl} person-records = {len(fr.data)/npl:,.1f} B/person-record")
    for name, p in (("stats", "/stats"), ("insights", "/insights"), ("heatmap (with grid)", "/heatmap?scope=team&team=TEAM_1"), ("heatmap (grid=0)", "/heatmap?scope=team&team=TEAM_1&grid=0"), ("heatmap.png", "/heatmap.png?scope=team&team=TEAM_1"),
                    ("passes", "/passes"), ("possession (18 bins)", "/possession?bins=18"), ("trajectory (1 id)", "/trajectory?role=player&id=1"), ("export.json", "/export.json"), ("export/players.csv", "/export/players.csv"), ("match meta", "")):
        r = c.get(U + p); print(f"{name:22s} {len(r.data):>9,} bytes  (HTTP {r.status_code})")
    pp = len(fr.data) / npl
    for people, label in ((22, "22 outfield+GK people"), (25, "25 person-records (22 players + GK + referees)")):
        print(f"ARITHMETIC EXTRAPOLATION at {label}: {pp*people/1024:.2f} KB/record -> 600-record default window {pp*people*600/1e6:.2f} MB | 3000-record max window {pp*people*3000/1e6:.1f} MB | 90 min @25 fps = 135,000 records {pp*people*135000/1e6:,.0f} MB (assumes cost scales linearly with people)")
    print("projection/fields parameter on /frames: absent (verified in source earlier); limits step<=1000, limit<=3000")
except Exception: traceback.print_exc()
# ---------------- B. codec playability + seek offsets ----------------
sec("B. VIDEO CODECS, PLAYBACK AND SEEK OFFSETS IN CHROMIUM (frame-number barcode burned into every frame; 100 frames @ 25 fps)")
try:
    N, W, Hh, FPS = 100, 320, 180, 25; raw = d / "raw.mp4"; wr = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, Hh))
    for i in range(N):
        img = np.full((Hh, W, 3), 90, np.uint8)
        for b in range(8): img[10:40, 10 + b * 36:10 + b * 36 + 30] = 255 if (i >> b) & 1 else 0
        cv2.circle(img, (20 + i * 3, 120), 12, (40, 200, 240), -1); wr.write(img)
    wr.release()
    enc = {"h264.mp4": ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-g", "30"], "h264_allintra.mp4": ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-g", "1"], "vp9.webm": ["-c:v", "libvpx-vp9", "-crf", "24", "-b:v", "0", "-deadline", "realtime", "-g", "30"]}
    for n, a in enc.items(): subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), *a, str(d / n)], check=True)
    bapp = create_app(d / "b"); bc = bapp.test_client(); vids = {}; files = {"mp4v.mp4": raw, **{n: d / n for n in enc}}
    for n, p in files.items():
        m = bc.post(f"/api/upload?filename={n}", data=p.read_bytes(), headers=H_, content_type=OCT).get_json(); vids[n] = m["id"]
        print(f"upload {n:18s} codec='{m['codec']}' backend browser_playable_hint={m['browser_playable_hint']} frames={m['frame_count']} fps={m['fps']}")
    JS = """async (plan) => { const v = document.querySelector('video'); v.muted = true; await new Promise(r => { if (v.readyState >= 2 || v.error) return r(); v.addEventListener('loadeddata', r, {once: true}); v.addEventListener('error', r, {once: true}); setTimeout(r, 4000); });
      if (v.error || v.readyState < 2) return {playable: false, errorCode: v.error ? v.error.code : null, readyState: v.readyState};
      const cv = document.createElement('canvas'); cv.width = 320; cv.height = 180; const cx = cv.getContext('2d', {willReadFrequently: true}); const FPS = 25;
      const barcode = () => { cx.drawImage(v, 0, 0, 320, 180); let n = 0; for (let b = 0; b < 8; b++) { if (cx.getImageData(10 + b * 36 + 15, 25, 1, 1).data[0] > 128) n |= (1 << b); } return n; };
      const runs = []; for (const off of plan.offsets) { const out = [];
        for (const [kind, idx] of plan.seeks) { const pr = new Promise(r => v.requestVideoFrameCallback((n, md) => r(md.mediaTime))); v.currentTime = (idx + off) / FPS; const mt = await Promise.race([pr, new Promise(r => setTimeout(() => r(null), 3000))]); out.push([kind, idx, mt === null ? null : Math.floor(mt * FPS + 1e-4), barcode()]); }
        runs.push([off, out]); }
      const play = []; v.currentTime = 20.25 / FPS; await new Promise(r => v.addEventListener('seeked', r, {once: true}));
      await new Promise(res => { let n = 0; const cb = (now, md) => { play.push([Math.floor(md.mediaTime * FPS + 1e-4), barcode()]); if (++n < 20) v.requestVideoFrameCallback(cb); else { v.pause(); res(); } }; v.requestVideoFrameCallback(cb); v.play(); });
      return {playable: true, rvfc: 'requestVideoFrameCallback' in v, runs, play}; }"""
    random.seed(7); seeks = [("fwd", i) for i in (0, 10, 30, 61, 99)] + [("back", i) for i in (99, 70, 40, 20, 5, 0)] + [("rnd", random.randrange(N)) for _ in range(20)] + [("step", i) for i in (50, 51, 52, 51, 50, 49, 50)]
    print(f"seek plan: {len(seeks)} seeks = 5 forward, 6 backward, 20 random (seed 7), 7 single-step; target time = (frame + offset)/25; displayed frame read from the barcode on the canvas")
    with LiveServer(bapp) as srv, sync_playwright() as pw:
        b = pw.chromium.launch(); print("browser: Chromium", b.version, "(branded Chrome / Edge / Firefox: not installed here)")
        for n, v in vids.items():
            pg = b.new_page(); pg.goto(f"{srv.url}/api/videos/{v}/file"); r = pg.evaluate(JS, {"offsets": [0.5, 0.25, 0.1, 0.0], "seeks": seeks}); pg.close(); print(f"--- {n} ---")
            if not r["playable"]: print(f"  NOT PLAYABLE in Chromium (video.error code {r['errorCode']}, readyState {r['readyState']})"); continue
            print(f"  playable; requestVideoFrameCallback available: {r['rvfc']}")
            for off, out in r["runs"]:
                wrong = [(k, w, s) for k, w, m, s in out if s != w]; dis = [(k, w, m, s) for k, w, m, s in out if m != s]
                print(f"  offset {off:<4}: displayed==requested {len(out)-len(wrong)}/{len(out)}" + (f"  mismatches(kind,requested,displayed)={wrong}" if wrong else "") + f" | mediaTime==displayed {len(out)-len(dis)}/{len(out)}" + (f"  differences(kind,requested,mediaIdx,displayed)={dis}" if dis else ""))
            pl = r["play"]; print(f"  playback: mediaTime==displayed {sum(m == s for m, s in pl)}/{len(pl)}; consecutive frames: {[m for m, s in pl]}")
        b.close()
except Exception: traceback.print_exc()
# ---------------- C. VFR drift ----------------
sec("C. VARIABLE-FRAME-RATE DRIFT: backend time t = idx/fps(OpenCV) vs the true decoded timestamp (CAP_PROP_POS_MSEC)")
def vfr(label, vf):
    try:
        out = d / f"vfr_{label}.mp4"; subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-vf", vf, "-vsync", "vfr", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)], check=True)
        cap = cv2.VideoCapture(str(out)); fps = cap.get(cv2.CAP_PROP_FPS); nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); dr = []; i = 0
        while True:
            ok, _ = cap.read()
            if not ok: break
            dr.append(abs(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 - i / fps)); i += 1
        cap.release(); print(f"{label:34s} OpenCV fps={fps:.3f}, decoded {len(dr)}/{nf} frames: max drift {max(dr)*1000:7.1f} ms = {max(dr)*fps:5.2f} frames | mean {sum(dr)/len(dr)*1000:6.1f} ms")
    except Exception: traceback.print_exc()
random.seed(3); drop = ",".join(f"eq(n\\,{n})" for n in sorted(random.sample(range(5, 95), 25)))
vfr("every 5th frame removed", "select='not(eq(mod(n,5),4))'"); vfr("every 2nd frame removed (12.5 fps)", "select='not(eq(mod(n,2),1))'"); vfr("25 random frames removed (seed 3)", f"select='not({drop})'")
cap = cv2.VideoCapture(str(raw)); fps = cap.get(cv2.CAP_PROP_FPS); dr = []; i = 0
while True:
    ok, _ = cap.read()
    if not ok: break
    dr.append(abs(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 - i / fps)); i += 1
print(f"{'CONTROL: constant-fps source':34s} OpenCV fps={fps:.3f}: max drift {max(dr)*1000:7.1f} ms = {max(dr)*fps:5.2f} frames")
shutil.rmtree(d, ignore_errors=True)
