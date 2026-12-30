# Reproduce: python3 stage31_vfr_pts.py  (ffmpeg + ffprobe + OpenCV only). Compares THREE time sources for VFR files:
#   (1) idx / average-fps  (what the backend records today: t = round(idx / fps, 3))
#   (2) OpenCV CAP_PROP_POS_MSEC after each read()
#   (3) the container's true per-frame PTS from ffprobe
import random, subprocess, tempfile, shutil
from pathlib import Path
import numpy as np, cv2
d = Path(tempfile.mkdtemp()); N, W, H, FPS = 100, 320, 180, 25; raw = d / "raw.mp4"; wr = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
for i in range(N):
    img = np.full((H, W, 3), 90, np.uint8)
    for b in range(8): img[10:40, 10 + b * 36:10 + b * 36 + 30] = 255 if (i >> b) & 1 else 0
    cv2.circle(img, (20 + i * 3, 120), 12, (40, 200, 240), -1); wr.write(img)
wr.release()
def expr(drops): return "select='not(" + "+".join(f"eq(n\\,{n})" for n in sorted(drops)) + ")'"
def run(label, drops):
    drops = list(drops); out = d / (label.split(" (")[0].replace(" ", "_") + str(len(drops)) + ".mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-vf", expr(drops), "-vsync", "vfr", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)], check=True)
    pts = sorted(float(x) for x in subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time", "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout.split())
    cap = cv2.VideoCapture(str(out)); fps = cap.get(cv2.CAP_PROP_FPS); cvt = []
    while True:
        ok, _ = cap.read()
        if not ok: break
        cvt.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
    cap.release(); n = min(len(pts), len(cvt)); cvs = sorted(cvt)[:n]
    d_cv_vs_pts = max(abs(a - b) for a, b in zip(cvs, pts[:n]))                 # does OpenCV's timestamp equal the container PTS?
    d_model = [abs(pts[i] - i / fps) for i in range(n)]                          # error of the backend's time model, against TRUE PTS
    gaps = [round((pts[i + 1] - pts[i]) * 1000) for i in range(n - 1)]
    print(f"{label:38s} frames: ffprobe {len(pts)}, OpenCV {len(cvt)} | OpenCV fps={fps:6.3f} | max|OpenCV POS_MSEC - ffprobe PTS| = {d_cv_vs_pts*1000:5.1f} ms | model error t=idx/fps vs TRUE PTS: max {max(d_model)*1000:6.1f} ms = {max(d_model)*fps:5.2f} frames, mean {sum(d_model)/n*1000:6.1f} ms | PTS gaps (ms) min {min(gaps)} max {max(gaps)}")
for seed, k in ((3, 25), (11, 40), (5, 10)):
    random.seed(seed); run(f"random removed (seed {seed})", random.sample(range(5, 95), k))
run("burst removed (30..49)", range(30, 50)); run("single removed (50)", [50]); run("every 2nd removed", range(1, 100, 2)); run("every 5th removed", [n for n in range(100) if n % 5 == 4]); run("CONTROL none removed", [])
shutil.rmtree(d, ignore_errors=True)
