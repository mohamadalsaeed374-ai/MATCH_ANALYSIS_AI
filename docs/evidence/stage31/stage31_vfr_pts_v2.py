# Reproduce: python3 stage31_vfr_pts_v2.py  (ffmpeg + ffprobe + OpenCV only; no project code).
# Compares for each VFR test file, INDEX BY INDEX and in the order the tools emit them (nothing is sorted):
#   PTS   = true per-frame presentation timestamp from ffprobe            (ground truth)
#   MODEL = idx / average-fps   (what the backend records today: t = round(idx / fps, 3))
#   CV    = OpenCV CAP_PROP_POS_MSEC read after each frame
import random, subprocess, tempfile, shutil
from pathlib import Path
import numpy as np, cv2
d = Path(tempfile.mkdtemp()); N, W, H, FPS = 100, 320, 180, 25; raw = d / "raw.mp4"; wr = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
for i in range(N):
    img = np.full((H, W, 3), 90, np.uint8)
    for b in range(8): img[10:40, 10 + b * 36:10 + b * 36 + 30] = 255 if (i >> b) & 1 else 0
    cv2.circle(img, (20 + i * 3, 120), 12, (40, 200, 240), -1); wr.write(img)
wr.release()
def expr(drops): return "select='not(" + "+".join(f"eq(n\\,{n})" for n in sorted(drops)) + ")'"     # '+' = OR; commas escaped for the filtergraph
def read_pts(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time", "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout
    vals, na = [], 0
    for line in out.splitlines():
        tok = [t.strip() for t in line.split(",") if t.strip() != ""]        # tolerate trailing commas / empty fields
        if not tok: continue
        if tok[0] == "N/A": na += 1; continue
        vals.append(float(tok[0]))
    return vals, na                                                           # ORDER PRESERVED
def run(label, drops):
    drops = list(drops); out = d / (label.split(" (")[0].replace(" ", "_") + f"_{len(drops)}.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-vf", expr(drops), "-vsync", "vfr", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)], check=True)
    pts, na = read_pts(out); cap = cv2.VideoCapture(str(out)); fps = cap.get(cv2.CAP_PROP_FPS); cv = []
    while True:
        ok, _ = cap.read()
        if not ok: break
        cv.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
    cap.release(); n = min(len(pts), len(cv)); ooo = sum(1 for a, b in zip(pts, pts[1:]) if b < a)
    e_model = [abs(pts[i] - i / fps) for i in range(n)]; e_cv = [abs(cv[i] - pts[i]) for i in range(n)]; e_cvmodel = [abs(cv[i] - i / fps) for i in range(n)]
    print(f"{label:34s} expected {N-len(drops):3d} frames | ffprobe {len(pts):3d} (N/A {na}, out-of-order pairs {ooo}) | OpenCV {len(cv):3d} | avg fps {fps:6.3f}")
    print(f"{'':34s} MODEL idx/fps vs true PTS : max {max(e_model)*1000:7.1f} ms = {max(e_model)*fps:5.2f} frames | mean {sum(e_model)/n*1000:6.1f} ms")
    print(f"{'':34s} OpenCV POS_MSEC vs true PTS: max {max(e_cv)*1000:7.1f} ms | mean {sum(e_cv)/n*1000:6.1f} ms   (OpenCV vs MODEL: max {max(e_cvmodel)*1000:6.1f} ms)")
for seed, k in ((3, 25), (11, 40), (5, 10)):
    random.seed(seed); run(f"random frames removed (seed {seed})", random.sample(range(5, 95), k))
run("one 20-frame burst removed (30..49)", range(30, 50)); run("single frame removed (50)", [50]); run("every 2nd frame removed", range(1, 100, 2)); run("every 5th frame removed", [n for n in range(100) if n % 5 == 4]); run("CONTROL: none removed", [])
shutil.rmtree(d, ignore_errors=True)
