# Reproduce: python3 stage31_vfr_random.py   (needs ffmpeg with libx264 + OpenCV; no project code)
import random, subprocess, tempfile, shutil
from pathlib import Path
import numpy as np, cv2
d = Path(tempfile.mkdtemp()); N, W, H, FPS = 100, 320, 180, 25; raw = d / "raw.mp4"; wr = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
for i in range(N):
    img = np.full((H, W, 3), 90, np.uint8)
    for b in range(8): img[10:40, 10 + b * 36:10 + b * 36 + 30] = 255 if (i >> b) & 1 else 0
    cv2.circle(img, (20 + i * 3, 120), 12, (40, 200, 240), -1); wr.write(img)
wr.release()
def expr(drops): return "select='not(" + "+".join(f"eq(n\\,{n})" for n in sorted(drops)) + ")'"      # '+' = logical OR; commas escaped for the filtergraph
def run(label, drops):
    out = d / (label.replace(" ", "_").replace("(", "").replace(")", "").replace(",", "").replace("..", "-") + ".mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-vf", expr(drops), "-vsync", "vfr", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)], check=True)
    cap = cv2.VideoCapture(str(out)); fps = cap.get(cv2.CAP_PROP_FPS); dr = []; i = 0
    while True:
        ok, _ = cap.read()
        if not ok: break
        dr.append(abs(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 - i / fps)); i += 1
    cap.release()
    print(f"{label:40s} removed {len(list(drops)):2d} -> decoded {len(dr):3d} frames (expected {N-len(list(drops))}) | OpenCV fps={fps:6.3f} | drift max {max(dr)*1000:7.1f} ms = {max(dr)*fps:5.2f} frames, mean {sum(dr)/len(dr)*1000:6.1f} ms")
for seed, k in ((3, 25), (11, 40), (5, 10)):
    random.seed(seed); run(f"random frames removed (seed {seed})", random.sample(range(5, 95), k))
run("one 20-frame burst removed (30..49)", range(30, 50)); run("first 10 frames removed", range(0, 10)); run("single frame removed (50)", [50])
shutil.rmtree(d, ignore_errors=True)
