# Complements stage31_vfr_pts_v2.py (whose 7 drop scenarios succeeded; its final CONTROL failed because an EMPTY drop list produced select='not()').
# Fix: with no frames to drop the expression is select=1 (pass every frame). Same comparison logic as v2: index by index, order preserved, nothing sorted.
import subprocess, tempfile, shutil
from pathlib import Path
import numpy as np, cv2
d = Path(tempfile.mkdtemp()); N, W, H, FPS = 100, 320, 180, 25; raw = d / "raw.mp4"; wr = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
for i in range(N):
    img = np.full((H, W, 3), 90, np.uint8)
    for b in range(8): img[10:40, 10 + b * 36:10 + b * 36 + 30] = 255 if (i >> b) & 1 else 0
    cv2.circle(img, (20 + i * 3, 120), 12, (40, 200, 240), -1); wr.write(img)
wr.release()
def expr(drops): return "select='not(" + "+".join(f"eq(n\\,{n})" for n in sorted(drops)) + ")'" if drops else "select=1"        # <- the fix
def read_pts(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time", "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout
    vals, na = [], 0
    for line in out.splitlines():
        tok = [t.strip() for t in line.split(",") if t.strip() != ""]
        if not tok: continue
        if tok[0] == "N/A": na += 1; continue
        vals.append(float(tok[0]))
    return vals, na
out = d / "control.mp4"; print("ffmpeg filter used:", expr([]))
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-vf", expr([]), "-vsync", "vfr", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)], check=True)
pts, na = read_pts(out); cap = cv2.VideoCapture(str(out)); fps = cap.get(cv2.CAP_PROP_FPS); cv = []
while True:
    ok, _ = cap.read()
    if not ok: break
    cv.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
cap.release(); n = min(len(pts), len(cv)); ooo = sum(1 for a, b in zip(pts, pts[1:]) if b < a)
e_model = [abs(pts[i] - i / fps) for i in range(n)]; e_cv = [abs(cv[i] - pts[i]) for i in range(n)]
print(f"{'CONTROL: none removed':34s} expected {N:3d} frames | ffprobe {len(pts):3d} (N/A {na}, out-of-order pairs {ooo}) | OpenCV {len(cv):3d} | avg fps {fps:6.3f}")
print(f"{'':34s} MODEL idx/fps vs true PTS : max {max(e_model)*1000:7.1f} ms = {max(e_model)*fps:5.2f} frames | mean {sum(e_model)/n*1000:6.1f} ms")
print(f"{'':34s} OpenCV POS_MSEC vs true PTS: max {max(e_cv)*1000:7.1f} ms | mean {sum(e_cv)/n*1000:6.1f} ms")
shutil.rmtree(d, ignore_errors=True)
