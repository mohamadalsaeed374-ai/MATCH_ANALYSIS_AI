"""Stage 3.1 decision implemented: record time = TRUE container timestamp (exact for variable-frame-rate video)."""
import shutil, subprocess, tempfile, unittest
from pathlib import Path
import numpy as np, cv2
from src import video_processor as vp
from src.analysis_runner import _time_s

HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def _raw(path, n=100, fps=25):
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 96))
    for i in range(n): wr.write(np.full((96, 160, 3), i * 7 % 255, np.uint8))
    wr.release()


def _ffprobe_pts(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return [float(t) for line in out.splitlines() for t in [line.split(",")[0].strip()] if t and t != "N/A"]


def _vfr_args():
    """FFmpeg >= 5.1 spells it -fps_mode (FFmpeg 8 removed -vsync); older builds only know -vsync."""
    probe = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=d=0.1", "-fps_mode", "vfr", "-f", "null", "-"],
                           capture_output=True)
    return ["-fps_mode", "vfr"] if probe.returncode == 0 else ["-vsync", "vfr"]


class TestTimeHelper(unittest.TestCase):
    def test_pts_wins_over_index(self): self.assertEqual(_time_s(30, 25.0, 1500.0), 1.5)          # idx/fps would say 1.2
    def test_index_fallback_when_no_pts(self): self.assertEqual(_time_s(25, 25.0, None), 1.0)
    def test_unknown_fps_means_no_time(self): self.assertIsNone(_time_s(25, None, 1000.0)); self.assertIsNone(_time_s(25, 0, None))


class TestIterFramesPts(unittest.TestCase):
    def setUp(self): self.d = tempfile.TemporaryDirectory(); self.dir = Path(self.d.name)
    def tearDown(self): self.d.cleanup()

    def test_constant_frame_rate_matches_index_over_fps(self):
        p = self.dir / "cfr.mp4"; _raw(p, 20); pts = {}; got = []
        for idx, _ in vp.iter_frames(p, 1, pts_ms=pts): got.append((idx, pts["last"]))
        self.assertEqual(len(got), 20)
        for idx, ms in got: self.assertAlmostEqual(ms / 1000.0, idx / 25.0, delta=0.002)

    def test_stride_reports_the_pts_of_the_yielded_frame(self):
        p = self.dir / "cfr.mp4"; _raw(p, 20); pts = {}; got = [(i, pts["last"]) for i, _ in vp.iter_frames(p, 5, pts_ms=pts)]
        self.assertEqual([i for i, _ in got], [0, 5, 10, 15])
        for idx, ms in got: self.assertAlmostEqual(ms / 1000.0, idx / 25.0, delta=0.002)

    @unittest.skipUnless(HAVE_FFMPEG, "ffmpeg/ffprobe not installed")
    def test_variable_frame_rate_follows_true_pts_not_index_over_average_fps(self):
        raw, vfr = self.dir / "raw.mp4", self.dir / "vfr.mp4"; _raw(raw, 100)
        drops = "+".join(f"eq(n\\,{n})" for n in range(30, 50))                                   # one 20-frame burst removed
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-vf", f"select='not({drops})'", *_vfr_args(),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vfr)], check=True)
        truth = _ffprobe_pts(vfr); info = vp.probe(vfr); pts = {}; got = []
        for idx, _ in vp.iter_frames(vfr, 1, pts_ms=pts): got.append(pts["last"] / 1000.0)
        self.assertEqual(len(got), len(truth)); self.assertEqual(len(got), 80)
        self.assertLess(max(abs(a - b) for a, b in zip(got, truth)), 0.002)                          # recorded time == true PTS
        old_model_err = max(abs(truth[i] - i / info.fps) for i in range(len(truth)))
        self.assertGreater(old_model_err, 0.3)                                                       # the idx/fps model WAS off by >300 ms here


if __name__ == "__main__": unittest.main()
