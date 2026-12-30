import tempfile, unittest
from pathlib import Path
import numpy as np, cv2
from src import video_processor as vp

def make_video(path, n=20, w=160, h=96, fps=25):
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(n):
        wr.write(np.full((h, w, 3), i * 10 % 255, np.uint8))
    wr.release()

class TestVideo(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory(); self.p = Path(self.d.name) / "t.mp4"
        make_video(self.p)
    def tearDown(self): self.d.cleanup()

    def test_probe(self):
        i = vp.probe(self.p)
        self.assertEqual((i.width, i.height, i.frame_count), (160, 96, 20))
        self.assertAlmostEqual(i.fps, 25, delta=0.5)

    def test_iter_all_and_stride(self):
        self.assertEqual(len(list(vp.iter_frames(self.p))), 20)
        self.assertEqual([i for i, _ in vp.iter_frames(self.p, stride=5)], [0, 5, 10, 15])

    def test_progress(self):
        seen = []
        list(vp.iter_frames(self.p, progress=lambda a, b: seen.append((a, b))))
        self.assertEqual(seen[-1], (20, 20))

    def test_cancel(self):
        t = vp.CancelToken(); out = []
        for i, _ in vp.iter_frames(self.p, token=t):
            out.append(i)
            if i == 4: t.cancel()
        self.assertEqual(out, [0, 1, 2, 3, 4])

    def test_bad_extension(self):
        with self.assertRaises(vp.VideoError): vp.validate_extension("x.exe")

    def test_missing_and_corrupt(self):
        with self.assertRaises(vp.VideoError): vp.probe(Path(self.d.name) / "nope.mp4")
        bad = Path(self.d.name) / "bad.mp4"; bad.write_bytes(b"not a video" * 100)
        with self.assertRaises(vp.VideoError): vp.probe(bad)

    def test_reference_video_if_present(self):
        ref = Path("/home/claude/ref/ref.mp4")
        if not ref.exists(): self.skipTest("reference not present")
        i = vp.probe(ref)
        self.assertEqual((i.width, i.height), (576, 328))
        self.assertGreater(len(list(vp.iter_frames(ref, stride=24))), 5)

if __name__ == "__main__": unittest.main()
