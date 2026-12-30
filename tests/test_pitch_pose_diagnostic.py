"""Diagnostic tool with a synthetic video, a fake estimator and a fake nvidia-smi."""
import contextlib, io, json, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import cv2
import numpy as np

import config
from src.homography import apply_h
from src.pitch_keypoint_estimator import PitchModelError
from src.pitch_keypoint_mapping import INDEX_TO_LANDMARK
from src.pitch_model import PitchModel
from tools import pitch_pose_diagnostic as diag

W, H_ = 1280, 720
TRUE_H = cv2.getPerspectiveTransform(np.float32([[20, 0], [85, 0], [95, 68], [10, 68]]),
                                     np.float32([[250, 200], [1030, 200], [1500, 720], [-220, 720]]))


def good_keypoints():
    out = np.zeros((32, 3), np.float32); catalog = PitchModel().landmarks()
    for i, name in INDEX_TO_LANDMARK.items():
        x, y = apply_h(TRUE_H, [catalog[name]])[0][0]
        if 0 <= x <= W and 0 <= y <= H_: out[i] = (x, y, 0.9)
    return out


class FakeEstimator:
    det_conf, imgsz, device, warnings, last_det_conf = 0.25, 640, "cpu", [], 0.9

    def __init__(self, outputs):
        self.outputs, self.n, self.closed = outputs, 0, False

    def estimate(self, frame):
        value = self.outputs[self.n % len(self.outputs)]; self.n += 1
        if isinstance(value, Exception): raise value
        return value

    def close(self): self.closed = True


def fake_smi(readings):
    values = iter(readings); last = [readings[-1]]
    def run(cmd, **kwargs):
        last[0] = next(values, last[0])
        return NS(returncode=0, stdout=f"{last[0]}, 6141, NVIDIA GeForce RTX 4050 Laptop GPU\n")
    return run


class Base(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory(); self.addCleanup(self._t.cleanup)
        self.dir = Path(self._t.name)
        self.video = self.dir / "clip.mp4"
        vw = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H_))
        for _ in range(30): vw.write(np.full((H_, W, 3), (40, 120, 40), np.uint8))
        vw.release()

    def run_tool(self, outputs, out="out", **kw):
        self.est = FakeEstimator(outputs)
        kw.setdefault("monitor", diag.GpuMonitor(run=fake_smi([500, 900, 1200]), interval_s=60))
        return diag.run(self.video, self.dir / out, lambda: self.est, **kw)


class Report(Base):
    def test_outputs_and_statuses(self):
        s = self.run_tool([good_keypoints(), None, np.zeros((32, 3), np.float32)], interval_s=0.5)
        self.assertEqual(s["settings"]["stride"], 5); self.assertEqual(s["samples"], 6); self.assertEqual(s["pitch_found"], 4)
        self.assertEqual(s["status_counts"], {"calibrated": 2, "approximate": 0, "uncalibrated": 4})
        out = self.dir / "out"
        for name in ("report.json", "samples.csv", "index.html"): self.assertTrue((out / name).is_file(), name)
        report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        for row in report["samples"]:
            self.assertTrue((out / row["image"]).is_file()); self.assertTrue((out / row["raw"]).is_file())
        page = (out / "index.html").read_text(encoding="utf-8")
        self.assertIn("lines match", page); self.assertIn("images/0000_overlay.jpg", page)
        self.assertTrue(self.est.closed)

    def test_overlay_draws_the_projected_lines_only_with_a_homography(self):
        frame = np.zeros((H_, W, 3), np.uint8); kp = good_keypoints()
        mapping, result = diag.judge(kp, frame.shape, PitchModel())
        img = diag.draw_overlay(frame, kp, mapping, result, "x")
        x, y = apply_h(TRUE_H, [(52.5, 25.0)])[0][0]                   # on the halfway line, away from any keypoint
        patch = lambda a: a[int(y) - 3:int(y) + 4, int(x) - 3:int(x) + 4, 1].max()
        self.assertGreater(patch(img), 100)
        self.assertEqual(patch(diag.draw_overlay(frame, None, None, None, "x")), 0)

    def test_long_video_is_sampled_over_its_whole_length(self):
        self.assertEqual(diag.sample_stride(25, 135000, 0.5, 200), 675)
        self.assertEqual(diag.sample_stride(0, 0, 0.5, 200), 12)

    def test_library_zeroing_is_counted(self):
        kp = good_keypoints(); kp[0] = (0, 0, 0.3); kp[1] = (50, 60, 0.3)
        s = self.run_tool([kp], max_samples=1)
        self.assertEqual(s["low_confidence_keypoints"], {"moved_to_origin_by_library": 1, "coordinates_preserved": 1})

    def test_model_errors_stop_after_a_run(self):
        s = self.run_tool([PitchModelError("boom")], interval_s=0.1)
        self.assertEqual(s["samples"], diag.MAX_CONSECUTIVE_ERRORS); self.assertIn("stopped", s["errors"][-1])

    def test_detector_is_run_and_its_failure_is_reported(self):
        frames = []
        s = self.run_tool([None], make_detector=lambda: NS(detect=frames.append), max_samples=3)
        self.assertEqual(len(frames), 3); self.assertTrue(s["gpu_memory"]["detector_loaded_and_run"])
        def fail(frame): raise RuntimeError("CUDA out of memory")
        s = self.run_tool([None], out="o2", make_detector=lambda: NS(detect=fail), max_samples=3)
        self.assertIn("out of memory", s["detector_error"]); self.assertFalse(s["gpu_memory"]["detector_loaded_and_run"])

    def test_non_empty_output_folder_is_refused(self):
        (self.dir / "out").mkdir(); (self.dir / "out" / "keep.txt").write_text("x")
        with self.assertRaises(ValueError): self.run_tool([None])

    def test_non_ascii_output_folder(self):
        self.run_tool([None], out="نتائج", max_samples=1)
        self.assertTrue((self.dir / "نتائج" / "images" / "0000_overlay.jpg").is_file())

    def test_folder_names_are_safe(self):
        self.assertEqual(diag.safe_name("match [1] {a},b"), "match_1_a_b"); self.assertEqual(diag.safe_name("مباراة"), "video")

    def test_missing_model_gives_exit_code_2(self):
        err = io.StringIO()
        with mock.patch.object(config, "MODEL_DIR", self.dir / "none"), contextlib.redirect_stderr(err):
            code = diag.main([str(self.video), "--out", str(self.dir / "m")])
        self.assertEqual(code, 2); self.assertIn("pitch model not found", err.getvalue())


class Memory(unittest.TestCase):
    def test_baseline_peak_and_total_from_nvidia_smi(self):
        m = diag.GpuMonitor(run=fake_smi([700, 2500, 1800]))
        for _ in range(3): m.sample()
        r = m.report()
        self.assertEqual((r["used_before_loading_mib"], r["peak_used_mib"], r["increase_mib"], r["total_mib"]), (700, 2500, 1800, 6141))
        self.assertEqual(r["source"], "nvidia-smi")

    def test_unavailable_gpu_is_stated(self):
        def missing(*a, **k): raise FileNotFoundError("nvidia-smi")
        with mock.patch.dict("sys.modules", {"torch": None}):
            m = diag.GpuMonitor(run=missing); m.start(); m.stop()
            self.assertFalse(m.report()["available"])


if __name__ == "__main__":
    unittest.main()
