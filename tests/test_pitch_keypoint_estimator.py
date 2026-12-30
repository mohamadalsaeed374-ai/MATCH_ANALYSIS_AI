"""PitchKeypointEstimator with a fake Ultralytics model (no torch, no weights needed)."""
import inspect, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from src import pitch_keypoint_mapping as mapping
from src.pitch_keypoint_estimator import DEFAULT_DET_CONF, PitchKeypointEstimator, PitchModelError

FRAME = np.zeros((72, 128, 3), np.uint8)


class Tensor:
    def __init__(self, a): self.a = np.asarray(a)
    def cpu(self): return self
    def numpy(self): return self.a


class FakeModel:
    def __init__(self, boxes=((0.9, 0),), task="pose", names=None, kpt_shape=(32, 3), data=None, error=None):
        self.task, self.names = task, {0: "pitch"} if names is None else names
        self.model = NS(kpt_shape=None if kpt_shape is None else list(kpt_shape))
        self.boxes, self.data, self.error, self.calls = list(boxes), data, error, []

    def predict(self, frame, **kwargs):
        self.calls.append(kwargs)
        if self.error: raise self.error
        data = self.data
        if data is None:
            data = np.stack([np.full((32, 3), i, np.float64) for i in range(len(self.boxes))]) if self.boxes else np.zeros((0, 32, 3))
        boxes = NS(conf=Tensor([c for c, _ in self.boxes]), cls=Tensor([k for _, k in self.boxes]))
        return [NS(boxes=boxes, keypoints=NS(data=Tensor(data)))]


class Base(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory(); self.addCleanup(self._t.cleanup)
        self.weights = Path(self._t.name) / "pitch.pt"; self.weights.write_bytes(b"x")

    def make(self, model=None, **kw):
        model = model or FakeModel(); self.loads = []
        kw.setdefault("cuda_available", False)
        return PitchKeypointEstimator(self.weights, yolo_factory=lambda p: self.loads.append(p) or model, **kw), model


class Loading(Base):
    def test_loaded_once_and_reused(self):
        est, model = self.make()
        for _ in range(3): est.estimate(FRAME)
        self.assertEqual(len(self.loads), 1); self.assertEqual(len(model.calls), 3)

    def test_missing_file(self):
        with self.assertRaisesRegex(PitchModelError, "not found"):
            PitchKeypointEstimator(Path(self._t.name) / "none.pt", yolo_factory=lambda p: FakeModel())

    def test_load_failure_is_wrapped(self):
        def boom(path): raise OSError("corrupt")
        with self.assertRaisesRegex(PitchModelError, "corrupt"):
            PitchKeypointEstimator(self.weights, yolo_factory=boom, cuda_available=False)

    def test_wrong_models_are_refused(self):
        for model, message in ((FakeModel(task="detect"), "pose"), (FakeModel(names={0: "person"}), "pitch"),
                               (FakeModel(kpt_shape=(17, 3)), "kpt_shape")):
            with self.assertRaisesRegex(PitchModelError, message): self.make(model)

    def test_device_selection(self):
        self.assertEqual(self.make(device="auto", cuda_available=False)[0].device, "cpu")
        self.assertEqual(self.make(device="auto", cuda_available=True)[0].device, "cuda:0")
        est, _ = self.make(device="cuda", cuda_available=False)
        self.assertEqual(est.device, "cpu"); self.assertTrue(est.warnings)

    def test_close_is_idempotent_and_final(self):
        est, _ = self.make(); est.close(); est.close()
        with self.assertRaises(PitchModelError): est.estimate(FRAME)


class Inference(Base):
    def test_shape_dtype_and_arguments(self):
        est, model = self.make()
        out = est.estimate(FRAME)
        self.assertEqual(out.shape, (32, 3)); self.assertEqual(out.dtype, np.float32)
        self.assertEqual(model.calls[0], {"imgsz": 640, "conf": 0.25, "device": "cpu", "verbose": False})

    def test_highest_confidence_pitch_wins(self):
        est, _ = self.make(FakeModel(boxes=((0.4, 0), (0.8, 0), (0.6, 0))))
        self.assertTrue((est.estimate(FRAME) == 1).all()); self.assertAlmostEqual(est.last_det_conf, 0.8)

    def test_det_conf_is_configurable(self):
        est, model = self.make(FakeModel(boxes=((0.4, 0),)), det_conf=0.5)
        self.assertIsNone(est.estimate(FRAME)); self.assertEqual(model.calls[0]["conf"], 0.5)

    def test_det_conf_does_not_touch_the_keypoint_threshold(self):
        self.make(det_conf=0.05)
        self.assertEqual(DEFAULT_DET_CONF, 0.25); self.assertEqual(mapping.DEFAULT_MIN_CONFIDENCE, 0.5)
        self.assertEqual(inspect.signature(mapping.map_keypoints).parameters["min_confidence"].default, 0.5)

    def test_invalid_det_conf(self):
        for bad in (0, -1, 1.5, float("nan"), True, "0.3"):
            with self.assertRaises(ValueError): self.make(det_conf=bad)

    def test_nothing_detected(self):
        self.assertIsNone(self.make(FakeModel(boxes=()))[0].estimate(FRAME))
        model = FakeModel(); model.predict = lambda f, **k: [NS(boxes=None, keypoints=None)]
        self.assertIsNone(self.make(model)[0].estimate(FRAME))

    def test_bad_output_shape(self):
        est, _ = self.make(FakeModel(data=np.zeros((1, 17, 3)), kpt_shape=None))
        with self.assertRaisesRegex(PitchModelError, "shape"): est.estimate(FRAME)

    def test_inference_error_is_wrapped(self):
        est, _ = self.make(FakeModel(error=RuntimeError("CUDA out of memory")))
        with self.assertRaisesRegex(PitchModelError, "out of memory"): est.estimate(FRAME)

    def test_invalid_frame(self):
        est, _ = self.make()
        for bad in (None, np.zeros((10, 10)), np.zeros((0, 0, 3))):
            with self.assertRaises(ValueError): est.estimate(bad)


if __name__ == "__main__":
    unittest.main()
