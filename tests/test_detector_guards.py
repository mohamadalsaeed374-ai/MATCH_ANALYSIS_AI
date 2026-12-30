"""Stage 4.2-A tests: (1) a pose / keypoint / non-player model can never be used as THE detector, (2) every analysis records which
weights file and input size produced it, (3) the new optional `imgsz` option. No real Ultralytics / PyTorch / weights are used:
`ultralytics` and `torch` are replaced by tiny fakes for the duration of each test. Passing here proves the guard logic and the plumbing,
NOT real-model behaviour (that needs the real weights on the target machine)."""
import sys, tempfile, types, unittest
from pathlib import Path
from unittest import mock
import numpy as np

from src.detector import YoloDetector, WrongModelError, ModelMissingError, check_model_suitability
from src.detector_factory import create_detector
from src.analysis_runner import AnalysisOptions, _provenance
from tests.test_pipeline_integration import Rig
from tests.test_web_api import Base, synth_factory

PLAYERS = {0: "Ball", 1: "Goalkeeper", 2: "Player", 3: "Referee"}      # class names reported for best_players_gk_ball_960_s_e502.pt
MODELS = {                                                              # file name -> (task, class names) of the FAKE model
    "players.pt": ("detect", PLAYERS),
    "ball_only.pt": ("detect", {0: "ball"}),
    "pitch_pose.pt": ("pose", {0: "pitch"}),
    "pitch_detect_named.pt": ("detect", {0: "pitch"}),
    "no_ball.pt": ("detect", {0: "player", 1: "goalkeeper", 2: "referee"}),
    "coco.pt": ("detect", {0: "person", 32: "sports ball"}),
}


class _T:
    def __init__(self, a): self.a = np.array(a, dtype=float)
    def cpu(self): return self
    def numpy(self): return self.a


class _FakeYOLO:
    calls = []
    def __init__(self, path):
        self.task, self.names = MODELS[Path(path).name]
    def predict(self, frame, imgsz, conf, device, verbose):
        _FakeYOLO.calls.append(dict(imgsz=imgsz, conf=conf, device=device))
        boxes = types.SimpleNamespace(xyxy=_T([[10, 10, 50, 90], [100, 100, 120, 120], [5, 5, 9, 9]]), conf=_T([0.9, 0.8, 0.7]), cls=_T([2, 0, 3]))
        return [types.SimpleNamespace(boxes=boxes)]


def fake_libs():
    ultra = types.ModuleType("ultralytics"); ultra.YOLO = _FakeYOLO
    torch = types.ModuleType("torch"); torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    return mock.patch.dict(sys.modules, {"ultralytics": ultra, "torch": torch})


def weights_file(directory, name):
    p = Path(directory) / name; p.write_bytes(b"fake weights"); return p


class TestSuitabilityRule(unittest.TestCase):
    def test_the_football_player_model_is_accepted_without_warnings(self):
        r = check_model_suitability("detect", PLAYERS)
        self.assertEqual(r["roles"], {"Ball": "ball", "Goalkeeper": "goalkeeper", "Player": "player", "Referee": "referee"}); self.assertEqual(r["warnings"], [])

    def test_a_pose_model_is_refused_and_named_as_such(self):
        with self.assertRaises(WrongModelError) as c: check_model_suitability("pose", {0: "pitch"})
        self.assertIn("'pose' model", str(c.exception)); self.assertIn("pitch-keypoint", str(c.exception))

    def test_every_non_detect_task_is_refused(self):
        for task in ("pose", "segment", "classify", "obb"):
            with self.assertRaises(WrongModelError, msg=task): check_model_suitability(task, PLAYERS)

    def test_classes_without_a_player_are_refused_and_listed(self):
        for names in ({0: "pitch"}, {0: "ball"}, {0: "referee", 1: "ball"}, {}, None):
            with self.assertRaises(WrongModelError, msg=str(names)): check_model_suitability("detect", names)
        with self.assertRaises(WrongModelError) as c: check_model_suitability("detect", {0: "pitch", 1: "cone"})
        self.assertIn("pitch, cone", str(c.exception))

    def test_unknown_task_attribute_is_tolerated_like_before(self):
        self.assertEqual(check_model_suitability(None, PLAYERS)["warnings"], [])           # older Ultralytics objects without .task

    def test_class_names_may_come_as_a_list(self):
        self.assertEqual(check_model_suitability("detect", ["player", "ball"])["roles"], {"player": "player", "ball": "ball"})

    def test_missing_ball_or_referee_class_gives_honest_warnings_not_errors(self):
        w = check_model_suitability("detect", {0: "player", 1: "goalkeeper", 2: "referee"})["warnings"]
        self.assertEqual(len(w), 1); self.assertIn("no ball class", w[0])
        w = check_model_suitability("detect", {0: "player", 1: "ball"})["warnings"]; self.assertEqual(len(w), 1); self.assertIn("no referee class", w[0])
        self.assertEqual(check_model_suitability("detect", {0: "person", 32: "sports ball"})["warnings"], ["this model has no referee class: referees cannot be separated from players"])

    def test_wrong_model_is_a_model_missing_error_so_existing_handlers_still_catch_it(self):
        self.assertTrue(issubclass(WrongModelError, ModelMissingError))


class TestRealDetectorWrapperWithFakeLibraries(unittest.TestCase):
    def setUp(self): self.d = tempfile.TemporaryDirectory(); _FakeYOLO.calls.clear()
    def tearDown(self): self.d.cleanup()

    def test_provenance_attributes_are_set_from_the_weights_file(self):
        with fake_libs():
            det = YoloDetector(weights_file(self.d.name, "players.pt"), "cpu")
        self.assertEqual((det.weights_name, det.imgsz, det.device), ("players.pt", 1280, "cpu")); self.assertEqual(det.model_warnings, [])
        self.assertEqual(det.class_roles["Player"], "player")

    def test_detection_behaviour_is_unchanged(self):
        with fake_libs():
            det = YoloDetector(weights_file(self.d.name, "players.pt"), "cpu"); out = det.detect(np.zeros((100, 100, 3), np.uint8))
        self.assertEqual([(d.role, round(d.score, 1)) for d in out], [("player", 0.9), ("ball", 0.8), ("referee", 0.7)])
        self.assertEqual(_FakeYOLO.calls[-1], dict(imgsz=1280, conf=0.1, device="cpu"))

    def test_pose_model_never_gets_past_the_constructor(self):
        with fake_libs():
            for name in ("pitch_pose.pt", "pitch_detect_named.pt", "ball_only.pt"):
                with self.assertRaises(WrongModelError, msg=name): YoloDetector(weights_file(self.d.name, name), "cpu")

    def test_ball_less_model_loads_with_a_warning(self):
        with fake_libs(): det = YoloDetector(weights_file(self.d.name, "no_ball.pt"), "cpu")
        self.assertIn("no ball class", det.model_warnings[0])

    def test_factory_passes_imgsz_and_defaults_to_1280(self):
        st = {"available": True, "reason": None, "gpu": {"cuda_available": False}}
        w = str(weights_file(self.d.name, "players.pt"))
        with fake_libs():
            self.assertEqual(create_detector(w, "cpu", status=st).imgsz, 1280)
            self.assertEqual(create_detector(w, "cpu", status=st, imgsz=960).imgsz, 960)
            create_detector(w, "cpu", status=st, imgsz=960).detect(np.zeros((50, 50, 3), np.uint8))
        self.assertEqual(_FakeYOLO.calls[-1]["imgsz"], 960)

    def test_factory_refuses_the_pitch_model(self):
        st = {"available": True, "reason": None, "gpu": {"cuda_available": False}}
        with fake_libs():
            with self.assertRaises(WrongModelError): create_detector(str(weights_file(self.d.name, "pitch_pose.pt")), "cpu", status=st)


class TestImgszOption(unittest.TestCase):
    def test_default_is_unset_and_serialised(self):
        o = AnalysisOptions.from_dict({}); self.assertIsNone(o.imgsz); self.assertIn("imgsz", o.to_dict()); self.assertIsNone(o.to_dict()["imgsz"])

    def test_valid_sizes(self):
        for v in (320, 640, 960, 1280, 1920, 960.0): self.assertEqual(AnalysisOptions.from_dict({"imgsz": v}).imgsz, int(v))

    def test_invalid_sizes_are_rejected_with_a_reason(self):
        for v in (0, 100, 319, 1000, 1281, 1952, 4000, -640, "960", "abc", float("nan"), 960.5, True):      # strings are refused like every other numeric option
            with self.assertRaises(ValueError, msg=repr(v)): AnalysisOptions.from_dict({"imgsz": v})

    def test_null_means_default(self): self.assertIsNone(AnalysisOptions.from_dict({"imgsz": None}).imgsz)

    def test_unknown_options_are_still_rejected(self):
        with self.assertRaises(ValueError): AnalysisOptions.from_dict({"imgz": 960})


class TestProvenanceInTheStoredAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.rig = Rig(1)
    @classmethod
    def tearDownClass(cls): cls.rig.close()

    def test_weights_imgsz_and_model_warnings_are_recorded(self):
        det = self.rig.det(); det.weights_name, det.imgsz, det.model_warnings = "players.pt", 960, ["this model has no ball class: x"]
        meta = self.rig.store.get_meta(self.rig.run(detector=det))
        self.assertEqual((meta["provenance"]["weights"], meta["provenance"]["imgsz"]), ("players.pt", 960))
        self.assertIn("this model has no ball class: x", meta["warnings"])

    def test_a_detector_without_these_attributes_still_works_and_records_none(self):
        p = _provenance(self.rig.det()); self.assertIsNone(p["weights"]); self.assertIsNone(p["imgsz"])


class TestWrongModelThroughTheWebApi(Base):
    def test_a_refused_model_fails_the_job_with_a_clear_message_and_leaves_nothing(self):
        self.new_app(detector_factory=synth_factory(fail=WrongModelError("This weights file is a 'pose' model, not an object-detection model.")))
        before = len(self.mai.store.list_matches()); j = self.analyze(self.video())
        self.assertEqual((j["state"], j["error"]["code"]), ("failed", "model_missing")); self.assertIn("'pose' model", j["error"]["message"])
        self.assertEqual(len(self.mai.store.list_matches()), before)

    def test_bad_imgsz_is_a_400_before_any_job_starts(self):
        r = self.c.post("/api/analyze", json={"video_id": self.video(), "options": {"imgsz": 1000}})
        self.assertEqual((r.status_code, r.get_json()["error"]["code"]), (400, "bad_options")); self.assertIn("multiple of 32", r.get_json()["error"]["message"])

    def test_good_imgsz_reaches_the_detector_factory(self):
        seen = []
        def factory(opts): seen.append(opts.imgsz); return synth_factory()(opts)
        self.new_app(detector_factory=factory); self.analyze(self.video(), {"imgsz": 960}); self.assertEqual(seen, [960])


if __name__ == "__main__":
    unittest.main()
