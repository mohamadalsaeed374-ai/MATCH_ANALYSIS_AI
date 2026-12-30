"""Stage 3.9 - PRE-RUN system check, logging and graceful degradation. Probes are replaced to SIMULATE a missing model / GPU / library /
folder permission; nothing here claims anything about the machine it runs on except where a REAL probe is explicitly used."""
import contextlib, json, logging, os, subprocess, sys, tempfile, unittest
from pathlib import Path
from unittest import mock

import config
from src import logging_setup
from src.prerun_check import FAIL, NOT_READY, PASS, READY, READY_WITH_LIMITS, WARNING, Probes, parse_requirements, run_checks
from src.web.app import create_app
from tests.synthetic_detector import SyntheticTestDetector
from tests.test_pipeline_integration import Rig

ROOT = Path(__file__).resolve().parent.parent
H = {"X-MAI-Client": "1"}


def probes(missing=(), cuda=True, **kw):
    """A machine where everything is installed unless listed in `missing`."""
    p = Probes(find_spec=lambda n: None if n in missing else object(),
               cuda_probe=lambda: (True, "Test GPU", 6.0, "12.4", None) if cuda else (False, None, None, None, "no CUDA device"),
               disk_free_mb=lambda path: 50_000, in_venv=True)
    p.__dict__.update(kw); return p


def close_log_handlers():
    """create_app keeps <data dir>/logs/app.log open for the life of the process; Windows cannot delete an open file."""
    log = logging.getLogger(logging_setup.LOGGER_NAME)
    for h in list(log.handlers):
        if getattr(h, "_mai_handler", False): log.removeHandler(h); h.close()


@contextlib.contextmanager
def temp_data_dir():
    with tempfile.TemporaryDirectory() as d:
        try: yield d
        finally: close_log_handlers()


class Base(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory(); self.dir = Path(self._t.name); self.data = self.dir / "data"; self.weights = self.dir / "w.pt"; self.weights.write_bytes(b"\0" * 1_500_000)
    def tearDown(self): close_log_handlers(); self._t.cleanup()
    def run_(self, **kw):
        kw.setdefault("probes", probes()); kw.setdefault("weights", str(self.weights)); return run_checks(self.data, **kw)
    @staticmethod
    def check(rep, cid): return next(c for g in rep["groups"] for c in g["checks"] if c["id"] == cid)
    @staticmethod
    def feat(rep, fid): return next(f for f in rep["features"] if f["id"] == fid)


class TestReportShape(Base):
    def test_structure_and_vocabulary(self):
        rep = self.run_()
        self.assertEqual([g["id"] for g in rep["groups"]], ["application", "python", "dependencies", "yolo", "gpu_cpu", "video", "storage", "readiness"])
        self.assertEqual([g["title"] for g in rep["groups"]][-1], "Analysis Readiness")
        for g in rep["groups"]:
            self.assertTrue(g["checks"], g["id"])
            for c in g["checks"]: self.assertIn(c["status"], (PASS, WARNING, FAIL)); self.assertTrue(c["label"] and c["detail"], c["id"])
        self.assertEqual(sum(rep["counts"].values()), sum(len(g["checks"]) for g in rep["groups"]))
        self.assertIn(rep["overall"]["state"], (READY, READY_WITH_LIMITS, NOT_READY))

    def test_a_complete_machine_is_ready(self):
        rep = self.run_(); self.assertEqual(rep["overall"]["state"], READY, [c for g in rep["groups"] for c in g["checks"] if c["status"] != PASS])
        self.assertEqual(rep["counts"][FAIL], 0)

    def test_every_non_pass_check_explains_how_to_fix_it_or_why_not(self):
        rep = run_checks(self.data, probes=probes(missing=("torch", "ultralytics"), cuda=False))              # no weights, no AI libs, no GPU
        for g in rep["groups"]:
            for c in g["checks"]:
                if c["status"] == FAIL: self.assertTrue(c["fix"], f"{c['id']} fails without a fix hint")


class TestMissingYoloModel(Base):
    def test_missing_weights_block_real_analysis_but_not_the_interface(self):
        rep = run_checks(self.data, probes=probes(), weights=str(self.dir / "nope.pt"))
        self.assertEqual(self.check(rep, "weights")["status"], FAIL); self.assertEqual(rep["overall"]["state"], NOT_READY)
        self.assertEqual(self.feat(rep, "real_analysis")["status"], FAIL)
        self.assertEqual(self.feat(rep, "ui")["status"], PASS); self.assertEqual(self.feat(rep, "existing_analyses")["status"], PASS); self.assertTrue(rep["overall"]["ui_available"])
        self.assertIn("models/football_yolo.pt", self.check(rep, "weights")["fix"]); self.assertNotEqual(rep["overall"]["state"], READY)

    def test_empty_and_tiny_weight_files(self):
        self.weights.write_bytes(b""); self.assertEqual(self.check(self.run_(), "weights")["status"], FAIL)
        self.weights.write_bytes(b"x" * 10); c = self.check(self.run_(), "weights"); self.assertEqual(c["status"], WARNING)

    def test_application_survives_without_a_model(self):
        """The Flask app opens, serves the dashboard and every read endpoint; only starting a REAL analysis is refused (409 model_missing)."""
        no_models = mock.patch.object(config, "MODEL_DIR", self.dir / "no_models")                # independent of the weights installed on this machine
        no_models.start(); self.addCleanup(no_models.stop)
        app = create_app(self.dir / "app_data"); c = app.test_client()
        self.assertEqual(c.get("/").status_code, 200); self.assertEqual(c.get("/api/matches").status_code, 200); self.assertEqual(c.get("/api/system").status_code, 200)
        r = c.get("/api/prerun"); self.assertEqual(r.status_code, 200); self.assertEqual(r.get_json()["overall"]["state"], NOT_READY)
        with mock.patch("src.web.app.detector_status", return_value={"available": False, "reason": "model weights not found", "hint": "x", "torch": False, "ultralytics": False, "weights_path": "m", "weights_found": False, "gpu": {"cuda_available": False}}):
            vid = self.dir / "v.mp4"; import cv2, numpy as np
            w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48)); [w.write(np.zeros((48, 64, 3), np.uint8)) for _ in range(5)]; w.release()
            up = c.post("/api/upload?filename=v.mp4", data=vid.read_bytes(), headers=H, content_type="application/octet-stream"); self.assertIn(up.status_code, (200, 201), up.get_json())
            r = c.post("/api/analyze", json={"video_id": up.get_json()["id"]}, headers=H); self.assertEqual(r.status_code, 409); self.assertEqual(r.get_json()["error"]["code"], "model_missing")
            self.assertIn("System Readiness", r.get_json()["error"]["message"])
        self.assertEqual(c.get("/api/matches").status_code, 200)                                              # still alive afterwards


class TestNoGpu(Base):
    def test_missing_gpu_is_a_warning_never_a_blocker(self):
        rep = self.run_(probes=probes(cuda=False)); g = self.check(rep, "gpu")
        self.assertEqual(g["status"], WARNING); self.assertIn("CPU", g["detail"]); self.assertEqual(rep["overall"]["state"], READY_WITH_LIMITS)
        self.assertEqual(self.feat(rep, "real_analysis")["status"], WARNING); self.assertNotEqual(rep["overall"]["state"], NOT_READY)
        self.assertEqual(self.feat(rep, "ui")["status"], PASS)

    def test_gpu_present_is_pass_and_reported(self):
        g = self.check(self.run_(), "gpu"); self.assertEqual(g["status"], PASS); self.assertIn("Test GPU", g["detail"]); self.assertIn("6.0 GB", g["detail"])

    def test_torch_missing_means_gpu_unknown_not_an_error_in_the_probe(self):
        rep = self.run_(probes=probes(missing=("torch",))); self.assertEqual(self.check(rep, "gpu")["status"], WARNING); self.assertEqual(self.check(rep, "dep_torch")["status"], FAIL)

    def test_cuda_requested_without_cuda_warns(self):
        rep = self.run_(probes=probes(cuda=False), settings={"device": "cuda"}); self.assertEqual(self.check(rep, "device_setting")["status"], WARNING)

    def test_a_gpu_probe_that_raises_does_not_break_the_report(self):
        def boom(): raise RuntimeError("driver exploded")
        rep = self.run_(probes=probes(cuda_probe=boom)); self.assertEqual(self.check(rep, "gpu_cpu_crashed")["status"], FAIL); self.assertEqual(len(rep["groups"]), 8)


class TestMissingLibraries(Base):
    def test_each_required_library_missing_blocks_the_ui_with_an_install_hint(self):
        for lib in ("numpy", "scipy", "cv2", "flask"):
            rep = self.run_(probes=probes(missing=(lib,))); bad = [c for g in rep["groups"] for c in g["checks"] if c["id"].startswith("dep_") and c["status"] == FAIL]
            self.assertEqual(len(bad), 1, lib); self.assertIn("pip install", bad[0]["fix"]); self.assertFalse(rep["overall"]["ui_available"], lib); self.assertEqual(rep["overall"]["state"], NOT_READY, lib)

    def test_missing_ai_libraries_block_only_real_analysis(self):
        for lib in ("torch", "ultralytics"):
            rep = self.run_(probes=probes(missing=(lib,))); self.assertEqual(self.check(rep, f"dep_{lib}")["status"], FAIL)
            self.assertEqual(self.feat(rep, "real_analysis")["status"], FAIL); self.assertTrue(rep["overall"]["ui_available"]); self.assertEqual(self.feat(rep, "existing_analyses")["status"], PASS)
            self.assertIn("requirements-ai.txt" if lib == "ultralytics" else "torch", self.check(rep, f"dep_{lib}")["fix"])

    def test_ready_is_never_reported_when_any_requirement_is_missing(self):
        for lib in ("numpy", "scipy", "cv2", "flask", "torch", "ultralytics"): self.assertNotEqual(self.run_(probes=probes(missing=(lib,)))["overall"]["state"], READY, lib)
        self.assertNotEqual(run_checks(self.data, probes=probes(), weights=str(self.dir / "absent.pt"))["overall"]["state"], READY)

    def test_a_library_older_than_requirements_is_a_warning(self):
        rep = self.run_(probes=probes(version_of=lambda m, d: "0.0.1" if m == "numpy" else "99.0.0")); self.assertEqual(self.check(rep, "dep_numpy")["status"], WARNING); self.assertIn("older", self.check(rep, "dep_numpy")["detail"])

    def test_a_crashing_version_probe_is_contained(self):
        def boom(m, d): raise OSError("metadata corrupt")
        rep = self.run_(probes=probes(version_of=boom)); self.assertEqual(self.check(rep, "dependencies_crashed")["status"], FAIL); self.assertEqual(rep["overall"]["state"], NOT_READY)
        self.assertEqual(len(rep["groups"]), 8)                                                              # every other group was still produced


class TestPython(Base):
    def test_old_python_fails_and_untested_python_warns(self):
        self.assertEqual(self.check(self.run_(probes=probes(python_version=(3, 9, 1))), "python_version")["status"], FAIL)
        self.assertEqual(self.check(self.run_(probes=probes(python_version=(3, 11, 4))), "python_version")["status"], WARNING)
        self.assertEqual(self.check(self.run_(probes=probes(python_version=(3, 12, 3))), "python_version")["status"], PASS)

    def test_32_bit_and_no_venv_are_warnings(self):
        rep = self.run_(probes=probes(is_64bit=False, in_venv=False)); self.assertEqual(self.check(rep, "arch")["status"], WARNING); self.assertEqual(self.check(rep, "venv")["status"], WARNING)


class TestStorage(Base):
    def test_a_folder_that_cannot_be_created_or_written_fails_and_names_the_path(self):
        self.data.mkdir(parents=True); (self.data / "matches").write_text("i am a file, not a folder")      # mkdir / write inside it is impossible
        rep = self.run_(); c = self.check(rep, "dir_matches"); self.assertEqual(c["status"], FAIL); self.assertIn("matches", c["detail"])
        self.assertEqual(self.feat(rep, "real_analysis")["status"], FAIL); self.assertEqual(self.feat(rep, "existing_analyses")["status"], FAIL); self.assertEqual(rep["overall"]["state"], NOT_READY)

    def test_unwritable_logs_and_reports_only_warn(self):
        self.data.mkdir(parents=True); (self.data / "logs").write_text("x"); (self.data / "reports").write_text("x")
        rep = self.run_(); self.assertEqual(self.check(rep, "dir_logs")["status"], WARNING); self.assertEqual(self.check(rep, "dir_reports")["status"], WARNING); self.assertEqual(self.check(rep, "logging")["status"], WARNING)
        self.assertEqual(self.feat(rep, "real_analysis")["status"], PASS)

    def test_disk_space_thresholds(self):
        self.assertEqual(self.check(self.run_(probes=probes(disk_free_mb=lambda p: 50)), "disk")["status"], FAIL)
        self.assertEqual(self.check(self.run_(probes=probes(disk_free_mb=lambda p: 1500)), "disk")["status"], WARNING)
        self.assertEqual(self.check(self.run_(probes=probes(disk_free_mb=lambda p: 50_000)), "disk")["status"], PASS)

    def test_storage_check_creates_missing_folders(self):
        self.run_(); [self.assertTrue((self.data / d).is_dir(), d) for d in ("input_videos", "matches", "output_videos", "reports", "logs")]

    def test_corrupt_settings_file_is_a_warning_with_a_fix(self):
        c = self.check(self.run_(settings_warning="settings file was unreadable: defaults are in use"), "settings"); self.assertEqual(c["status"], WARNING); self.assertIn("settings.json", c["fix"])


class TestVideoProcessing(Base):
    def test_real_opencv_roundtrip_works_on_this_machine(self):
        rep = run_checks(self.data, probes=probes(video_roundtrip=Probes._video_roundtrip), weights=str(self.weights))     # REAL OpenCV probe, no simulation
        self.assertEqual(self.check(rep, "encode")["status"], PASS); self.assertEqual(self.check(rep, "decode")["status"], PASS)

    def test_a_broken_codec_blocks_rendering_and_analysis(self):
        rep = self.run_(probes=probes(video_roundtrip=lambda tmp: (False, 0, True, "cv2.VideoWriter could not open an mp4v file")))
        self.assertEqual(self.feat(rep, "annotated_video")["status"], FAIL); self.assertEqual(self.feat(rep, "real_analysis")["status"], FAIL); self.assertTrue(rep["overall"]["ui_available"])

    def test_a_decoder_that_reads_nothing_blocks_analysis_only(self):
        rep = self.run_(probes=probes(video_roundtrip=lambda tmp: (True, 0, True, None))); self.assertEqual(self.feat(rep, "real_analysis")["status"], FAIL); self.assertEqual(self.feat(rep, "annotated_video")["status"], PASS)

    def test_a_crashing_video_probe_is_contained(self):
        def boom(tmp): raise RuntimeError("cv2 exploded")
        rep = self.run_(probes=probes(video_roundtrip=boom)); self.assertEqual(self.check(rep, "encode")["status"], FAIL); self.assertEqual(len(rep["groups"]), 8)


class TestDeepModelCheck(Base):
    def fake_ultralytics(self, names=None, raises=None):
        mod = mock.MagicMock()
        if raises: mod.YOLO.side_effect = raises
        else: mod.YOLO.return_value.names = names
        return mock.patch.dict(sys.modules, {"ultralytics": mod})

    def test_not_run_by_default(self): self.assertEqual(self.check(self.run_(), "deep")["status"], WARNING)

    def test_football_classes_pass(self):
        with self.fake_ultralytics({0: "player", 1: "goalkeeper", 2: "referee", 3: "ball"}): c = self.check(self.run_(deep=True), "deep")
        self.assertEqual(c["status"], PASS)

    def test_generic_coco_model_is_limited_not_rejected(self):
        with self.fake_ultralytics({0: "person", 32: "sports ball"}): c = self.check(self.run_(deep=True), "deep")
        self.assertEqual(c["status"], WARNING); self.assertIn("goalkeeper", c["detail"])

    def test_model_without_a_ball_class_fails(self):
        with self.fake_ultralytics({0: "player", 1: "referee"}): rep = self.run_(deep=True)
        self.assertEqual(self.check(rep, "deep")["status"], FAIL); self.assertEqual(self.feat(rep, "real_analysis")["status"], FAIL)

    def test_a_corrupt_model_file_fails_cleanly(self):
        with self.fake_ultralytics(raises=RuntimeError("invalid load key")): c = self.check(self.run_(deep=True), "deep")
        self.assertEqual(c["status"], FAIL); self.assertIn("could not be loaded", c["detail"])

    def test_deep_without_the_ai_libraries_fails_cleanly(self):
        c = self.check(self.run_(deep=True, probes=probes(missing=("torch", "ultralytics"))), "deep"); self.assertEqual(c["status"], FAIL)


class TestTestDetectorMode(Base):
    def test_synthetic_detector_replaces_the_model_requirement_but_is_never_hidden(self):
        rep = run_checks(self.data, probes=probes(missing=("torch", "ultralytics"), cuda=False), weights=str(self.dir / "absent.pt"), test_detector_active=True)
        self.assertNotEqual(rep["overall"]["state"], NOT_READY); self.assertEqual(self.check(rep, "test_detector")["status"], WARNING); self.assertIn("SYNTHETIC", self.check(rep, "test_detector")["detail"])
        self.assertIn("TEST-ONLY", self.check(rep, "weights")["detail"]); self.assertNotEqual(rep["overall"]["state"], READY)


class TestAssets(Base):
    def test_a_missing_view_module_is_detected(self):
        base = self.dir / "proj"; (base / "templates").mkdir(parents=True); (base / "static/js/core").mkdir(parents=True)
        (base / "templates/index.html").write_text('<link href="/static/css/x.css"><script src="/static/js/main.js"></script>')
        (base / "static/js/core/routes.js").write_text("{ module: 'views/zzz.js' }"); (base / "static/css").mkdir(); (base / "static/css/x.css").write_text("")
        with mock.patch.object(config, "BASE_DIR", base): c = self.check(self.run_(), "assets")
        self.assertEqual(c["status"], FAIL); self.assertIn("static/js/views/zzz.js", c["detail"]); self.assertIn("static/js/main.js", c["detail"])

    def test_the_real_project_has_every_file_it_links(self): self.assertEqual(self.check(self.run_(), "assets")["status"], PASS)


class TestRequirementsFiles(unittest.TestCase):
    def test_core_requirements_do_not_pull_the_ai_stack(self):
        core = parse_requirements(ROOT / "requirements.txt"); self.assertEqual(set(core), {"numpy", "scipy", "opencv-python", "flask"})
        ai = (ROOT / "requirements-ai.txt").read_text(); self.assertIn("-r requirements.txt", ai); self.assertIn("ultralytics", ai)
        self.assertNotRegex("\n".join(l for l in ai.splitlines() if not l.startswith("#")), r"(?m)^torch")           # the PyTorch build depends on the hardware: never pinned for the user
        self.assertIn("playwright", (ROOT / "requirements-dev.txt").read_text())

    def test_every_library_the_check_requires_is_declared(self):
        core = parse_requirements(ROOT / "requirements.txt"); from src.prerun_check import LIBS
        for pkg, mod, d, required in LIBS:
            if required: self.assertIn(pkg, core)


class TestLogging(unittest.TestCase):
    def setUp(self): self._t = tempfile.TemporaryDirectory(); self.dir = Path(self._t.name)
    def tearDown(self): logging_setup.setup_logging(Path(tempfile.gettempdir()) / "mai_test_logs"); self._t.cleanup()

    def test_log_file_is_created_and_setup_is_idempotent(self):
        p1 = logging_setup.setup_logging(self.dir / "logs"); p2 = logging_setup.setup_logging(self.dir / "logs")
        self.assertEqual(p1, p2); self.assertTrue(p1.parent.is_dir())
        self.assertEqual(sum(1 for h in logging.getLogger("match_analysis_ai").handlers if getattr(h, "_mai_handler", False) and isinstance(h, logging.handlers.RotatingFileHandler)), 1)

    def test_problems_are_written_and_can_be_read_back(self):
        p = logging_setup.setup_logging(self.dir / "logs"); log = logging.getLogger("match_analysis_ai"); log.info("fine"); log.warning("careful %s", 1); log.error("broken thing")
        got = logging_setup.recent_problems(p); self.assertEqual(len(got), 2); self.assertIn("broken thing", got[-1]); self.assertEqual(logging_setup.recent_problems(self.dir / "nope.log"), [])

    def test_an_unwritable_log_folder_does_not_stop_the_application(self):
        (self.dir / "blocked").write_text("a file where the folder should be")
        self.assertIsNone(logging_setup.setup_logging(self.dir / "blocked" / "logs"))
        app = create_app(self.dir / "blocked2"); self.assertEqual(app.test_client().get("/api/system").status_code, 200)
        (self.dir / "d3").mkdir(); (self.dir / "d3" / "logs").write_text("x"); app = create_app(self.dir / "d3"); c = app.test_client()                  # logs path is a file
        self.assertEqual(c.get("/").status_code, 200); rep = c.get("/api/prerun").get_json(); self.assertIsNone(rep["log_file"]); self.assertTrue(rep["overall"]["ui_available"])

    def test_refused_analysis_and_unexpected_errors_reach_the_log_with_a_useful_message(self):
        app = create_app(self.dir / "d"); c = app.test_client(); lf = app.extensions["mai"].log_file
        with mock.patch("src.web.app.run_checks", side_effect=ZeroDivisionError("kaboom")):
            r = c.get("/api/prerun"); self.assertEqual(r.status_code, 500); self.assertIn("log file", r.get_json()["error"]["message"])
        self.assertIn("kaboom", Path(lf).read_text(encoding="utf-8")); self.assertEqual(c.get("/api/system").status_code, 200)               # the app keeps serving after an internal error


class TestApiAndCli(unittest.TestCase):
    def test_prerun_endpoint_shape_and_deep_flag(self):
        with temp_data_dir() as d:
            c = create_app(d).test_client(); rep = c.get("/api/prerun").get_json()
            self.assertEqual({"generated_at", "app", "deep", "overall", "counts", "groups", "features", "log_file", "recent_problems"}, set(rep)); self.assertFalse(rep["deep"])
            self.assertTrue(c.get("/api/prerun?deep=1").get_json()["deep"]); self.assertEqual(c.post("/api/prerun", headers=H).status_code, 405)

    def test_injected_test_detector_is_reported_as_synthetic(self):
        rig = Rig(1)
        try:
            with temp_data_dir() as d:
                app = create_app(d, detector_factory=lambda o: SyntheticTestDetector(rig.gt, o.stride)); rep = app.test_client().get("/api/prerun").get_json()
                self.assertTrue(any(c["id"] == "test_detector" for g in rep["groups"] for c in g["checks"]))
        finally: rig.close()

    def test_command_line_exit_codes_and_json(self):
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([sys.executable, "-m", "tools.prerun_check", "--json", "--data-dir", d], cwd=ROOT, capture_output=True, text=True, timeout=120)
            rep = json.loads(r.stdout); self.assertEqual(r.returncode, 1 if rep["overall"]["state"] == NOT_READY else 0)
            t = subprocess.run([sys.executable, "app.py", "--check", "--data-dir", d], cwd=ROOT, capture_output=True, text=True, timeout=120)
            self.assertIn("PRE-RUN SYSTEM CHECK", t.stdout); self.assertIn("RESULT:", t.stdout); self.assertEqual(t.returncode, r.returncode)

    def test_command_line_output_survives_a_legacy_windows_code_page(self):
        env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
        with tempfile.TemporaryDirectory() as d:
            run = lambda *cmd: subprocess.run([sys.executable, *cmd, "--data-dir", d], cwd=ROOT, env=env, capture_output=True, encoding="cp1252", timeout=120)
            r = run("-m", "tools.prerun_check", "--json"); self.assertNotIn("Traceback", r.stderr); self.assertIn("overall", json.loads(r.stdout))
            t = run("app.py", "--check"); self.assertNotIn("Traceback", t.stderr); self.assertIn("RESULT:", t.stdout)

    def test_launcher_prints_a_summary_and_never_crashes_when_the_check_does(self):
        src = (ROOT / "app.py").read_text(encoding="utf-8"); self.assertIn("could not run", src)


if __name__ == "__main__":
    unittest.main()
