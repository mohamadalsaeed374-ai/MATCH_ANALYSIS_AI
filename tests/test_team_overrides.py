import json, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import analysis_runner as R, team_overrides as O
from src.team_assigner import TeamAssigner, UNKNOWN


def feed(a, seed=0):
    rng = np.random.default_rng(seed)
    for t in range(20):
        base = np.array([30., 0, 0]) if t < 10 else np.array([70., 0, -20])
        for _ in range(10):
            a._store(t, base + rng.normal(0, 1, 3))
    for _ in range(10):
        a._store(50, np.array([50., 70, 40]))          # outlier (referee)
        a._store(51, np.array([50., 0, -10]))          # between the teams


def plain(x):
    return json.loads(json.dumps(x, default=lambda v: v.item()))


class Base(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory(); self.addCleanup(d.cleanup); self.d = Path(d.name)
        self.a, self.b = self.d / "a.mp4", self.d / "b.mp4"
        self.a.write_bytes(b"match-a"); self.b.write_bytes(b"match-b")
        self.cfg = self.d / "team_overrides.json"
        self.cfg.write_text(json.dumps({O.video_sha256(self.a): {"min_sep_ratio": 1.4}}))


class Unit(Base):
    def test_default_is_2(self):
        self.assertEqual(TeamAssigner().min_sep_ratio, 2.0)

    def test_only_that_video(self):
        self.assertEqual(O.load(self.a, self.cfg)[0]["min_sep_ratio"], 1.4)
        self.assertEqual(O.load(self.b, self.cfg), ({}, None))

    def test_bad_file_falls_back(self):
        self.cfg.write_text("{broken")
        cfg, warning = O.load(self.a, self.cfg)
        self.assertEqual(cfg, {}); self.assertIsNotNone(warning)

    def test_safeguards_at_1_4(self):
        a = TeamAssigner(min_sep_ratio=1.4); feed(a); a._store(60, np.array([30., 0, 0]))
        self.assertIsNotNone(a.fit())
        self.assertEqual(a.confidence_threshold, 0.7); self.assertEqual(a.outlier_factor, 3.5)
        for t in (50, 51, 60):
            self.assertEqual(a.team_of(t).label, UNKNOWN, t)

    def test_excluded_stays_unknown(self):
        a = TeamAssigner(); feed(a); a.exclude(3, "manual"); a.fit()
        self.assertEqual(a.team_of(3).label, UNKNOWN)
        self.assertEqual(sum(a.model.n_tracks.values()), 21)

    def test_exclusion_needs_all_points_on_one_track(self):
        entry = {"reason": "x", "points": [{"frame": 1, "box": [0, 0, 10, 20]}, {"frame": 2, "box": [0, 0, 10, 20]}]}
        for second, expected in ((7, [7]), (8, [])):
            e = O.TrackExcluder([entry])
            e.observe(1, [NS(track_id=7, box=[0, 0, 10, 20])]); e.observe(2, [NS(track_id=second, box=[0, 0, 10, 20])])
            self.assertEqual(e.apply(TeamAssigner())[0], expected)

    def test_old_options_load_and_new_round_trip(self):
        old = R.AnalysisOptions().to_dict(); del old["min_sep_ratio"]
        with mock.patch.object(R, "PitchModel"):
            self.assertIsNone(R.AnalysisOptions.from_dict(old).min_sep_ratio)
            new = R.AnalysisOptions.from_dict({"min_sep_ratio": 1.4}).to_dict()
            self.assertEqual(R.AnalysisOptions.from_dict(new).min_sep_ratio, 1.4)
            with self.assertRaises(ValueError):
                R.AnalysisOptions.from_dict({"min_sep_ratio": 0.1})


class Review(Base):
    def test_excluded_survive_every_fit_path(self):
        ok = TeamAssigner(); feed(ok)
        rejected = TeamAssigner(min_sep_ratio=1e9); feed(rejected)
        few = TeamAssigner(min_tracks=999); feed(few)
        for a, fitted in ((ok, True), (rejected, False), (few, False)):
            a.exclude(3, "manual"); a.exclude(999, "no samples")
            for _ in range(2):
                self.assertEqual(a.fit() is not None, fitted)
                for t, why in ((3, "manual"), (999, "no samples")):
                    r = a.assignments()[t]
                    self.assertEqual((r.label, r.confidence, r.reason), (UNKNOWN, 0.0, why))

    def test_missing_point_never_excludes(self):
        box = [0, 0, 10, 20]
        entry = {"points": [{"frame": 1, "box": box}, {"frame": 2, "box": box}]}
        for seen in ((), (1,), (2,)):
            e = O.TrackExcluder([entry])
            for f in (1, 2):
                e.observe(f, [NS(track_id=7, box=box)] if f in seen else [])
            done, notes = e.apply(TeamAssigner())
            self.assertEqual((done, len(notes)), ([], 1), seen)

    def test_single_or_duplicate_point_is_rejected(self):
        p = {"frame": 1, "box": [0, 0, 10, 20]}
        for points in ([p], [p, p], []):
            with self.assertRaises(ValueError):
                O.TrackExcluder([{"points": points}])
            self.cfg.write_text(json.dumps({O.video_sha256(self.a): {"min_sep_ratio": 1.4, "exclude": [{"points": points}]}}))
            cfg, warning = O.load(self.a, self.cfg)
            self.assertEqual(cfg, {}); self.assertIsNotNone(warning)

    def test_boolean_ratio_is_rejected(self):
        self.cfg.write_text(json.dumps({O.video_sha256(self.a): {"min_sep_ratio": True}}))
        self.assertEqual(O.load(self.a, self.cfg)[0], {})

    def test_same_size_other_content_gets_nothing(self):
        other = self.d / "copy" ; other.mkdir(); other = other / "a.mp4"; other.write_bytes(b"match-A")
        self.assertEqual(O.load(other, self.cfg), ({}, None))


class Runner(Base):
    """run_analysis with video/detector/tracking/calibration replaced by mocks."""
    def run_once(self, video, out, **opts):
        made = []
        def assigner(**kw):
            a = TeamAssigner(**kw); feed(a); made.append(a); return a
        ft = NS(players=[], goalkeepers=[], referees=[], ball=None, camera_motion=None, scene_cut=False)
        info = NS(fps=25.0, frame_count=1, width=100, height=100, to_dict=lambda: {})
        def frames(*a, **k):
            yield 0, np.zeros((100, 100, 3), np.uint8)
        pipe = mock.Mock(backend="builtin"); pipe.process.return_value = ft
        analyzer = mock.Mock(calibration_frames={}); analyzer.export_state.return_value = {}
        analyzer.process.return_value = None
        reg = mock.Mock(); reg.update.return_value = None; reg.summary.return_value = {}
        rec = {"f": 0}
        with mock.patch.multiple(R, TeamAssigner=assigner, probe=lambda p: info, iter_frames=frames,
                                 TrackingPipeline=lambda *a, **k: pipe, PitchCalibrator=mock.Mock(),
                                 AnchorRegistrar=lambda: reg, TacticalAnalyzer=lambda *a, **k: analyzer,
                                 PitchModel=mock.Mock(return_value=NS(dimensions_assumed=False)),
                                 merge_backward=lambda s, f, a, p: f, build_match_statistics=lambda *a: {},
                                 _record=lambda *a: rec, jsonable=plain), \
             mock.patch.object(R.pickle, "dump"), mock.patch.object(R.pickle, "load", return_value=(0, ft, None)), \
             mock.patch.object(O, "OVERRIDES_PATH", self.cfg):
            det = mock.Mock(kind="yolo", is_synthetic=False, device="cpu", weights_name="w", imgsz=1280,
                            device_warnings=[], model_warnings=[])
            return R.run_analysis(video, self.d / out, R.AnalysisOptions(**opts), det)

    def test_persists_on_reanalysis_without_leaking(self):
        got = [self.run_once(v, f"o{i}")["team_settings"]["min_sep_ratio"] for i, v in enumerate((self.a, self.b, self.a, self.b))]
        self.assertEqual(got, [1.4, 2.0, 1.4, 2.0])

    def test_explicit_option_wins(self):
        s = self.run_once(self.a, "o", min_sep_ratio=1.8)["team_settings"]
        self.assertEqual((s["min_sep_ratio"], s["source"]), (1.8, "option"))


if __name__ == "__main__":
    unittest.main()
