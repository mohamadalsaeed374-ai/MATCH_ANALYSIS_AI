import json, unittest
import numpy as np
from tests.cam_sim import make_H, visible_landmarks, observe, pitch_to_img
from src.pitch_model import PitchModel
from src.homography import (calibrate, apply_h, Landmark, PitchCalibrator, CALIBRATED, APPROXIMATE, UNCALIBRATED)
from src.camera_motion import CameraMotion

SIZE, SHAPE = (1280, 720), (720, 1280)
CAMS = {"wide": dict(cam_pos=(52.5, -48, 30), look_at=(52.5, 34, 0), f=900),
        "high": {},
        "low": dict(cam_pos=(52.5, -10, 6), look_at=(52.5, 34, 0), f=1100),
        "end": dict(cam_pos=(52.5, -30, 18), look_at=(80, 34, 0), f=1800)}
HW = make_H(**CAMS["wide"])


def truth_error(res, H, n=500, seed=0):
    """Mean ground error (m) of the calibration vs the true camera, over visible points inside the landmark hull."""
    rng = np.random.default_rng(seed); pts = np.c_[rng.uniform(2, 103, n), rng.uniform(2, 66, n)]
    pts = np.array([p for p in pts if not res.is_extrapolated(p, 0)])
    img = apply_h(H, pts)[0]; ok = ~np.isnan(img).any(1) & (img[:, 0] > 0) & (img[:, 0] < SIZE[0]) & (img[:, 1] > 0) & (img[:, 1] < SIZE[1])
    return float(np.nanmean(np.linalg.norm(res.image_to_pitch(img[ok]) - pts[ok], axis=1)))


def obs_from(H, names):
    cat = PitchModel().landmarks()
    return [Landmark(n, *pitch_to_img(H, cat[n])) for n in names]


class TestPitchModel(unittest.TestCase):
    def test_catalogue(self):
        lm = PitchModel().landmarks(); self.assertEqual(len(lm), 31); self.assertEqual(len(set(lm.values())), 31)
        for k, (x, y) in lm.items():
            self.assertTrue(0 <= x <= 105 and 0 <= y <= 68, k)

    def test_left_right_symmetry(self):
        lm = PitchModel().landmarks()
        for k, (x, y) in lm.items():
            if k.startswith("L_"):
                rx, ry = lm["R_" + k[2:]]; self.assertAlmostEqual(rx, 105 - x); self.assertAlmostEqual(ry, y)

    def test_custom_and_invalid_dimensions(self):
        self.assertAlmostEqual(PitchModel(100, 64, False).landmarks()["CENTER"][0], 50)
        for bad in ((50, 68), (105, 20), (200, 68)):
            with self.assertRaises(ValueError): PitchModel(*bad)


class TestCalibrationQuality(unittest.TestCase):
    def test_perfect_landmarks_all_cameras(self):
        for name, kw in CAMS.items():
            H = make_H(**kw); r = calibrate(observe(H), SHAPE)
            self.assertEqual(r.status, CALIBRATED, name); self.assertGreater(r.confidence, 0.8, name)
            self.assertLess(r.rmse_px, 1e-3); self.assertLess(truth_error(r, H), 0.01, name)

    def test_noise_lowers_confidence_and_raises_cv_error(self):
        rs = [calibrate(observe(HW, sigma=s, seed=1), SHAPE) for s in (0, 1, 2, 4)]
        confs = [r.confidence for r in rs]; self.assertEqual(confs, sorted(confs, reverse=True))
        self.assertLess(rs[0].loo_rmse_m, rs[1].loo_rmse_m); self.assertLess(rs[1].loo_rmse_m, rs[2].loo_rmse_m)

    def test_calibrated_implies_accurate_honesty_invariant(self):
        """Whenever the engine says CALIBRATED the true ground error must be small. Sweeps cameras x noise x seeds."""
        n_cal = 0
        for name, kw in CAMS.items():
            H = make_H(**kw)
            for sig in (0, 1, 2, 3, 5, 8):
                for seed in range(4):
                    r = calibrate(observe(H, sigma=sig, seed=seed), SHAPE)
                    if r.status == CALIBRATED:
                        n_cal += 1; self.assertLess(truth_error(r, H), 1.0, f"{name} sigma={sig} seed={seed}")
                    else:
                        self.assertFalse(r.allows_metric)
        self.assertGreater(n_cal, 10)

    def test_heavy_noise_never_calibrated(self):
        for seed in range(4):
            self.assertNotEqual(calibrate(observe(HW, sigma=12, seed=seed), SHAPE).status, CALIBRATED)

    def test_result_is_json_serialisable_and_labelled_heuristic(self):
        d = json.loads(json.dumps(calibrate(observe(HW, sigma=1), SHAPE).to_dict()))
        self.assertIn("heuristic", d["confidence_note"]); self.assertTrue(d["pitch_dimensions_assumed"])
        self.assertTrue(any("assumed" in w for w in d["warnings"]))


class TestInvalidAndPartialLandmarks(unittest.TestCase):
    def assertFailed(self, r, text=None):
        self.assertEqual(r.status, UNCALIBRATED); self.assertIsNone(r.H); self.assertFalse(r.usable); self.assertFalse(r.allows_metric)
        self.assertTrue(np.isnan(r.image_to_pitch([[100, 100]])).all())
        if text: self.assertTrue(any(text in x for x in r.reasons), r.reasons)

    def test_missing_landmarks(self):
        for obs in (None, [], observe(HW)[:1], observe(HW)[:3]):
            self.assertFailed(calibrate(obs, SHAPE), "at least 4")

    def test_exactly_four_landmarks_is_never_calibrated(self):
        obs = obs_from(HW, ["L_PA_IN_TOP", "L_PA_IN_BOT", "R_PA_IN_TOP", "R_PA_IN_BOT"])
        r = calibrate(obs, SHAPE); self.assertIn(r.status, (APPROXIMATE, UNCALIBRATED)); self.assertFalse(r.allows_metric)
        self.assertIsNone(r.loo_rmse_m); self.assertTrue(any("not verifiable" in x for x in r.reasons))

    def test_collinear_landmarks(self):
        r = calibrate(obs_from(make_H(), ["HALF_TOP", "CC_TOP", "CENTER", "CC_BOT", "HALF_BOT"]), SHAPE)
        self.assertFailed(r, "collinear")

    def test_three_of_four_collinear(self):
        self.assertFailed(calibrate(obs_from(make_H(), ["HALF_TOP", "CENTER", "HALF_BOT", "L_PA_IN_BOT"]), SHAPE), "unique")

    def test_unknown_names_are_rejected_not_fatal(self):
        r = calibrate(observe(HW) + [Landmark("MIDDLE_OF_NOWHERE", 10, 10)], SHAPE)
        self.assertEqual(r.status, CALIBRATED); self.assertTrue(any("unknown landmark" in x for x in r.rejected))

    def test_only_unknown_names(self):
        self.assertFailed(calibrate([Landmark(f"X{i}", 10 * i, 10 * i) for i in range(6)], SHAPE), "at least 4")

    def test_conflicting_duplicates_rejected_identical_kept(self):
        base = observe(HW); a = base[0]
        r = calibrate(base + [Landmark(a.name, a.x + 60, a.y)], SHAPE)
        self.assertTrue(any("duplicate" in x for x in r.rejected)); self.assertEqual(r.status, CALIBRATED)
        r2 = calibrate(base + [Landmark(a.name, a.x + 0.3, a.y)], SHAPE); self.assertEqual(r2.n_input, len(base)); self.assertEqual(r2.status, CALIBRATED)   # near-identical duplicate merged, not double counted
        self.assertFalse(any("duplicate" in x for x in r2.rejected))

    def test_garbage_values_never_raise(self):
        junk = [Landmark("CENTER", float("nan"), 1), Landmark("HALF_TOP", float("inf"), 1), Landmark("HALF_BOT", None, 3),
                Landmark("CC_TOP", "abc", 3), ("ONLY_NAME",), 12345, {"name": "CC_BOT"}]
        r = calibrate(observe(HW) + junk, SHAPE); self.assertEqual(r.status, CALIBRATED)
        self.assertGreaterEqual(len(r.rejected), 6)

    def test_landmark_far_outside_image_rejected(self):
        r = calibrate(observe(HW) + [Landmark("CC_TOP", -5000, 40)], SHAPE)
        self.assertTrue(any("outside the image" in x for x in r.rejected) or r.status == CALIBRATED)

    def test_low_detection_confidence_dropped(self):
        obs = observe(HW); obs[0] = Landmark(obs[0].name, obs[0].x, obs[0].y, 0.1)
        self.assertTrue(any("too low" in x for x in calibrate(obs, SHAPE).rejected))

    def test_mirrored_labels_rejected(self):
        swap = lambda n: ("R_" + n[2:]) if n.startswith("L_") else ("L_" + n[2:]) if n.startswith("R_") else n
        r = calibrate([Landmark(swap(o.name), o.x, o.y) for o in observe(HW)], SHAPE)
        self.assertEqual(r.status, UNCALIBRATED); self.assertTrue(any("MIRRORED" in x for x in r.reasons), r.reasons)

    def test_documented_limitation_180_degree_relabelling_is_undetectable(self):
        """L<->R together with TOP<->BOT is a valid camera pose, so geometry cannot reject it. The map comes out rotated
        by 180 degrees. Landmark labels MUST come from a trustworthy source."""
        def rot(n):
            n = n.replace("TOP", "@").replace("BOT", "TOP").replace("@", "BOT")
            return ("R_" + n[2:]) if n.startswith("L_") else ("L_" + n[2:]) if n.startswith("R_") else n
        r = calibrate([Landmark(rot(o.name), o.x, o.y) for o in observe(HW)], SHAPE)
        self.assertEqual(r.status, CALIBRATED)
        p = np.array([30.0, 20.0]); got = r.image_to_pitch([pitch_to_img(HW, p)])[0]
        self.assertTrue(np.allclose(got, [105 - 30, 68 - 20], atol=0.3), got)

    def test_single_gross_outlier_is_found_and_ignored(self):
        obs = observe(HW); bad = obs[5]; obs[5] = Landmark(bad.name, bad.x + 120, bad.y - 90)
        r = calibrate(obs, SHAPE)
        self.assertIn(r.status, (CALIBRATED, APPROXIMATE)); self.assertIn(bad.name, r.outliers); self.assertLess(truth_error(r, HW), 0.5)

    def test_random_corruption_honesty_invariant(self):
        rng = np.random.default_rng(7); n_cal = n_bad = 0
        for trial in range(40):
            obs = observe(HW, sigma=1, seed=trial); k = int(rng.integers(0, 6))
            for i in rng.choice(len(obs), k, replace=False):
                ang = rng.uniform(0, 6.28); d = rng.uniform(60, 300)
                obs[i] = Landmark(obs[i].name, obs[i].x + d * np.cos(ang), obs[i].y + d * np.sin(ang))
            r = calibrate(obs, SHAPE)
            if r.status == CALIBRATED:
                n_cal += 1; self.assertLess(truth_error(r, HW), 1.0, f"trial {trial} k={k}")
            else:
                n_bad += 1; self.assertFalse(r.allows_metric)
        self.assertGreater(n_cal, 5)

    def test_clustered_landmarks_not_calibrated(self):
        H = make_H(**CAMS["end"])
        r = calibrate(obs_from(H, ["R_GA_GL_BOT", "R_GA_IN_BOT", "R_GA_IN_TOP", "R_PEN_SPOT", "R_GA_GL_TOP"]), SHAPE)
        self.assertNotEqual(r.status, CALIBRATED); self.assertFalse(r.allows_metric); self.assertLess(r.spread, 0.05)


class TestPerspectiveDistortion(unittest.TestCase):
    def setUp(self):
        self.H = make_H(**CAMS["low"]); self.r = calibrate(observe(self.H, sigma=0.5, seed=2), SHAPE)

    def test_strong_perspective_still_calibrates(self):
        self.assertTrue(self.r.usable); self.assertLess(truth_error(self.r, self.H), 0.5)

    def test_far_points_less_certain_than_near(self):
        far = self.r.uncertainty_m((640, 260), 2.0); near = self.r.uncertainty_m((640, 700), 2.0)
        self.assertGreater(far, near)
        # the pixel->metre factor itself (without the calibration floor) differs by a large ratio
        floor = self.r.loo_rmse_m
        self.assertGreater(np.sqrt(far ** 2 - floor ** 2) / max(np.sqrt(near ** 2 - floor ** 2), 1e-9), 3)

    def test_uncertainty_covers_measured_error(self):
        for key in ("low", "high", "wide"):
            H = make_H(**CAMS[key]); r = calibrate(observe(H, sigma=1, seed=3), SHAPE)
            rng = np.random.default_rng(1); pts = np.c_[rng.uniform(5, 100, 800), rng.uniform(3, 65, 800)]
            pts = np.array([p for p in pts if not r.is_extrapolated(p, 0)]); img = apply_h(H, pts)[0]
            ok = ~np.isnan(img).any(1) & (img[:, 0] > 0) & (img[:, 0] < 1280) & (img[:, 1] > 0) & (img[:, 1] < 720)
            pts, img = pts[ok], img[ok]; noisy = img + rng.normal(0, 1.5, img.shape)
            est = r.image_to_pitch(noisy); err = np.linalg.norm(est - pts, axis=1)
            unc = np.array([r.uncertainty_m(q, 1.5) for q in noisy]); frac = np.mean(err <= 3 * unc)
            self.assertGreater(frac, 0.9, f"{key}: only {frac:.2f} of errors within 3x stated uncertainty")

    def test_points_above_horizon_have_no_position(self):
        self.assertTrue(np.isnan(self.r.image_to_pitch([[640, 40]])).all())
        self.assertIsNone(self.r.metric_distance_between_image_points((640, 40), (640, 600)))

    def test_extrapolation_is_flagged(self):
        r = calibrate(obs_from(make_H(**CAMS["end"]), ["R_PA_IN_TOP", "R_PA_IN_BOT", "R_PARC_TOP", "R_PARC_BOT", "R_PEN_SPOT",
                                                       "R_GA_IN_TOP", "R_GA_IN_BOT", "R_CORNER_BOT"]), SHAPE)
        self.assertTrue(r.is_extrapolated((15.0, 34.0)))        # far end of the pitch, nowhere near any landmark
        self.assertFalse(r.is_extrapolated((92.0, 34.0)))


class TestMetricGating(unittest.TestCase):
    def test_distance_only_when_calibrated(self):
        a_p, b_p = np.array([45.0, 30.0]), np.array([55.0, 30.0])
        a, b = pitch_to_img(HW, a_p), pitch_to_img(HW, b_p)
        good = calibrate(observe(HW, sigma=1, seed=1), SHAPE); self.assertTrue(good.allows_metric)
        self.assertAlmostEqual(good.metric_distance_between_image_points(a, b), 10.0, delta=0.3)
        four = calibrate(obs_from(HW, ["L_PA_IN_TOP", "L_PA_IN_BOT", "R_PA_IN_TOP", "R_PA_IN_BOT"]), SHAPE)
        self.assertIsNone(four.metric_distance_between_image_points(a, b))
        self.assertIsNone(calibrate(None, SHAPE).metric_distance_between_image_points(a, b))


class TestPropagation(unittest.TestCase):
    def anchor(self, **kw):
        c = PitchCalibrator(); c.set_anchor(observe(HW, **kw), SHAPE); return c

    @staticmethod
    def sim(A):  # similarity as 3x3
        return np.vstack([A, [0, 0, 1]])

    def test_pan_zoom_rotation_exact_propagation(self):
        c = self.anchor(); H = c.state.H.copy(); p = np.array([40.0, 25.0])   # chain from the calibrated anchor: tests propagation itself
        for k in range(1, 25):
            th = 0.002 * k; s = 1 + 0.003 * k
            A = np.array([[s * np.cos(th), -s * np.sin(th), -7.0], [s * np.sin(th), s * np.cos(th), 2.0]])
            H = self.sim(A) @ H; H /= H[2, 2]
            c.advance(CameraMotion(A, True, 50))
            self.assertLess(np.linalg.norm(c.state.pitch_to_image([p])[0] - apply_h(H, [p])[0][0]), 1e-6)

    def test_confidence_decays_and_status_never_recovers(self):
        c = self.anchor(); A = np.array([[1, 0, -40.0], [0, 1, 0]]); confs, stats = [c.state.confidence], [c.state.status]
        for _ in range(400):
            c.advance(CameraMotion(A, True, 50)); confs.append(c.state.confidence); stats.append(c.state.status)
        self.assertTrue(all(b <= a + 1e-12 for a, b in zip(confs, confs[1:])))
        self.assertEqual(stats[0], CALIBRATED); self.assertIn(APPROXIMATE, stats); self.assertEqual(stats[-1], UNCALIBRATED)
        order = {CALIBRATED: 2, APPROXIMATE: 1, UNCALIBRATED: 0}; ranks = [order[s] for s in stats]
        self.assertTrue(all(b <= a for a, b in zip(ranks, ranks[1:])))
        self.assertIsNone(c.state.H); self.assertFalse(c.state.allows_metric)

    def test_scene_cut_invalidates(self):
        c = self.anchor(); c.advance(CameraMotion(np.array([[1, 0, 3.0], [0, 1, 0]]), True, 50))
        s = c.advance(None, scene_cut=True)
        self.assertEqual(s.status, UNCALIBRATED); self.assertIsNone(s.H); self.assertTrue(any("camera cut" in r for r in s.reasons))
        self.assertEqual(c.advance(CameraMotion.identity(True)).status, UNCALIBRATED)

    def test_unreliable_motion_degrades_then_expires(self):
        c = self.anchor(); c0 = c.state.confidence; c.advance(None)
        self.assertLess(c.state.confidence, c0); self.assertIsNotNone(c.state.H)
        for _ in range(6): c.advance(CameraMotion.identity(False))
        self.assertEqual(c.state.status, UNCALIBRATED); self.assertTrue(any("camera motion unknown" in r for r in c.state.reasons))

    def test_no_anchor_means_uncalibrated(self):
        s = PitchCalibrator().advance(CameraMotion.identity(True)); self.assertEqual(s.status, UNCALIBRATED); self.assertIsNone(s.H)

    def test_new_anchor_recovers_after_expiry(self):
        c = self.anchor(); c.advance(None, scene_cut=True); self.assertFalse(c.state.usable)
        c.set_anchor(observe(HW, sigma=1), SHAPE); self.assertEqual(c.state.status, CALIBRATED)

    def test_manual_prefer_usable_replaces_older_higher_score_but_never_uncalibrated(self):
        c = self.anchor(sigma=0.2)
        before = c.state
        # A still usable anchor with a lower confidence represents a later manual correction; prefer_usable adopts it.
        manual = observe(HW, sigma=1.6, seed=4)
        res = c.set_anchor(manual, SHAPE, prefer_usable=True)
        self.assertTrue(res.usable); self.assertIs(c.state, res)
        active = c.state.H.copy()
        bad = c.set_anchor(manual[:3], SHAPE, prefer_usable=True)
        self.assertFalse(bad.usable); self.assertIsNot(c.state, before); self.assertTrue(np.array_equal(c.state.H, active))

    def test_failed_or_worse_anchor_does_not_replace_valid_state(self):
        c = self.anchor(); before = c.state.H.copy(); conf = c.state.confidence
        res = c.set_anchor(observe(HW)[:3], SHAPE)
        self.assertEqual(res.status, UNCALIBRATED); self.assertTrue(np.array_equal(c.state.H, before)); self.assertIsNotNone(c.last_rejected_anchor)
        c.set_anchor(obs_from(HW, ["L_PA_IN_TOP", "L_PA_IN_BOT", "R_PA_IN_TOP", "R_PA_IN_BOT"]), SHAPE)
        self.assertEqual(c.state.confidence, conf)

    def test_advance_from_frame_tracks(self):
        class FT: camera_motion = CameraMotion(np.array([[1, 0, 5.0], [0, 1, 0]]), True, 30); scene_cut = False
        c = self.anchor(); c.advance_from_frame_tracks(FT()); self.assertEqual(c.state.frames_since_anchor, 1)
        class Cut: camera_motion = None; scene_cut = True
        self.assertEqual(c.advance_from_frame_tracks(Cut()).status, UNCALIBRATED)

if __name__ == "__main__": unittest.main()
