"""Run from the project root:  python -m unittest tests.test_pitch_keypoint_mapping -v
Set PITCH_VALIDATION_DIR to the folder holding per_index.csv and gates.csv to enable the CSV cross-checks."""
import csv, os, unittest
from pathlib import Path

import numpy as np

from src import pitch_keypoint_mapping as m
from src.pitch_model import PitchModel

SHAPE = (720, 1280)
NAN, INF = float("nan"), float("inf")
CSV_DIR = os.environ.get("PITCH_VALIDATION_DIR")


def one(index=0, x=100.0, y=200.0, c=0.9, **kw):
    return m.map_keypoints([(index, x, y, c)], SHAPE, **kw)


def full_output():
    return np.array([[20.0 + 35 * i, 30.0 + 20 * i, 0.9] for i in range(32)])


class Rejects(unittest.TestCase):
    def assertRejected(self, result, reason):
        self.assertEqual(result.observations, [])
        self.assertIn(reason, [r for _, r in result.rejected])


class TestMapping(unittest.TestCase):
    def test_names_exist_and_are_unique(self):
        names = list(m.INDEX_TO_LANDMARK.values())
        self.assertEqual(sorted(m.INDEX_TO_LANDMARK), list(range(30)))
        self.assertEqual(len(set(names)), 30)
        self.assertEqual(set(PitchModel().landmarks()) - set(names), {"CENTER"})

    def test_geometry_matches_index_order(self):
        cat = PitchModel().landmarks()
        xy = [cat[m.landmark_name(i)] for i in range(30)]
        for group, x in ((range(0, 6), 0), ((6, 7), 5.5), ((9, 12), 16.5), (range(13, 17), 52.5),
                         ((17, 20), 88.5), ((22, 23), 99.5), (range(24, 30), 105)):
            for i in group:
                self.assertAlmostEqual(xy[i][0], x, msg=i)
        for group in (range(0, 6), range(13, 17), range(24, 30), (6, 7), (10, 11), (18, 19), (22, 23)):
            ys = [xy[i][1] for i in group]
            self.assertEqual(ys, sorted(ys))
        for left, right in ((8, 21), (9, 17), (10, 18), (0, 24), (1, 25), (6, 22)):
            self.assertAlmostEqual(xy[left][0] + xy[right][0], 105)
            self.assertAlmostEqual(xy[left][1], xy[right][1])

    def test_default_list(self):
        self.assertEqual(m.DEFAULT_INDICES, set(range(30)) - {5, 16, 29})
        self.assertEqual(len(m.DEFAULT_INDICES), 27)


class TestExclusions(Rejects):
    def test_hard_excluded_cannot_be_used_or_enabled(self):
        for i in (5, 29, 30, 31):
            self.assertRejected(one(i), "excluded index")
            with self.assertRaises(ValueError):
                one(i, include_optional=[i])

    def test_16_off_by_default_and_opt_in(self):
        self.assertRejected(one(16), "excluded index")
        self.assertEqual(one(16, include_optional=[16]).observations[0]["name"], "HALF_BOT")

    def test_16_fails_the_rules(self):
        self.assertTrue(any("precision" in r for r in m.reliability_failures(16)))
        self.assertTrue(any("p90" in r for r in m.reliability_failures(16)))

    def test_missing_statistics_fail(self):
        for i in (5, 29):
            self.assertTrue(m.reliability_failures(i))

    def test_unmapped_index_has_no_name(self):
        for i in (30, 31):
            with self.assertRaises(ValueError):
                m.landmark_name(i)


class TestBadInput(Rejects):
    def test_invalid_index(self):
        for bad in (1.5, 2.0, np.float64(3), -1, 32, "1", None, True, np.bool_(True), NAN, INF):
            with self.subTest(bad=bad):
                self.assertRejected(one(bad), "invalid index")
                with self.assertRaises(ValueError):
                    m.landmark_name(bad)

    def test_numpy_integer_index_accepted(self):
        self.assertEqual(len(one(np.int64(1)).observations), 1)

    def test_non_finite_and_non_numeric(self):
        for bad in (NAN, INF, -INF, None, "5", True, 10 ** 400):
            for slot in ("x", "y", "c"):
                with self.subTest(bad=str(bad)[:12], slot=slot):
                    self.assertRejected(one(**{slot: bad}), "non-numeric or non-finite value")

    def test_confidence_range(self):
        for bad in (-0.1, 1.01, 50):
            self.assertRejected(one(c=bad), "confidence outside 0..1")
        self.assertRejected(one(c=0.49), "low confidence")
        self.assertEqual(len(one(c=0.5).observations), 1)

    def test_bad_threshold_raises(self):
        for bad in (NAN, INF, -1, 0, 1.5, None, "0.5"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                one(min_confidence=bad)

    def test_illogical_coordinates(self):
        for x, y in ((-1, 10), (10, -1), (1281, 10), (10, 721)):
            self.assertRejected(one(x=x, y=y), "outside the image")
        self.assertRejected(one(x=0, y=0), "(0, 0) placeholder")

    def test_bad_image_shape(self):
        for bad in (None, (), (720,), (0, 1280), (720, -1), (NAN, 1280), (720, INF)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                m.map_keypoints([], bad)

    def test_malformed_record(self):
        self.assertRejected(m.map_keypoints([(1, 2), 7, None], SHAPE), "malformed record")

    def test_duplicate_index(self):
        r = m.map_keypoints([(1, 10, 10, .9), (1, 500, 500, .9)], SHAPE)
        self.assertRejected(r, "duplicate index")
        self.assertEqual(len(r.rejected), 2)

    def test_collapsed_points(self):
        r = m.map_keypoints([(1, 10, 10, .9), (2, 10.2, 10, .9)], SHAPE)
        self.assertRejected(r, "coincides with another landmark")


class TestModelOutput(unittest.TestCase):
    def test_full_array(self):
        r = m.map_model_output(full_output(), SHAPE)
        self.assertEqual(len(r.observations), 27)
        self.assertEqual(sorted(i for i, _ in r.rejected), [5, 16, 29, 30, 31])

    def test_nan_row_only_drops_that_point(self):
        a = full_output(); a[1, 0] = NAN
        self.assertEqual(len(m.map_model_output(a, SHAPE).observations), 26)

    def test_wrong_shape_or_type(self):
        for bad in (np.zeros((31, 3)), np.zeros((32, 2)), np.zeros((1, 32, 3)), [], None, [[1, 2], [3]],
                    full_output().astype(str), full_output().astype(bool)):
            with self.assertRaises(ValueError):
                m.map_model_output(bad, SHAPE)


@unittest.skipUnless(CSV_DIR, "PITCH_VALIDATION_DIR not set")
class TestAgainstCsv(unittest.TestCase):
    def rows(self, name):
        with open(Path(CSV_DIR) / name, encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def test_embedded_table_matches_per_index(self):
        rows = self.rows("per_index.csv")
        self.assertEqual([int(r["index"]) for r in rows], list(range(32)))
        cols = ("n_conf_near_gt", "precision", "identity_rate", "coverage", "median_err_px", "p90_err_px")
        for r in rows:
            i = int(r["index"])
            self.assertEqual(m.VALIDATION[i], tuple(float(r[c]) if r[c] else None for c in cols), i)
            if i < 30:
                self.assertEqual(m.INDEX_TO_LANDMARK[i], r["expected_landmark"])

    def test_all_gates_pass(self):
        rows = self.rows("gates.csv")
        self.assertEqual(len(rows), 13)
        self.assertEqual({r["result"] for r in rows}, {"PASS"})


if __name__ == "__main__":
    unittest.main()
