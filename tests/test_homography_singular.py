"""Regression: a singular leave-one-out fold must reject the calibration instead of raising LinAlgError."""
import unittest
from unittest import mock

import cv2
import numpy as np

from src import homography as hg
from src.pitch_model import PitchModel

SHAPE = (720, 1280)

# Recorded noisy observations that raised "LinAlgError: Singular matrix" before the fix
# (found on Linux with OpenCV 5.0.0; another OpenCV/BLAS build may not hit the exact singularity).
RECORDED = [("L_PA_IN_TOP", 177.0, 272.0, 0.9), ("L_PA_IN_BOT", -1.0, 554.0, 0.9), ("L_PARC_TOP", 123.0, 345.0, 0.9),
            ("L_PARC_BOT", 65.0, 450.0, 0.9), ("L_PEN_SPOT", 14.0, 402.0, 0.9), ("L_GA_IN_TOP", -23.0, 334.0, 0.9)]

NAMES = ("HALF_TOP", "CC_TOP", "CC_BOT", "L_PARC_TOP", "L_PARC_BOT", "L_PA_IN_TOP", "R_PARC_TOP")


def clean_observations():
    H = cv2.getPerspectiveTransform(np.float32([[20, 0], [85, 0], [95, 68], [10, 68]]),
                                    np.float32([[250, 200], [1030, 200], [1500, 720], [-220, 720]]))
    cat = PitchModel().landmarks()
    return [(n, *hg.apply_h(H, [cat[n]])[0][0], 0.9) for n in NAMES]


def singular_folds():
    """Make every leave-one-out fit return a singular matrix (platform independent)."""
    real = cv2.findHomography

    def fake(src, dst, method=0, *args, **kwargs):
        if method == 0 and len(src) == len(NAMES) - 1:
            return np.zeros((3, 3)), None
        return real(src, dst, method, *args, **kwargs)

    return mock.patch.object(hg.cv2, "findHomography", side_effect=fake)


class SingularLeaveOneOut(unittest.TestCase):
    def assertRejected(self, result):
        self.assertEqual(result.status, hg.UNCALIBRATED)
        self.assertIsNone(result.H)
        self.assertIsNone(result.loo_rmse_m)
        self.assertEqual(result.confidence, 0.0)
        self.assertFalse(result.allows_metric)
        self.assertFalse(result.usable)

    def test_recorded_input_does_not_raise_or_allow_metrics(self):
        self.assertFalse(hg.calibrate(RECORDED, SHAPE).allows_metric)

    def test_singular_fold_rejects_calibration(self):
        with singular_folds():
            result = hg.calibrate(clean_observations(), SHAPE)
        self.assertRejected(result)
        self.assertTrue(any("singular" in r for r in result.reasons))

    def test_same_input_without_singularity_is_still_calibrated(self):
        self.assertEqual(hg.calibrate(clean_observations(), SHAPE).status, hg.CALIBRATED)

    def test_previous_calibration_is_kept(self):
        calibrator = hg.PitchCalibrator()
        calibrator.set_anchor(clean_observations(), SHAPE)
        before = calibrator.state
        with singular_folds():
            self.assertRejected(calibrator.set_anchor(clean_observations(), SHAPE))
        self.assertIs(calibrator.state, before)


if __name__ == "__main__":
    unittest.main()
