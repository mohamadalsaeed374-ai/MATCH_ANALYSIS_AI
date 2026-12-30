"""Hard-cut detector for broadcast footage (camera switches, replays, close-ups).
Trackers must be reset on a cut: player identity across a cut is NOT preserved or claimed.
Limitation: gradual dissolves/fades are not detected."""
import cv2
import numpy as np


class SceneCutDetector:
    def __init__(self, corr_thresh: float = 0.6, diff_thresh: float = 40.0, soft_corr: float = 0.85):
        self.corr_thresh, self.diff_thresh, self.soft_corr = corr_thresh, diff_thresh, soft_corr
        self.prev_hist = None; self.prev_gray = None
        self.last_corr = 1.0; self.last_diff = 0.0

    def reset(self):
        self.prev_hist = self.prev_gray = None

    def update(self, frame) -> bool:
        s = 160.0 / frame.shape[1] if frame.shape[1] > 160 else 1.0
        small = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1 else frame
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        # Hue/saturation only: a uniform brightness drift must not move pixels across histogram bins.
        hist = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256])
        hist = cv2.GaussianBlur(hist, (3, 3), 0)
        cv2.normalize(hist, hist, 1.0, 0.0, cv2.NORM_L1)
        gray = cv2.GaussianBlur(cv2.resize(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (64, 36)), (5, 5), 0).astype(np.float32)
        cut = False
        if self.prev_hist is not None:
            self.last_corr = float(cv2.compareHist(self.prev_hist, hist, cv2.HISTCMP_CORREL))
            self.last_diff = float(np.abs(gray - self.prev_gray).mean())
            cut = self.last_corr < self.corr_thresh or (self.last_diff > self.diff_thresh and self.last_corr < self.soft_corr)
        self.prev_hist, self.prev_gray = hist, gray
        return cut
