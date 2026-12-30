"""Global camera-motion compensation (pan / zoom / small rotation) via sparse optical flow.
Returns a 2x3 similarity transform mapping previous-frame coords to current-frame coords."""
from dataclasses import dataclass
from typing import Optional, Sequence
import cv2
import numpy as np


@dataclass
class CameraMotion:
    matrix: np.ndarray        # 2x3, prev -> curr, full-resolution pixels
    reliable: bool
    inliers: int = 0

    @staticmethod
    def identity(reliable=False):
        return CameraMotion(np.array([[1, 0, 0], [0, 1, 0]], float), reliable, 0)

    def apply_points(self, pts):
        pts = np.asarray(pts, float).reshape(-1, 2)
        return pts @ self.matrix[:, :2].T + self.matrix[:, 2]

    @property
    def scale(self):
        return float(np.sqrt(abs(np.linalg.det(self.matrix[:, :2]))))


class CameraMotionEstimator:
    def __init__(self, width=320, max_corners=300, min_inliers=15):
        self.width, self.max_corners, self.min_inliers = width, max_corners, min_inliers
        self.prev = None; self.s = 1.0

    def reset(self): self.prev = None

    def estimate(self, frame, exclude_boxes: Optional[Sequence] = ()) -> CameraMotion:
        h, w = frame.shape[:2]
        s = self.width / w if w > self.width else 1.0
        g = cv2.cvtColor(cv2.resize(frame, None, fx=s, fy=s) if s != 1 else frame, cv2.COLOR_BGR2GRAY)
        if self.prev is None or self.prev.shape != g.shape:
            self.prev = g; self.s = s
            return CameraMotion.identity(reliable=True)      # first frame: nothing to compensate
        mask = np.full(g.shape, 255, np.uint8)
        for b in exclude_boxes:                              # moving players must not vote for camera motion
            x1, y1, x2, y2 = (np.asarray(b) * s).astype(int)
            mask[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = 0
        p0 = cv2.goodFeaturesToTrack(self.prev, self.max_corners, 0.01, 8, mask=mask)
        out = CameraMotion.identity(reliable=False)
        if p0 is not None and len(p0) >= self.min_inliers:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, p0, None)
            ok = st.ravel() == 1
            if ok.sum() >= self.min_inliers:
                A, inl = cv2.estimateAffinePartial2D(p0[ok], p1[ok], method=cv2.RANSAC, ransacReprojThreshold=2.0)
                if A is not None and inl is not None and int(inl.sum()) >= self.min_inliers:
                    A = A.astype(float); A[:, 2] /= s          # translation back to full-res pixels
                    out = CameraMotion(A, True, int(inl.sum()))
        self.prev = g
        return out
