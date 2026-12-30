"""Re-measure the calibration of a moving (pan / tilt / zoom) camera against the MANUAL anchor frame.

A camera that rotates about a fixed centre relates any two of its frames by a homography G, so
H_current = G @ H_anchor (pitch -> image). G is measured directly between the current frame and the anchor frame
(SIFT + RANSAC), never chained, so it does not accumulate drift. A frame that passes every check below is a new
observation of the calibration, so age/motion decay restarts from it. A frame that fails keeps the existing
propagated state unchanged, with its existing decay. No CALIBRATED threshold is changed.
The acceptance limits below have NOT been validated on real footage."""
from __future__ import annotations
from dataclasses import replace
from typing import Optional, Sequence
import cv2
import numpy as np

from .homography import APPROXIMATE, CALIBRATED, CALIBRATED_MAX_ERR_M, CalibrationResult, apply_h

WIDTH = 960                 # features are computed on a downscaled frame
MIN_INLIERS = 40
MIN_INLIER_RATIO = 0.4
MAX_RMSE_PX = 1.5           # reprojection error of the inliers, downscaled pixels
MIN_COVERAGE = 0.15         # fraction of the image spanned by the inliers
SCALE_RANGE = (0.7, 1.4)
RESAMPLES = 20              # refits on random halves of the inliers, to measure how well the fit is constrained


class AnchorRegistrar:
    def __init__(self):
        self.sift = cv2.SIFT_create(nfeatures=3000, contrastThreshold=0.02)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.attempted = self.verified = self.extrapolated = 0
        self.reset_reference()

    def reset_reference(self):
        self.ref: Optional[CalibrationResult] = None
        self.kp = self.des = None
        self.pred: Optional[np.ndarray] = None        # anchor -> current estimate, full-resolution pixels

    def _features(self, frame, boxes):
        s = min(1.0, WIDTH / frame.shape[1])
        g = cv2.cvtColor(cv2.resize(frame, None, fx=s, fy=s) if s != 1 else frame, cv2.COLOR_BGR2GRAY)
        mask = np.full(g.shape, 255, np.uint8)
        for b in boxes:                                 # moving people must not vote for camera motion
            x1, y1, x2, y2 = (np.asarray(b) * s).astype(int)
            mask[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = 0
        kp, des = self.sift.detectAndCompute(g, mask)
        pts = np.float32([k.pt for k in kp]) if kp else np.empty((0, 2), np.float32)
        return pts, des, s

    def set_reference(self, frame, boxes: Sequence, result: CalibrationResult):
        """`result` must be an adopted manual anchor measured on exactly this frame. It is never modified."""
        self.kp, self.des, _ = self._features(frame, boxes)
        self.ref = result; self.pred = np.eye(3)

    def _register(self, frame, boxes):
        """3x3 anchor -> current (full-resolution), its inlier RMSE, and the inlier pairs (full-resolution), or None."""
        if self.des is None or len(self.des) < MIN_INLIERS:
            return None
        pts, des, s = self._features(frame, boxes)
        if des is None or len(des) < MIN_INLIERS:
            return None
        fwd = [p[0] for p in self.matcher.knnMatch(self.des, des, k=2) if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
        back = {m.queryIdx: m.trainIdx for m in self.matcher.match(des, self.des)}
        good = [m for m in fwd if back.get(m.trainIdx) == m.queryIdx]
        if len(good) < MIN_INLIERS:
            return None
        a = self.kp[[m.queryIdx for m in good]]; b = pts[[m.trainIdx for m in good]]
        if self.pred is not None:                       # screen-fixed overlays (score bug) must not vote for "no motion"
            h, w = frame.shape[:2]
            c = apply_h(self.pred, [[w / 2, h / 2]])[0][0]
            if np.linalg.norm(c - [w / 2, h / 2]) > 20:
                moving = np.linalg.norm(a - b, axis=1) > 2.0
                a, b = a[moving], b[moving]
        if len(a) < MIN_INLIERS:
            return None
        cv2.setRNGSeed(0)
        G, m = cv2.findHomography(a, b, cv2.RANSAC, 2.0, maxIters=3000, confidence=0.999)
        if G is None or m is None:
            return None
        inl = m.ravel().astype(bool)
        if inl.sum() < MIN_INLIERS or inl.mean() < MIN_INLIER_RATIO:
            return None
        proj, _ = apply_h(G, a[inl])
        rmse = float(np.sqrt(((proj - b[inl]) ** 2).sum(1).mean()))
        area = frame.shape[0] * frame.shape[1] * s * s
        coverage = cv2.contourArea(cv2.convexHull(b[inl].astype(np.float32))) / area
        if not np.isfinite(rmse) or rmse > MAX_RMSE_PX or coverage < MIN_COVERAGE:
            return None
        S = np.diag([s, s, 1.0]); G = np.linalg.inv(S) @ G @ S; G /= G[2, 2]
        h, w = frame.shape[:2]
        q, qw = apply_h(G, [[0, 0], [w, 0], [w, h], [0, h]])
        if (qw <= 0).any() or not np.isfinite(q).all() or not cv2.isContourConvex(q.astype(np.float32)):
            return None
        scale = np.sqrt(abs(cv2.contourArea(q.astype(np.float32), oriented=True)) / (w * h))
        if cv2.contourArea(q.astype(np.float32), oriented=True) <= 0 or not SCALE_RANGE[0] <= scale <= SCALE_RANGE[1]:
            return None
        return G, rmse / s, a[inl] / s, b[inl] / s

    @staticmethod
    def _spread_px(G, a, b, frame_shape):
        """How far refits on random halves of the matches disagree with G over the pitch part of the view (pixels).
        Large when the matches sit in one region (for example only the stands). None = cannot be measured."""
        h, w = frame_shape[:2]
        probe = np.array([(x, y) for x in np.linspace(0.05, 0.95, 5) * w for y in np.linspace(0.45, 0.95, 3) * h])
        src, _ = apply_h(np.linalg.inv(G), probe)
        rng = np.random.default_rng(0); worst = []
        for _ in range(RESAMPLES):
            k = rng.choice(len(a), len(a) // 2, replace=False)
            Gk, _ = cv2.findHomography(a[k], b[k], 0)
            if Gk is None:
                return None
            d = np.linalg.norm(apply_h(Gk, src)[0] - probe, axis=1)
            if not np.isfinite(d).all():
                return None
            worst.append(d.max())
        return float(np.percentile(worst, 95))

    def update(self, frame, boxes: Sequence, camera_motion, scene_cut: bool,
               state: CalibrationResult) -> CalibrationResult:
        """State for this frame: a verified re-measurement of the anchor, else `state` exactly as given."""
        if scene_cut:                                   # unchanged policy: a cut requires a new manual anchor
            self.reset_reference(); return state
        if self.ref is None:
            return state
        if camera_motion is not None and camera_motion.reliable and self.pred is not None:
            self.pred = np.vstack([camera_motion.matrix, [0, 0, 1]]) @ self.pred
        else:
            self.pred = None
        self.attempted += 1
        got = self._register(frame, boxes)
        if got is None:
            return state
        G, rmse_px, a, b = got
        spread_px = self._spread_px(G, a, b, frame.shape)
        if spread_px is None:
            return state
        err_px = max(rmse_px, spread_px)
        ref = self.ref
        H = G @ ref.H; H = H / H[2, 2]
        h, w = frame.shape[:2]
        centre = np.array([w / 2, 0.6 * h])             # a ground point in the middle of the current view
        Hi = np.linalg.inv(H)
        g = apply_h(Hi, [centre, centre + [err_px, 0], centre + [0, err_px]])[0]
        if np.isnan(g).any():
            return state
        reg_m = float(max(np.linalg.norm(g[1] - g[0]), np.linalg.norm(g[2] - g[0])))
        err_m = float(np.hypot(ref.loo_rmse_m if ref.loo_rmse_m is not None else 1.5, reg_m))
        # Outside the landmark area the manual fit itself is unverified (only relevant once the view has moved).
        back = apply_h(np.linalg.inv(G), [centre])[0][0]
        moved = np.linalg.norm(back - centre) > 0.05 * w
        outside = bool(moved and ref.is_extrapolated(ref.image_to_pitch([back])[0]))
        if err_m > CALIBRATED_MAX_ERR_M:                # not good enough to count as a new observation
            return state
        status = CALIBRATED if ref.status == CALIBRATED and not outside else APPROXIMATE
        warnings = list(ref.warnings)
        if outside:
            warnings.append("view is outside the area covered by the manual landmarks: add a calibration anchor for this view")
        self.pred = G
        self.verified += 1; self.extrapolated += int(outside)
        return replace(ref, H=H, status=status, anchor_status=status, loo_rmse_m=err_m, warnings=warnings,
                       frames_since_anchor=0, cumulative_motion_px=0.0, reliability=1.0)

    def summary(self) -> dict:
        return {"attempted": self.attempted, "verified": self.verified, "outside_landmark_area": self.extrapolated}
