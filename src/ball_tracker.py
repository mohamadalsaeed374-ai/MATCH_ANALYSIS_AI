"""Single-object ball tracker, deliberately independent of the person trackers.

Honesty rules:
  * status "detected"  -> position comes from a real detection this frame.
  * status "predicted" -> Kalman extrapolation only; NOT an observation. Capped to max_predict_frames.
  * status "lost"      -> no position reported.
Statistics code must count only "detected" frames as ball detections."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Sequence
import numpy as np
from .detections import Detection
from .camera_motion import CameraMotion


@dataclass
class BallState:
    status: str                       # detected | predicted | lost
    position: Optional[np.ndarray]    # (x, y) or None
    score: Optional[float]
    frames_since_detection: int

    def to_dict(self):
        return {"status": self.status, "position": None if self.position is None else [round(float(v), 2) for v in self.position],
                "score": None if self.score is None else round(float(self.score), 3),
                "frames_since_detection": self.frames_since_detection}


class BallTracker:
    def __init__(self, frame_width: int, min_score: float = 0.25, max_predict_frames: int = 8,
                 gate_base_frac: float = 0.04, gate_growth_frac: float = 0.015, confirm_hits: int = 2):
        self.min_score, self.max_predict = min_score, max_predict_frames
        self.gate_base = gate_base_frac * frame_width; self.gate_growth = gate_growth_frac * frame_width
        self.confirm_hits = confirm_hits
        self.x = None; self.P = None; self.fsd = 0; self.hits = 0; self.confirmed = False
        self.F = np.eye(4); self.F[0, 2] = self.F[1, 3] = 1.0
        self.H = np.eye(2, 4)

    def reset(self):
        self.x = self.P = None; self.fsd = 0; self.hits = 0; self.confirmed = False

    def _predict(self, cm):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + np.diag([4, 4, 25, 25])
        if cm is not None and cm.reliable:
            self.x[:2] = cm.apply_points(self.x[:2])[0]
            self.x[2:] = cm.matrix[:, :2] @ self.x[2:]

    def _correct(self, z):
        R = np.eye(2) * 4.0
        S = self.H @ self.P @ self.H.T + R
        K = np.linalg.solve(S, self.H @ self.P.T).T
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = self.P - K @ S @ K.T

    def update(self, dets: Sequence[Detection], camera_motion: Optional[CameraMotion] = None) -> BallState:
        balls = [d for d in dets if d.role == "ball" and d.score >= self.min_score]
        if self.x is not None:
            self._predict(camera_motion)
        pick = None
        if balls:
            if self.x is None:
                pick = max(balls, key=lambda d: d.score)
            else:
                gate = self.gate_base + self.gate_growth * self.fsd
                cands = [(np.linalg.norm(d.center - self.x[:2]), d) for d in balls]
                cands = [(dist, d) for dist, d in cands if dist <= gate]
                if cands:
                    pick = min(cands, key=lambda c: c[0] - 20.0 * c[1].score)[1]
        if pick is not None:
            z = pick.center
            if self.x is None:
                self.x = np.array([z[0], z[1], 0, 0], float); self.P = np.diag([4, 4, 100, 100]).astype(float); self.hits = 1
            else:
                self._correct(z); self.hits += 1
            self.fsd = 0
            if self.hits >= self.confirm_hits:
                self.confirmed = True
            if self.confirmed:
                return BallState("detected", self.x[:2].copy(), pick.score, 0)
            return BallState("lost", None, None, 0)      # single unconfirmed detection: not reported
        # no accepted detection
        if self.x is None:
            return BallState("lost", None, None, 0)
        self.fsd += 1
        if not self.confirmed or self.fsd > self.max_predict:
            self.reset()
            return BallState("lost", None, None, 0)
        return BallState("predicted", self.x[:2].copy(), None, self.fsd)
