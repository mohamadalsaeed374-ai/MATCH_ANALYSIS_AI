"""################################  TEST ONLY  ################################
Synthetic detector + scene renderer for automated tests.

This detector does NOT look at the pixels: it returns the scripted ground truth of a rendered synthetic scene. Anything produced
with it is SYNTHETIC TEST DATA: it declares kind='synthetic_test' / is_synthetic=True, the analysis runner flags the resulting
match as synthetic, and the flag follows it into the API, exports and reports. It is NOT part of the application: the web app only
accepts a detector factory through create_app(detector_factory=...), which no request, setting or environment variable can reach.
#############################################################################"""
from __future__ import annotations
from typing import Dict, List, Optional
import cv2, numpy as np

from src.detections import Detection
from tests.cam_sim import pitch_to_img
from tests.test_homography import HW

T1_BGR, T2_BGR, GK_BGR, REF_BGR = (40, 20, 110), (235, 235, 235), (30, 150, 30), (30, 220, 230)
W, H, BOX_H, BOX_W = 1280, 720, 60.0, 30.0


class SyntheticTestDetector:
    """TEST ONLY. Returns scripted detections, one list per processed frame (call order; `stride` maps calls to frames)."""
    kind = "synthetic_test"
    is_synthetic = True

    def __init__(self, gt_frames: List[List[Detection]], stride: int = 1, jitter_px: float = 0.7, seed: int = 0, fail_at: Optional[int] = None):
        self.gt, self.stride, self.jitter, self.rng, self.calls, self.fail_at = gt_frames, stride, jitter_px, np.random.default_rng(seed), 0, fail_at
        self.device_warnings: list = []

    def detect(self, frame) -> List[Detection]:
        if self.fail_at is not None and self.calls == self.fail_at:
            raise RuntimeError("synthetic detector failure (test)")
        i = min(self.calls * self.stride, len(self.gt) - 1); self.calls += 1
        return [Detection(d.box + self.rng.normal(0, self.jitter, 4), d.score, d.role) for d in self.gt[i]]


def _texture(seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = cv2.GaussianBlur((rng.random((H, W)) * 255).astype(np.float32), (0, 0), 2.5); t = (t - t.mean()) / (t.std() + 1e-6)
    base = np.empty((H, W, 3), np.float32); base[:] = (50, 140, 60)
    return np.clip(base + t[..., None] * np.array([12, 20, 12], np.float32), 0, 255).astype(np.uint8)


def _shirt(role, gid):
    return GK_BGR if role == "goalkeeper" else REF_BGR if role == "referee" else (T1_BGR if gid <= 10 else T2_BGR)


def render_scene(path, frames: List[dict], fps: float = 25.0, seed: int = 0):
    """frames: [{players:{id:(x,y)}, ball:(x,y)|None, gks:{id:(x,y)}, refs:{id:(x,y)}}] in PITCH metres (see tests/match_sim.py).
    Writes an mp4 through the calibrated wide camera and returns the ground-truth detections per frame."""
    bg = _texture(seed); wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H)); gt_all = []
    for fr in frames:
        img = bg.copy(); gt = []
        for role, group in (("player", fr.get("players") or {}), ("goalkeeper", fr.get("gks") or {}), ("referee", fr.get("refs") or {})):
            for gid, p in group.items():
                u, v = pitch_to_img(HW, p)
                assert 20 < u < W - 20 and BOX_H + 5 < v < H - 3, f"synthetic position {p} falls outside the camera view"
                x1, y1 = int(u - BOX_W / 2), int(v - BOX_H)
                cv2.rectangle(img, (x1 + 4, y1 + 33), (x1 + int(BOX_W) - 4, int(v)), (40, 40, 40), -1)                # shorts / legs
                cv2.rectangle(img, (x1 + 2, y1 + 6), (x1 + int(BOX_W) - 2, y1 + 33), _shirt(role, gid), -1)           # shirt (torso crop lies inside)
                cv2.rectangle(img, (x1 + 9, y1), (x1 + int(BOX_W) - 9, y1 + 6), (120, 150, 200), -1)                  # head
                gt.append(Detection([u - BOX_W / 2, v - BOX_H, u + BOX_W / 2, v], 0.9, role))
        if fr.get("ball") is not None:
            bu, bv = pitch_to_img(HW, fr["ball"]); cv2.circle(img, (int(bu), int(bv)), 4, (255, 255, 255), -1)
            gt.append(Detection([bu - 5, bv - 5, bu + 5, bv + 5], 0.8, "ball"))
        wr.write(img); gt_all.append(gt)
    wr.release()
    return gt_all
