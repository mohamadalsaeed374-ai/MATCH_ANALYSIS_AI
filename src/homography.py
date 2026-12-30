"""Pitch calibration: landmark correspondences -> validated homography + honest quality assessment.

Principles
  * A calibration is only CALIBRATED when it is over-determined, cross-validated (leave-one-out error in METRES),
    geometrically plausible, and (for propagated frames) not stale. Metric distances/speeds require CALIBRATED.
  * APPROXIMATE: a homography exists but is unverified, weakly supported, extrapolated or drifting. Positions may be
    drawn but must be flagged approximate; no metric distance/speed is produced from them.
  * UNCALIBRATED: no usable homography. Nothing is projected; no coordinates are invented.
  * The confidence number is a HEURISTIC score in 0..1, not a calibrated probability. Its weights have not been
    validated on real footage.
  * Geometry alone cannot tell which END of the pitch is which: a consistent 180-degree relabelling (L<->R and TOP<->BOT)
    is a valid camera pose. Landmark labels must come from a trustworthy source (user or validated model).
  * Propagation across frames uses a 2-D similarity (pan/zoom/rotation); it cannot model perspective changes of the camera,
    so confidence decays with accumulated camera motion.
"""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import cv2

from .pitch_model import PitchModel
from .camera_motion import CameraMotion

CALIBRATED, APPROXIMATE, UNCALIBRATED = "calibrated", "approximate", "uncalibrated"
EPS_W = 1e-9
CALIBRATED_MIN_CONF = 0.70
APPROXIMATE_MIN_CONF = 0.35
CALIBRATED_MAX_ERR_M = 1.0


@dataclass
class Landmark:
    name: str
    x: float
    y: float
    confidence: float = 1.0


def _coerce(o) -> Landmark:
    if isinstance(o, Landmark):
        return o
    if isinstance(o, dict):
        return Landmark(str(o["name"]), o["x"], o["y"], o.get("confidence", 1.0))
    n, x, y, *rest = o
    return Landmark(n, x, y, rest[0] if rest else 1.0)


def apply_h(H: np.ndarray, pts) -> Tuple[np.ndarray, np.ndarray]:
    """Project points; returns (xy, w). xy is NaN where the point is at/behind the camera plane (w <= 0)."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    w = p[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = p[:, :2] / w[:, None]
    xy[w <= EPS_W] = np.nan
    return xy, w


def _norm_T(pts):
    c = pts.mean(0); d = np.linalg.norm(pts - c, axis=1).mean() + 1e-12
    s = np.sqrt(2) / d
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def dlt_conditioning(src: np.ndarray, dst: np.ndarray) -> float:
    """sv[7]/sv[0] of the normalised DLT matrix. ~0 => the correspondences do not determine a unique homography."""
    Ts, Td = _norm_T(src), _norm_T(dst)
    s = (np.c_[src, np.ones(len(src))] @ Ts.T)[:, :2]; d = (np.c_[dst, np.ones(len(dst))] @ Td.T)[:, :2]
    rows = []
    for (x, y), (u, v) in zip(s, d):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u]); rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    sv = np.linalg.svd(np.array(rows), compute_uv=False)
    return float(sv[7] / sv[0]) if len(sv) >= 8 and sv[0] > 0 else 0.0


def _line_ratio(P: np.ndarray) -> float:
    s = np.linalg.svd(P - P.mean(0), compute_uv=False)
    return float(s[1] / s[0]) if s[0] > 1e-12 else 0.0


def _jacobian_det(H, p):
    x, y = p; v = H @ np.array([x, y, 1.0]); w = v[2]; u, vv = v[0] / w, v[1] / w
    J = np.array([[H[0, 0] - u * H[2, 0], H[0, 1] - u * H[2, 1]], [H[1, 0] - vv * H[2, 0], H[1, 1] - vv * H[2, 1]]]) / w
    return float(np.linalg.det(J))


def _fit(P, I, robust: bool, thr: float):
    if robust:
        cv2.setRNGSeed(0)
        H, m = cv2.findHomography(P, I, cv2.RANSAC, thr, maxIters=3000, confidence=0.999)
        return H, (None if m is None else m.ravel().astype(bool))
    H, _ = cv2.findHomography(P, I, 0)
    return H, np.ones(len(P), bool)


@dataclass
class CalibrationResult:
    status: str
    confidence: float
    H: Optional[np.ndarray]                      # pitch(m) -> image(px)
    pitch: PitchModel
    n_input: int = 0
    n_inliers: int = 0
    rmse_px: Optional[float] = None
    rmse_m: Optional[float] = None
    loo_rmse_m: Optional[float] = None           # cross-validated error in metres (None = not verifiable)
    spread: float = 0.0                          # fraction of pitch area spanned by the landmarks
    reasons: List[str] = field(default_factory=list)     # why not (fully) calibrated
    warnings: List[str] = field(default_factory=list)
    outliers: List[str] = field(default_factory=list)
    rejected: List[str] = field(default_factory=list)
    hull: Optional[np.ndarray] = None            # convex hull of inlier landmarks, pitch coords
    image_shape: Tuple[int, int] = (0, 0)
    anchor_confidence: float = 0.0
    anchor_status: str = UNCALIBRATED
    frames_since_anchor: int = 0
    cumulative_motion_px: float = 0.0
    reliability: float = 1.0

    @property
    def allows_metric(self) -> bool:
        return self.status == CALIBRATED and self.H is not None

    @property
    def usable(self) -> bool:
        return self.status in (CALIBRATED, APPROXIMATE) and self.H is not None

    def _Hinv(self):
        return np.linalg.inv(self.H)

    def pitch_to_image(self, pts):
        if self.H is None:
            return np.full((len(np.atleast_2d(pts)), 2), np.nan)
        return apply_h(self.H, pts)[0]

    def image_to_pitch(self, pts):
        """Ground-plane position in metres; NaN if no homography or the point is above the horizon."""
        pts = np.asarray(pts, float).reshape(-1, 2)
        if self.H is None:
            return np.full((len(pts), 2), np.nan)
        return apply_h(self._Hinv(), pts)[0]

    def uncertainty_m(self, pt_img, sigma_px: float = 3.0) -> Optional[float]:
        """Combined 1-sigma-style position uncertainty in metres at an image location:
        sqrt( (detection error of sigma_px pixels mapped to the ground)^2 + (calibration error floor)^2 ).
        The calibration floor is the cross-validated error when available, else a conservative 1.5 m.
        It does NOT include drift accumulated by propagation; that is expressed by the status downgrade instead."""
        if self.H is None:
            return None
        Hi = self._Hinv(); p = np.asarray(pt_img, float)
        a = apply_h(Hi, [p, p + [1, 0], p + [0, 1]])[0]
        if np.isnan(a).any():
            return None
        px_part = sigma_px * max(np.linalg.norm(a[1] - a[0]), np.linalg.norm(a[2] - a[0]))
        floor = self.loo_rmse_m if self.loo_rmse_m is not None else 1.5
        return float(np.hypot(px_part, floor))

    def is_extrapolated(self, pitch_xy, margin_m: float = 3.0) -> bool:
        """True when a pitch position lies outside the area spanned by the calibration landmarks (+margin)."""
        if self.hull is None or len(self.hull) < 3:
            return True
        d = cv2.pointPolygonTest(self.hull.astype(np.float32).reshape(-1, 1, 2), (float(pitch_xy[0]), float(pitch_xy[1])), True)
        return d < -margin_m

    def metric_distance_between_image_points(self, a, b) -> Optional[float]:
        """Real-world metres between two ground-contact points. None unless the calibration is CALIBRATED."""
        if not self.allows_metric:
            return None
        pa, pb = self.image_to_pitch([a, b])
        if np.isnan(pa).any() or np.isnan(pb).any():
            return None
        return float(np.linalg.norm(pa - pb))

    def to_dict(self):
        r = lambda v, n=3: None if v is None else round(float(v), n)
        return {"status": self.status, "confidence": r(self.confidence), "n_input": self.n_input, "n_inliers": self.n_inliers,
                "rmse_px": r(self.rmse_px), "rmse_m": r(self.rmse_m), "loo_rmse_m": r(self.loo_rmse_m), "spread": r(self.spread),
                "reasons": self.reasons, "warnings": self.warnings, "outliers": self.outliers, "rejected": self.rejected,
                "allows_metric": self.allows_metric, "frames_since_anchor": self.frames_since_anchor,
                "pitch_dimensions_assumed": self.pitch.dimensions_assumed,
                "pitch_m": [self.pitch.length, self.pitch.width],
                "confidence_note": "heuristic score, not a calibrated probability"}


def _fail(reasons, pitch, image_shape, n_input=0, rejected=(), warnings=()):
    return CalibrationResult(UNCALIBRATED, 0.0, None, pitch, n_input=n_input, reasons=list(reasons),
                             rejected=list(rejected), warnings=list(warnings), image_shape=tuple(image_shape[:2]))


def calibrate(observations: Sequence, image_shape, pitch: Optional[PitchModel] = None, ransac_px: float = 8.0,
              min_obs_conf: float = 0.3, border: float = 0.15) -> CalibrationResult:
    pitch = pitch or PitchModel()
    H_img, W_img = image_shape[:2]
    cat = pitch.landmarks()
    rejected: List[str] = []
    cleaned: Dict[str, List[Landmark]] = {}
    for o in observations or []:
        try:
            lm = _coerce(o)
        except Exception:
            rejected.append("malformed observation"); continue
        if lm.name not in cat:
            rejected.append(f"unknown landmark '{lm.name}'"); continue
        try:
            x, y, c = float(lm.x), float(lm.y), float(lm.confidence)
        except (TypeError, ValueError):
            rejected.append(f"'{lm.name}': non-numeric value"); continue
        if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(c)):
            rejected.append(f"'{lm.name}': non-finite coordinates"); continue
        if not (-border * W_img <= x <= (1 + border) * W_img and -border * H_img <= y <= (1 + border) * H_img):
            rejected.append(f"'{lm.name}': outside the image"); continue
        if c < min_obs_conf:
            rejected.append(f"'{lm.name}': detection confidence {c:.2f} too low"); continue
        cleaned.setdefault(lm.name, []).append(Landmark(lm.name, x, y, c))
    obs: List[Landmark] = []
    for name, lst in cleaned.items():
        if len(lst) > 1 and (max(l.x for l in lst) - min(l.x for l in lst) > 1.5 or max(l.y for l in lst) - min(l.y for l in lst) > 1.5):
            rejected.append(f"'{name}': duplicate with conflicting positions"); continue
        obs.append(lst[0])
    n = len(obs)
    if n < 4:
        return _fail([f"at least 4 valid landmarks required (got {n})"], pitch, image_shape, len(list(observations or [])), rejected)

    names = [o.name for o in obs]
    P = np.array([cat[k] for k in names], float); I = np.array([[o.x, o.y] for o in obs], float)
    if _line_ratio(P) < 0.08 or _line_ratio(I) < 0.03:
        return _fail(["landmarks are (nearly) collinear: a homography is not determined"], pitch, image_shape, n, rejected)
    cond = dlt_conditioning(P, I)
    if cond < 2e-3:
        return _fail(["landmark configuration does not determine a unique homography (e.g. 3 of 4 points collinear)"],
                     pitch, image_shape, n, rejected)

    H, inl = _fit(P, I, robust=n >= 5, thr=ransac_px)
    if H is None or inl is None or inl.sum() < 4:
        return _fail(["no consistent homography found (landmark positions contradict each other)"], pitch, image_shape, n, rejected)
    Pi, Ii = P[inl], I[inl]
    if dlt_conditioning(Pi, Ii) < 2e-3 or _line_ratio(Pi) < 0.08 or _line_ratio(Ii) < 0.03:
        return _fail(["consistent landmarks are degenerate after outlier removal"], pitch, image_shape, n, rejected)
    H, _ = cv2.findHomography(Pi, Ii, 0)
    if H is None or not np.isfinite(H).all() or np.linalg.cond(H) > 1e12:
        return _fail(["homography is numerically singular"], pitch, image_shape, n, rejected)
    H = H / H[2, 2] if abs(H[2, 2]) > 1e-12 else H

    reasons: List[str] = []; warnings: List[str] = []
    proj, w = apply_h(H, Pi)
    if (w <= EPS_W).any():
        return _fail(["landmarks project behind the camera plane: calibration is not physically plausible"], pitch, image_shape, n, rejected)
    if _jacobian_det(H, Pi.mean(0)) <= 0:
        return _fail(["pitch appears MIRRORED (e.g. left/right landmark labels swapped): not a physically possible camera view"],
                     pitch, image_shape, n, rejected)
    Hinv = np.linalg.inv(H)
    back = apply_h(Hinv, Ii)[0]
    if np.isnan(back).any():
        return _fail(["inverse projection invalid for the landmarks"], pitch, image_shape, n, rejected)
    rmse_px = float(np.sqrt(((proj - Ii) ** 2).sum(1).mean())); rmse_m = float(np.sqrt(((back - Pi) ** 2).sum(1).mean()))
    c = Ii.mean(0); a = apply_h(Hinv, [c, c + [1, 0], c + [0, 1]])[0]
    mpp = float(max(np.linalg.norm(a[1] - a[0]), np.linalg.norm(a[2] - a[0])))
    if not (0.002 <= mpp <= 3.0):
        return _fail([f"implausible ground scale ({mpp:.4f} m/px)"], pitch, image_shape, n, rejected)

    # leave-one-out cross-validation in metres
    n_in = int(inl.sum()); loo = None
    if n_in >= 5:
        errs = []
        for i in range(n_in):
            m = np.ones(n_in, bool); m[i] = False
            if dlt_conditioning(Pi[m], Ii[m]) < 2e-3:
                continue
            Hl, _ = cv2.findHomography(Pi[m], Ii[m], 0)
            if Hl is None or not np.isfinite(Hl).all():
                continue
            try:
                Hl_inv = np.linalg.inv(Hl)
            except np.linalg.LinAlgError:
                # a finite but singular fold: the fit cannot be cross-validated, so it is not used at all
                return _fail(["homography is not verifiable: a cross-validation fit is singular"], pitch, image_shape, n, rejected)
            q = apply_h(Hl_inv, Ii[i:i + 1])[0][0]
            if not np.isnan(q).any():
                errs.append(np.linalg.norm(q - Pi[i]))
        if len(errs) >= max(3, n_in // 2):
            loo = float(np.sqrt(np.mean(np.square(errs))))
    hull = cv2.convexHull(Pi.astype(np.float32)).reshape(-1, 2)
    spread = float(cv2.contourArea(hull.reshape(-1, 1, 2)) / (pitch.length * pitch.width))

    verified = loo is not None
    err_m = loo if verified else None
    err_score = 0.5 if not verified else float(np.clip(1 - err_m / 2.0, 0, 1))
    conf = (0.45 * err_score + 0.25 * float(np.clip(spread / 0.15, 0, 1)) +
            0.20 * float(np.clip((n_in - 4) / 4, 0, 1)) + 0.10 * float(np.clip(cond / 0.05, 0, 1)))
    outliers = [nm for nm, ok in zip(names, inl) if not ok]
    if not verified:
        conf = min(conf, 0.55)
        reasons.append("calibration is not verifiable: fewer than 5 consistent landmarks (an exact 4-point fit says nothing about its own accuracy)")
    if outliers:
        warnings.append(f"{len(outliers)} landmark(s) rejected as inconsistent: {', '.join(outliers)}")
        conf *= max(0.6, 1 - 0.1 * len(outliers))
    if spread < 0.05:
        reasons.append("landmarks cover only a small part of the pitch: positions elsewhere are extrapolated")
    if verified and err_m > CALIBRATED_MAX_ERR_M:
        reasons.append(f"cross-validated error {err_m:.2f} m exceeds {CALIBRATED_MAX_ERR_M} m")
    corners = np.array([[0, 0], [W_img, 0], [W_img, H_img], [0, H_img]], float)
    cs = apply_h(Hinv, corners)[0]
    if np.isnan(cs).any():
        warnings.append("part of the image is at/above the horizon: positions there are unavailable")
    if pitch.dimensions_assumed:
        warnings.append(f"pitch size assumed {pitch.length:g} x {pitch.width:g} m; metric values scale with the real size")

    if reasons and not (len(reasons) == 1 and reasons[0].startswith("landmarks cover only")):
        status = APPROXIMATE if conf >= APPROXIMATE_MIN_CONF else UNCALIBRATED
    elif conf >= CALIBRATED_MIN_CONF and verified and err_m <= CALIBRATED_MAX_ERR_M and spread >= 0.05:
        status = CALIBRATED
    else:
        status = APPROXIMATE if conf >= APPROXIMATE_MIN_CONF else UNCALIBRATED
    if spread < 0.05 and status == CALIBRATED:
        status = APPROXIMATE
    if status == UNCALIBRATED:
        reasons.append(f"confidence {conf:.2f} below {APPROXIMATE_MIN_CONF}")
        return CalibrationResult(UNCALIBRATED, conf, None, pitch, n, n_in, rmse_px, rmse_m, loo, spread, reasons, warnings,
                                 outliers, rejected, hull, tuple(image_shape[:2]))
    return CalibrationResult(status, float(conf), H, pitch, n, n_in, rmse_px, rmse_m, loo, spread, reasons, warnings, outliers,
                             rejected, hull, tuple(image_shape[:2]), anchor_confidence=float(conf), anchor_status=status)


class PitchCalibrator:
    """Holds the current calibration and propagates it frame-to-frame with camera motion.
    Heuristic decay: confidence *= exp(-cumulative_motion / (drift_scale * image_width)) * exp(-age / max_age_frames)
    and x0.85 per frame whose camera motion is unreliable. These constants are NOT validated on real footage."""

    def __init__(self, pitch: Optional[PitchModel] = None, drift_scale: float = 5.0, max_age_frames: int = 750,
                 max_unreliable_run: int = 5):
        self.pitch = pitch or PitchModel()
        self.drift_scale, self.max_age, self.max_unreliable_run = drift_scale, max_age_frames, max_unreliable_run
        self.state: CalibrationResult = _fail(["no calibration anchor yet"], self.pitch, (0, 0))
        self._unrel_run = 0
        self.last_rejected_anchor: Optional[CalibrationResult] = None

    def set_anchor(self, observations, image_shape, prefer_usable: bool = False) -> CalibrationResult:
        """Anchor a calibration. `prefer_usable=True` is for explicit manual anchors: a newer usable manual anchor
        belongs to its own frame/camera pose and must not lose to an older anchor's higher heuristic score."""
        new = calibrate(observations, image_shape, self.pitch)
        cur = self.state
        if new.usable and (prefer_usable or not cur.usable or new.confidence >= cur.confidence):
            self.state = new; self._unrel_run = 0; self.last_rejected_anchor = None
        else:
            self.last_rejected_anchor = new            # keep a still-valid propagated calibration; never replace it with a worse one
        return new

    def _expire(self, reason):
        s = self.state
        self.state = replace(s, status=UNCALIBRATED, H=None, confidence=0.0, reasons=[*s.reasons, reason])

    def advance(self, camera_motion: Optional[CameraMotion], scene_cut: bool = False,
                reverse: bool = False) -> CalibrationResult:
        """Step one frame. `camera_motion` always maps the EARLIER frame to the LATER one; `reverse=True` steps from the
        later frame back to the earlier one (inverse transform, identical decay and scene-cut rules)."""
        s = self.state
        if s.H is None:
            return s
        if scene_cut:
            self._expire("camera cut: calibration lost, re-anchor required"); self._unrel_run = 0
            return self.state
        age = s.frames_since_anchor + 1; cum = s.cumulative_motion_px; rel = s.reliability; H = s.H
        W = max(s.image_shape[1], 1)
        if camera_motion is None or not camera_motion.reliable:
            self._unrel_run += 1; rel *= 0.85
            if self._unrel_run > self.max_unreliable_run:
                self.state = replace(s, frames_since_anchor=age, reliability=rel)
                self._expire("camera motion unknown for too long: calibration lost, re-anchor required")
                return self.state
        else:
            self._unrel_run = 0
            A3 = np.vstack([camera_motion.matrix, [0, 0, 1]])
            if reverse:
                if abs(np.linalg.det(A3)) < 1e-9:
                    self._expire("camera motion is not invertible: calibration lost")
                    return self.state
                H = np.linalg.inv(A3) @ H
            else:
                H = A3 @ H
            H = H / H[2, 2]
            cum += float(np.hypot(*camera_motion.matrix[:, 2])) + abs(camera_motion.scale - 1.0) * W
        conf = s.anchor_confidence * rel * float(np.exp(-cum / (self.drift_scale * W))) * float(np.exp(-age / self.max_age))
        if s.anchor_status == CALIBRATED and conf >= CALIBRATED_MIN_CONF:
            status = CALIBRATED
        elif conf >= APPROXIMATE_MIN_CONF:
            status = APPROXIMATE
        else:
            status = UNCALIBRATED
        warn = list(s.warnings)
        if status == APPROXIMATE and s.anchor_status == CALIBRATED and "calibration degraded by camera motion/age since anchor" not in warn:
            warn.append("calibration degraded by camera motion/age since anchor")
        self.state = replace(s, H=H, confidence=conf, status=status, frames_since_anchor=age, cumulative_motion_px=cum,
                             reliability=rel, warnings=warn)
        if status == UNCALIBRATED:
            self._expire("calibration expired (accumulated camera motion / age): re-anchor required")
        return self.state

    def advance_from_frame_tracks(self, ft) -> CalibrationResult:
        return self.advance(getattr(ft, "camera_motion", None), bool(getattr(ft, "scene_cut", False)))


def _quality(c: CalibrationResult):
    return ({CALIBRATED: 2, APPROXIMATE: 1}.get(c.status, 0) if c.H is not None else 0, c.confidence)


def merge_backward(tracks: Sequence, forward: Sequence[CalibrationResult], anchors: Dict[int, CalibrationResult],
                   pitch: Optional[PitchModel] = None) -> List[CalibrationResult]:
    """Propagate the adopted anchors backwards and keep, per frame, the better of the forward and backward calibration.
    `tracks`, `forward` and the keys of `anchors` share the same processed-frame positions. Forward wins ties, and an
    anchor's own frame is never changed. Homographies are selected, never blended."""
    back = PitchCalibrator(pitch)
    out = list(forward)
    for i in range(len(tracks) - 1, -1, -1):
        if i + 1 < len(tracks):      # motion and cut flag of the LATER frame describe the step i -> i+1
            nxt = tracks[i + 1]
            back.advance(getattr(nxt, "camera_motion", None), bool(getattr(nxt, "scene_cut", False)), reverse=True)
        if i in anchors:
            back.state = anchors[i]; back._unrel_run = 0
        elif _quality(back.state) > _quality(forward[i]):
            out[i] = back.state
    return out
