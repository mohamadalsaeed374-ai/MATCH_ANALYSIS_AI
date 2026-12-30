"""Tactical layer: projects tracked people/ball onto the pitch with explicit per-point status, and derives
distance/speed ONLY from calibrated points.

Point status
  calibrated  - calibration CALIBRATED, point not extrapolated, feet visible, inside the pitch (+margin), small uncertainty
  approximate - a homography exists but something is weak (approximate/propagated calibration, extrapolation,
                truncated box, outside the pitch, large uncertainty). Drawable, but never used for distance/speed.
  unavailable - no usable homography (or point above the horizon): NO coordinates are produced.
The ball is always at best 'approximate': it is projected onto the ground plane and is wrong whenever it is in the air.
Output dictionaries are JSON-safe and designed to be served directly by the Flask dashboard (Phase 6)."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import cv2

from .homography import CalibrationResult, CALIBRATED, APPROXIMATE
from .pitch_model import PitchModel
from .team_assigner import TeamAssigner, TEAM_1, TEAM_2, UNKNOWN

PT_CAL, PT_APX, PT_NA = "calibrated", "approximate", "unavailable"
ROLE_ATTR = (("player", "players"), ("goalkeeper", "goalkeepers"), ("referee", "referees"))


@dataclass
class TacticalPoint:
    track_id: int
    role: str
    team: str                                   # TEAM_1 | TEAM_2 | UNKNOWN (goalkeepers/referees: UNKNOWN)
    status: str
    pitch_xy: Optional[Tuple[float, float]]
    uncertainty_m: Optional[float]
    in_bounds: Optional[bool]
    extrapolated: bool
    truncated: bool
    id_confidence: Optional[float]
    reasons: List[str] = field(default_factory=list)

    def to_dict(self):
        return {"track_id": self.track_id, "role": self.role, "team": self.team, "status": self.status,
                "pitch_xy": None if self.pitch_xy is None else [round(self.pitch_xy[0], 2), round(self.pitch_xy[1], 2)],
                "uncertainty_m": None if self.uncertainty_m is None else round(self.uncertainty_m, 2),
                "in_bounds": self.in_bounds, "extrapolated": self.extrapolated, "truncated": self.truncated,
                "id_confidence": None if self.id_confidence is None else round(float(self.id_confidence), 3),
                "reasons": self.reasons}


@dataclass
class TacticalFrame:
    frame_idx: int
    calibration: dict
    points: List[TacticalPoint]
    ball: Optional[dict]
    notes: List[str]
    pitch_m: Tuple[float, float]

    def to_dict(self):
        return {"frame": self.frame_idx, "pitch_m": list(self.pitch_m), "calibration": self.calibration,
                "points": [p.to_dict() for p in self.points], "ball": self.ball, "notes": self.notes}


def _smooth(xy: np.ndarray, win: int = 5, avg: int = 7) -> np.ndarray:
    """Median (kills jitter spikes) then moving average (removes residual jitter that would inflate path length).
    Measured on synthetic runs: raw path length was ~2x the truth at 1 px noise, median-only still +11..34%,
    median+average within ~3%. Side effect: sharp direction changes are slightly cut, so twisty runs are slightly underestimated."""
    if len(xy) < win:
        return xy
    h = win // 2; med = np.empty_like(xy)
    for i in range(len(xy)):
        med[i] = np.median(xy[max(0, i - h): i + h + 1], axis=0)
    if len(med) < avg:
        return med
    pad = avg // 2; padded = np.pad(med, ((pad, pad), (0, 0)), mode="edge"); k = np.ones(avg) / avg
    return np.stack([np.convolve(padded[:, i], k, "valid") for i in range(2)], axis=1)


class TacticalAnalyzer:
    def __init__(self, image_shape, fps: Optional[float] = None, team_assigner: Optional[TeamAssigner] = None,
                 pitch: Optional[PitchModel] = None, min_sigma_px: float = 2.0, foot_sigma_frac: float = 0.04,
                 max_calibrated_uncertainty_m: float = 3.0, bounds_margin_m: float = 2.0, max_speed_mps: float = 12.5,
                 max_gap_frames: int = 5, keep_frames: bool = False, frame_fps: Optional[float] = None):
        # self.fps is the SAMPLE rate (video_fps / stride); trajectories store SOURCE frame indices.
        # Time differences of trajectory frame indices must therefore be divided by frame_fps (source video fps).
        self.shape = tuple(image_shape[:2]); self.fps = float(fps) if fps and fps > 0 else None
        self.frame_fps = float(frame_fps) if frame_fps and frame_fps > 0 else self.fps
        self.teams = team_assigner; self.pitch = pitch or PitchModel()
        self.min_sigma, self.sigma_frac = min_sigma_px, foot_sigma_frac
        self.max_unc, self.margin = max_calibrated_uncertainty_m, bounds_margin_m
        self.max_speed, self.max_gap = max_speed_mps, max_gap_frames
        self.trajectories: Dict[Tuple[str, int], List[tuple]] = {}      # (role,id) -> [(frame,x,y,status,unc)]
        self.status_counts = {PT_CAL: 0, PT_APX: 0, PT_NA: 0}
        self.frames: List[TacticalFrame] = []; self.keep_frames = keep_frames; self.frames_processed = 0
        # Phase 5 additions (statistics need these; all additive):
        self.ball_track: List[tuple] = []          # (frame, x, y, source, uncertainty_m, calibration_status) - non-lost ball only
        self.ball_counts = {"detected": 0, "predicted": 0, "lost": 0}
        self.calibration_frames = {CALIBRATED: 0, APPROXIMATE: 0, "uncalibrated": 0}
        self.scene_cuts: List[int] = []
        self.track_info: Dict[Tuple[str, int], dict] = {}   # (role,id) -> presence + identity-confidence stats

    # ------------------------------------------------------------------ projection
    def _team(self, role, tid):
        if role != "player" or self.teams is None:
            return UNKNOWN
        return self.teams.team_of(tid).label

    def _project_person(self, role, t, cal: CalibrationResult) -> TacticalPoint:
        x1, y1, x2, y2 = (float(v) for v in t.box)
        foot = ((x1 + x2) / 2, y2)
        truncated = y2 >= self.shape[0] - 2
        base = dict(track_id=int(t.track_id), role=role, team=self._team(role, t.track_id), truncated=truncated,
                    id_confidence=getattr(t, "id_confidence", None))
        if not cal.usable:
            why = cal.reasons[-1] if cal.reasons else "pitch not calibrated"
            return TacticalPoint(status=PT_NA, pitch_xy=None, uncertainty_m=None, in_bounds=None, extrapolated=False,
                                 reasons=[f"no coordinates: {why}"], **base)
        xy = cal.image_to_pitch([foot])[0]
        if np.isnan(xy).any():
            return TacticalPoint(status=PT_NA, pitch_xy=None, uncertainty_m=None, in_bounds=None, extrapolated=False,
                                 reasons=["no coordinates: point is at/above the horizon of the calibrated plane"], **base)
        sigma = max(self.min_sigma, self.sigma_frac * (y2 - y1))
        unc = cal.uncertainty_m(foot, sigma)
        L, W = self.pitch.length, self.pitch.width
        in_b = bool(-self.margin <= xy[0] <= L + self.margin and -self.margin <= xy[1] <= W + self.margin)
        extrap = cal.is_extrapolated(xy)
        reasons = []
        if cal.status != CALIBRATED:
            reasons.append("calibration is only approximate")
        if extrap:
            reasons.append("position lies outside the area spanned by the calibration landmarks")
        if truncated:
            reasons.append("feet cut off by the frame edge")
        if not in_b:
            reasons.append("position is outside the pitch")
        if unc is None or unc > self.max_unc:
            reasons.append("position uncertainty too large")
        status = PT_CAL if not reasons else PT_APX
        return TacticalPoint(status=status, pitch_xy=(float(xy[0]), float(xy[1])), uncertainty_m=unc, in_bounds=in_b,
                             extrapolated=extrap, reasons=reasons, **base)

    def _project_ball(self, ball, cal) -> Optional[dict]:
        if ball is None or ball.status == "lost" or ball.position is None:
            return None
        src = "detected" if ball.status == "detected" else "predicted"
        out = {"source": src, "status": PT_NA, "pitch_xy": None, "uncertainty_m": None,
               "note": "projected onto the ground plane: unreliable while the ball is in the air"}
        if not cal.usable:
            return out
        xy = cal.image_to_pitch([ball.position])[0]
        if np.isnan(xy).any():
            return out
        out.update(status=PT_APX, pitch_xy=[round(float(xy[0]), 2), round(float(xy[1]), 2)],
                   uncertainty_m=cal.uncertainty_m(ball.position, 4.0))
        return out

    def process(self, ft, cal: CalibrationResult) -> TacticalFrame:
        pts: List[TacticalPoint] = []
        for role, attr in ROLE_ATTR:
            for t in getattr(ft, attr):
                p = self._project_person(role, t, cal); pts.append(p)
                self.status_counts[p.status] += 1
                if p.pitch_xy is not None:
                    self.trajectories.setdefault((role, p.track_id), []).append(
                        (ft.frame_idx, p.pitch_xy[0], p.pitch_xy[1], p.status, p.uncertainty_m))
        notes = []
        if not cal.usable:
            notes.append("Pitch not calibrated: positions are unavailable (none are estimated).")
        elif cal.status != CALIBRATED:
            notes.append(f"Calibration approximate (confidence {cal.confidence:.2f}): positions are approximate; no distances or speeds.")
        if cal.usable and self.pitch.dimensions_assumed:
            notes.append(f"Pitch size assumed {self.pitch.length:g} x {self.pitch.width:g} m.")
        tf = TacticalFrame(ft.frame_idx, cal.to_dict(), pts, self._project_ball(ft.ball, cal), notes,
                           (self.pitch.length, self.pitch.width))
        self.frames_processed += 1
        self._record(ft, cal, tf)
        if self.keep_frames:
            self.frames.append(tf)
        return tf

    def _record(self, ft, cal, tf):
        self.calibration_frames[cal.status] = self.calibration_frames.get(cal.status, 0) + 1
        if getattr(ft, "scene_cut", False):
            self.scene_cuts.append(ft.frame_idx)
        bs = ft.ball.status if ft.ball is not None else "lost"
        self.ball_counts[bs] = self.ball_counts.get(bs, 0) + 1
        if tf.ball is not None and tf.ball["pitch_xy"] is not None:
            self.ball_track.append((ft.frame_idx, tf.ball["pitch_xy"][0], tf.ball["pitch_xy"][1], tf.ball["source"],
                                    tf.ball["uncertainty_m"], cal.status))
        for p in tf.points:
            info = self.track_info.setdefault((p.role, p.track_id), {"n": 0, "first": ft.frame_idx, "last": ft.frame_idx,
                                                                     "idc_sum": 0.0, "idc_n": 0, "idc_min": None})
            info["n"] += 1; info["last"] = ft.frame_idx
            if p.id_confidence is not None:
                info["idc_sum"] += float(p.id_confidence); info["idc_n"] += 1
                info["idc_min"] = float(p.id_confidence) if info["idc_min"] is None else min(info["idc_min"], float(p.id_confidence))

    def id_confidence(self, role: str, track_id: int) -> Optional[dict]:
        """Mean/min identity confidence of a track, or None when the tracking backend does not provide it."""
        i = self.track_info.get((role, track_id))
        if not i or i["idc_n"] == 0:
            return None
        return {"mean": i["idc_sum"] / i["idc_n"], "min": i["idc_min"]}

    # ------------------------------------------------------------------ metrics (calibrated points only)
    @staticmethod
    def _window_slope(t: np.ndarray, xy: np.ndarray, lo: float, hi: float) -> np.ndarray:
        """Least-squares velocity vector (m/s) of points with lo <= t <= hi. Least-squares slope over a time window
        has no moving-average endpoint flattening, so constant straight runs give their exact speed at any stride."""
        sel = np.nonzero((t >= lo - 1e-9) & (t <= hi + 1e-9))[0]
        if len(sel) < 2:
            return np.zeros(2)
        tt = t[sel] - t[sel].mean(); denom = float((tt ** 2).sum())
        if denom <= 0:
            return np.zeros(2)
        return (tt[:, None] * (xy[sel] - xy[sel].mean(0))).sum(0) / denom

    def _segments(self, key):
        """Calibrated trajectory points split into clean continuous segments BEFORE any smoothing.
        Splits happen on (a) a time gap larger than max_gap samples worth of source time, or (b) a raw displacement
        whose speed exceeds max_speed even after allowing for the combined position uncertainty of its endpoints.
        Checking physics on raw positions before fitting windows prevents an ID switch or false jump from being
        smoothed into plausible intermediate speeds, and never bridges an unobserved gap.
        Returns (pts, segs, raw_rejected_segments) where segs contain >=2 points."""
        pts = [p for p in self.trajectories.get(key, []) if p[3] == PT_CAL]
        segs, cur, raw_rej = [], [], 0
        # max_gap is in sample periods: convert to seconds of source time so stride does not multiply gap tolerance.
        max_gap_s = (self.max_gap / self.fps) if self.fps else float(self.max_gap)
        ff = self.frame_fps or 1.0
        for p in pts:
            if cur:
                prev = cur[-1]
                dt_s = (p[0] - prev[0]) / ff
                d = float(np.hypot(p[1] - prev[1], p[2] - prev[2]))
                too_gap = dt_s > max_gap_s + 1e-9
                too_fast = False
                if self.fps and not too_gap and dt_s > 0:
                    u = float(prev[4] or 0.0) + float(p[4] or 0.0) if len(prev) > 4 and len(p) > 4 else 0.0
                    too_fast = (d - u) / dt_s > self.max_speed
                if too_gap or too_fast:
                    segs.append(cur); cur = []
                    if too_fast:
                        raw_rej += 1
            cur.append(p)
        if cur:
            segs.append(cur)
        return pts, [s for s in segs if len(s) >= 2], raw_rej

    def distance_m(self, role: str, track_id: int, deadband_mps: Optional[float] = None) -> Optional[dict]:
        """Metres run, from CALIBRATED points only. None when there is not enough calibrated evidence.
        `is_lower_bound` is True whenever calibrated coverage is incomplete, segments were split, or sampling was sparse.
        Speed is integrated from window least-squares slopes over each segment's own time cells (never across gaps or
        jumps); position uncertainty allowance keeps jitter from splitting clean tracks; dead-band removes standing jitter."""
        key = (role, track_id); total = len(self.trajectories.get(key, []))
        pts, segs, raw_rej = self._segments(key)
        if len(pts) < 2 or not segs:
            return None
        dist, rejected, gaps, dead = 0.0, raw_rej, 0, 0
        use_dead = bool(deadband_mps and self.fps)
        ff = self.frame_fps or 1.0
        window_s = max(0.5, 2.0 / self.fps) if self.fps else 0.5
        for seg in segs:
            f = np.array([p[0] for p in seg], dtype=float); t = f / ff
            xy = np.array([[p[1], p[2]] for p in seg], dtype=float); n = len(seg)
            # Cell boundaries half-way between consecutive sample times. The first cell starts at the first observed
            # sample (we do not invent motion before first sight); the last extends by half a local sampling interval.
            cb = np.empty(n + 1)
            cb[1:-1] = 0.5 * (t[:-1] + t[1:])
            cb[0] = t[0]; cb[-1] = t[-1] + 0.5 * (t[-1] - t[-2])
            for i in range(n):
                dt_cell = float(cb[i + 1] - cb[i])
                if dt_cell <= 0:
                    continue
                v = self._window_slope(t, xy, t[i] - window_s / 2.0, t[i] + window_s / 2.0)
                sp = float(np.linalg.norm(v))
                if self.fps and sp > self.max_speed:
                    rejected += 1; continue
                if use_dead:
                    # standing check over a wider window reduces false "moving" verdicts from tracker noise
                    dv = self._window_slope(t, xy, t[i] - max(window_s, 0.8), t[i] + max(window_s, 0.8))
                    if float(np.linalg.norm(dv)) < deadband_mps:
                        dead += 1; continue
                dist += sp * dt_cell
            gaps += sum(1 for k in range(1, n) if int(f[k] - f[k - 1]) > 1)
        coverage = len(pts) / max(total, 1)
        sparse_stride = bool(self.fps and self.frame_fps and self.frame_fps > self.fps * 1.01)
        return {"distance_m": round(dist, 2), "calibrated_points": len(pts), "total_points": total,
                "coverage": round(coverage, 3),
                "is_lower_bound": bool(coverage < 0.999 or len(segs) > 1 or gaps > 0 or sparse_stride),
                "rejected_implausible_steps": rejected, "plausibility_filter": bool(self.fps),
                "deadband_mps": deadband_mps if use_dead else None, "steps_below_deadband": dead,
                "note": "estimate from calibrated points only" + ("" if self.fps else "; fps unknown: no plausibility filter")
                        + ("" if not deadband_mps or self.fps else "; dead-band needs fps and was NOT applied (standing jitter inflates distance)")
                        + (f"; movement slower than {deadband_mps:g} m/s counted as standing" if use_dead else "")}

    def speed_samples(self, role: str, track_id: int, window_s: float = 0.5):
        """Windowed speeds (m/s) from CALIBRATED points: ([(frame, v_mps)], n_rejected_implausible). None without fps."""
        if not self.fps:
            return None
        pts, segs, _ = self._segments((role, track_id))
        out, rejected = [], 0
        for seg in segs:
            f = np.array([p[0] for p in seg], dtype=float); t = f / self.frame_fps
            xy = np.array([[p[1], p[2]] for p in seg], dtype=float)
            j = 0
            for i in range(len(seg)):
                while j < len(seg) and (t[j] - t[i]) < window_s - 1e-9:
                    j += 1
                if j >= len(seg):
                    break
                v = float(np.linalg.norm(self._window_slope(t, xy, t[i], t[j])))
                if v > self.max_speed:
                    rejected += 1
                else:
                    out.append((int(f[i]), v))
        return out, rejected

    def speed_stats(self, role: str, track_id: int, window_s: float = 0.5) -> Optional[dict]:
        """Average/maximum speed in km/h from CALIBRATED points; requires a known frame rate. None otherwise."""
        r = self.speed_samples(role, track_id, window_s)
        if r is None or not r[0]:
            return None
        speeds = [v for _, v in r[0]]
        return {"avg_kmh": round(float(np.mean(speeds)) * 3.6, 2), "max_kmh": round(float(np.max(speeds)) * 3.6, 2),
                "n_samples": len(speeds), "rejected_implausible": r[1], "window_s": window_s,
                "note": "calibrated points only; max speed is noise-sensitive"}

    # ------------------------------------------------------------------ persistence
    STATE_VERSION = 1

    def export_state(self) -> dict:
        """JSON-safe state sufficient to rebuild every statistic / heatmap without re-running the video."""
        from .metric_types import jsonable
        return jsonable({
            "version": self.STATE_VERSION, "fps": self.fps, "frame_fps": self.frame_fps, "image_shape": list(self.shape),
            "pitch": {"length": self.pitch.length, "width": self.pitch.width, "assumed": self.pitch.dimensions_assumed},
            "frames_processed": self.frames_processed, "status_counts": self.status_counts, "ball_counts": self.ball_counts,
            "calibration_frames": self.calibration_frames, "scene_cuts": self.scene_cuts, "ball_track": self.ball_track,
            "track_info": {f"{r}:{i}": v for (r, i), v in self.track_info.items()},
            "trajectories": {f"{r}:{i}": pts for (r, i), pts in self.trajectories.items()}})

    @classmethod
    def from_state(cls, state: dict, team_assigner=None, **kw) -> "TacticalAnalyzer":
        if state.get("version") != cls.STATE_VERSION:
            raise ValueError(f"unsupported analysis state version {state.get('version')!r}")
        pc = state["pitch"]
        a = cls(tuple(state["image_shape"]), state["fps"], team_assigner, PitchModel(pc["length"], pc["width"], pc["assumed"]), frame_fps=state.get("frame_fps"), **kw)
        a.frames_processed = int(state["frames_processed"]); a.status_counts = dict(state["status_counts"])
        a.ball_counts = dict(state["ball_counts"]); a.calibration_frames = dict(state["calibration_frames"])
        a.scene_cuts = [int(x) for x in state["scene_cuts"]]; a.ball_track = [tuple(x) for x in state["ball_track"]]
        split = lambda k: (k.rsplit(":", 1)[0], int(k.rsplit(":", 1)[1]))
        a.track_info = {split(k): v for k, v in state["track_info"].items()}
        a.trajectories = {split(k): [tuple(p) for p in pts] for k, pts in state["trajectories"].items()}
        return a

    def snapshot(self) -> dict:
        """JSON-safe summary for the dashboard / reports."""
        return {"pitch_m": [self.pitch.length, self.pitch.width], "pitch_dimensions_assumed": self.pitch.dimensions_assumed,
                "frames_processed": self.frames_processed, "point_status_counts": dict(self.status_counts),
                "trajectories": {f"{r}:{i}": [[int(p[0]), round(p[1], 2), round(p[2], 2), p[3]] for p in pts]
                                 for (r, i), pts in self.trajectories.items()}}


# ---------------------------------------------------------------------------------------- rendering
BG, LINE, CYAN, WHITE = (32, 18, 11), (120, 140, 150), (238, 211, 34), (235, 235, 235)
TEAM_COLORS = {TEAM_1: (70, 40, 150), TEAM_2: (230, 230, 230), UNKNOWN: (150, 150, 150)}


def render_tactical_frame(tf: TacticalFrame, px_per_m: float = 9.0, margin: int = 36, team_colors: Optional[dict] = None,
                          show_ids: bool = True) -> np.ndarray:
    """Quick-look rendering (OpenCV). The interactive map arrives with the Flask dashboard in Phase 6.
    Calibrated = filled marker; approximate = hollow marker with '*' and an uncertainty ring; unavailable = not drawn."""
    colors = {**TEAM_COLORS, **(team_colors or {})}
    L, W = tf.pitch_m; pm = PitchModel(L, W)
    w, h = int(L * px_per_m) + 2 * margin, int(W * px_per_m) + 2 * margin + 28
    img = np.full((h, w, 3), BG, np.uint8)
    P = lambda x, y: (int(margin + x * px_per_m), int(margin + 28 + y * px_per_m))
    seg, circles, arcs = pm.drawing()
    for a, b, c, d in seg:
        cv2.line(img, P(a, b), P(c, d), LINE, 1, cv2.LINE_AA)
    for cx, cy, r in circles:
        cv2.circle(img, P(cx, cy), max(1, int(r * px_per_m)), LINE, 1, cv2.LINE_AA)
    for cx, cy, r, a0, a1 in arcs:
        cv2.ellipse(img, P(cx, cy), (int(r * px_per_m),) * 2, 0, a0, a1, LINE, 1, cv2.LINE_AA)
    cal = tf.calibration; st = cal["status"]
    banner = {"calibrated": f"CALIBRATED  confidence {cal['confidence']}",
              "approximate": f"APPROXIMATE  confidence {cal['confidence']} - positions approximate",
              "uncalibrated": "NOT CALIBRATED - positions unavailable"}[st]
    cv2.putText(img, banner, (margin, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, CYAN if st == "calibrated" else (60, 170, 255), 1, cv2.LINE_AA)
    for p in tf.points:
        if p.pitch_xy is None:
            continue
        c = (255, 230, 40) if p.role == "referee" else (90, 200, 100) if p.role == "goalkeeper" else colors.get(p.team, colors[UNKNOWN])
        pos = P(*p.pitch_xy)
        if p.status == PT_CAL:
            cv2.circle(img, pos, 7, c, -1, cv2.LINE_AA); cv2.circle(img, pos, 7, (20, 20, 20), 1, cv2.LINE_AA)
        else:
            if p.uncertainty_m:
                cv2.circle(img, pos, max(8, int(p.uncertainty_m * px_per_m)), c, 1, cv2.LINE_AA)
            cv2.circle(img, pos, 6, c, 2, cv2.LINE_AA)
        if show_ids:
            cv2.putText(img, f"{p.track_id}{'*' if p.status != PT_CAL else ''}", (pos[0] + 8, pos[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, WHITE, 1, cv2.LINE_AA)
    b = tf.ball
    if b and b["pitch_xy"] is not None:
        pos = P(*b["pitch_xy"]); cv2.circle(img, pos, 4, (60, 220, 255), -1, cv2.LINE_AA); cv2.circle(img, pos, 5, (0, 0, 0), 1, cv2.LINE_AA)
    return img
