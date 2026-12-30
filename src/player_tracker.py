"""Multi-object tracking for people (players / goalkeepers / referees).

Backends
  * "ultralytics-botsort" / "ultralytics-bytetrack": thin adapters over the proven Ultralytics
    implementations (UNTESTED in the dev sandbox - Ultralytics was not installable there).
  * "builtin": ByteTrack-style two-stage association + Kalman + camera-motion compensation +
    appearance-assisted recovery of lost tracks + explicit identity-uncertainty reporting.
  * "auto": Ultralytics BoT-SORT if importable, otherwise builtin. The backend used is always reported.

One tracker instance per ROLE: players, goalkeepers and referees never share ID spaces.
"""
from __future__ import annotations
import inspect
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import List, Optional, Sequence
import numpy as np
from scipy.optimize import linear_sum_assignment

from .detections import Detection, iou_matrix
from .kalman import KalmanBoxFilter, xyxy_to_xyah, xyah_to_xyxy
from .camera_motion import CameraMotion


@dataclass
class TrackerConfig:
    high_thresh: float = 0.5
    low_thresh: float = 0.1
    new_track_thresh: float = 0.6
    min_hits: int = 3                 # detections needed before a track is confirmed and gets a public ID
    max_lost: int = 30                # frames a lost track is kept for re-identification
    match_thresh: float = 0.7         # max cost, stage 1
    low_match_thresh: float = 0.5     # max cost, stage 2 (low-score detections)
    tentative_match_thresh: float = 0.7
    appearance_thresh: float = 0.25   # Hellinger distance below which appearance is trusted
    gate_k: float = 1.0               # centre-distance gate in track heights (grows while lost)
    ambiguity_margin: float = 0.10    # best-vs-second-best cost gap below which a match is "ambiguous"
    feature_momentum: float = 0.9
    appearance_weight: float = 0.3    # weight of appearance in cost for recently-seen tracks


@dataclass
class TrackOutput:
    track_id: int
    role: str
    box: np.ndarray
    score: float
    id_confidence: Optional[float]    # None = backend cannot provide it ("unavailable")
    ambiguous: bool                   # association this frame was not clearly decided
    recovered: bool                   # re-linked after being lost within the last few frames
    hits: int
    age: int

    def to_dict(self):
        return {"track_id": self.track_id, "role": self.role, "box": [round(float(v), 2) for v in self.box],
                "score": round(float(self.score), 3),
                "id_confidence": None if self.id_confidence is None else round(float(self.id_confidence), 3),
                "ambiguous": self.ambiguous, "recovered": self.recovered}


class _Track:
    TENTATIVE, TRACKED, LOST = "tentative", "tracked", "lost"
    _kf = KalmanBoxFilter()

    def __init__(self, det: Detection, frame_idx: int):
        self.mean, self.cov = self._kf.initiate(xyxy_to_xyah(det.box))
        self.state = self.TENTATIVE
        self.public_id: Optional[int] = None
        self.hits = 1; self.age = 1; self.tsu = 0
        self.score = det.score
        self.feature = None if det.overlapped else (None if det.feature is None else det.feature.copy())
        self.id_confidence = 1.0
        self.ambiguous = False
        self.recovered_at = -10**9
        self.start_frame = frame_idx

    @property
    def box(self): return xyah_to_xyxy(self.mean)

    def predict(self):
        if self.state != self.TRACKED:
            self.mean[7] = 0                       # do not extrapolate height growth while lost
        self.mean, self.cov = self._kf.predict(self.mean, self.cov)
        self.age += 1; self.tsu += 1

    def apply_camera(self, cm: CameraMotion):
        L = cm.matrix[:, :2]
        self.mean[:2] = L @ self.mean[:2] + cm.matrix[:, 2]
        self.mean[4:6] = L @ self.mean[4:6]
        self.mean[3] *= cm.scale

    def update(self, det: Detection, momentum: float, trust_feature: bool):
        self.mean, self.cov = self._kf.update(self.mean, self.cov, xyxy_to_xyah(det.box))
        self.score = det.score; self.hits += 1; self.tsu = 0
        if det.feature is not None and trust_feature and not det.overlapped:
            if self.feature is None:
                self.feature = det.feature.copy()
            else:
                f = momentum * self.feature + (1 - momentum) * det.feature
                self.feature = f / (np.linalg.norm(f) + 1e-9)


class ByteTrackLike:
    def __init__(self, role: str, cfg: Optional[TrackerConfig] = None):
        self.role, self.cfg = role, cfg or TrackerConfig()
        self.tracks: List[_Track] = []
        self._next_id = 1
        self.frame_idx = -1
        self.backend = "builtin"

    def reset(self):
        """Drop all tracks (e.g. after a camera cut). Public IDs are never reused."""
        self.tracks = []

    # ---- cost construction -------------------------------------------------
    def _cost(self, tracks, dets, use_appearance):
        tb = np.array([t.box for t in tracks]); db = np.array([d.box for d in dets])
        cost = 1.0 - iou_matrix(tb, db)
        if not use_appearance:
            return cost, cost
        tc = (tb[:, :2] + tb[:, 2:]) / 2; dc = (db[:, :2] + db[:, 2:]) / 2
        dist = np.linalg.norm(tc[:, None] - dc[None], axis=-1)
        th = tb[:, 3] - tb[:, 1]
        tsu = np.array([t.tsu for t in tracks], float)
        gate = self.cfg.gate_k * th * (0.5 + 0.3 * np.minimum(tsu, 20))
        near = dist < gate[:, None]
        fused = cost.copy()
        for i, t in enumerate(tracks):
            if t.feature is None:
                continue
            recent = t.tsu <= 2                       # spatial prediction is trustworthy
            for j, d in enumerate(dets):
                if d.feature is None or d.overlapped or not near[i, j]:
                    continue
                e = float(np.sqrt(np.clip(1 - np.dot(t.feature, d.feature), 0, 1)))
                if recent:
                    # Spatial evidence stays dominant; appearance only re-weights overlapping candidates.
                    if cost[i, j] < 1.0:
                        fused[i, j] = (1 - self.cfg.appearance_weight) * cost[i, j] + self.cfg.appearance_weight * min(e / 0.5, 1.0)
                elif e <= self.cfg.appearance_thresh:
                    # Long-lost track: IoU of a stale prediction is meaningless, trust distinctive appearance.
                    fused[i, j] = min(cost[i, j], 0.5 + e)
        # hard spatial gate for lost tracks: far-away pairs can never match
        fused[~near & (tsu[:, None] > 1)] = 1.0
        return fused, cost

    @staticmethod
    def _assign(cost, thresh):
        if cost.size == 0:
            return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
        big = np.where(cost > thresh, 1e6, cost)
        r, c = linear_sum_assignment(big)
        matches = [(i, j) for i, j in zip(r, c) if cost[i, j] <= thresh]
        mi, mj = {m[0] for m in matches}, {m[1] for m in matches}
        return matches, [i for i in range(cost.shape[0]) if i not in mi], [j for j in range(cost.shape[1]) if j not in mj]

    def _margins(self, cost, matches):
        """Gap between the chosen cost and the best alternative in the same row/column."""
        out = {}
        for i, j in matches:
            alt = np.r_[np.delete(cost[i], j), np.delete(cost[:, j], i)]
            alt = alt[alt < 0.95]
            out[(i, j)] = (alt.min() - cost[i, j]) if len(alt) else np.inf
        return out

    # ---- main update --------------------------------------------------------
    def update(self, dets: Sequence[Detection], frame_idx: int,
               camera_motion: Optional[CameraMotion] = None, frame=None) -> List[TrackOutput]:
        cfg = self.cfg
        self.frame_idx = frame_idx
        dets = [d for d in dets if d.role == self.role]
        for t in self.tracks:
            t.predict()
            if camera_motion is not None and camera_motion.reliable:
                t.apply_camera(camera_motion)
        high = [d for d in dets if d.score >= cfg.high_thresh]
        low = [d for d in dets if cfg.low_thresh <= d.score < cfg.high_thresh]

        confirmed = [t for t in self.tracks if t.state in (_Track.TRACKED, _Track.LOST)]
        tentative = [t for t in self.tracks if t.state == _Track.TENTATIVE]
        for t in self.tracks:
            t.ambiguous = False

        # Stage 1: confirmed (tracked + lost) vs high-score detections, appearance-assisted
        unmatched_high = list(range(len(high)))
        unmatched_conf = list(range(len(confirmed)))
        if confirmed and high:
            fused, raw = self._cost(confirmed, high, use_appearance=True)
            matches, ut, ud = self._assign(fused, cfg.match_thresh)
            margins = self._margins(fused, matches)
            for i, j in matches:
                t, d = confirmed[i], high[j]
                was_lost = t.state == _Track.LOST
                amb = margins[(i, j)] < cfg.ambiguity_margin or d.overlapped
                t.update(d, cfg.feature_momentum, trust_feature=not amb)
                t.state = _Track.TRACKED
                if amb:
                    t.ambiguous = True
                    t.id_confidence = max(0.0, t.id_confidence * 0.9)
                else:
                    t.id_confidence = min(1.0, t.id_confidence + 0.02)
                if was_lost:
                    t.recovered_at = frame_idx
                    t.id_confidence *= 0.85 if raw[i, j] > cfg.match_thresh else 0.95
            unmatched_conf = ut; unmatched_high = ud

        # Stage 2: still-unmatched TRACKED tracks vs low-score detections (IoU only)
        rem_tracked = [confirmed[i] for i in unmatched_conf if confirmed[i].state == _Track.TRACKED]
        rem_lost = [confirmed[i] for i in unmatched_conf if confirmed[i].state == _Track.LOST]
        if rem_tracked and low:
            c = 1.0 - iou_matrix(np.array([t.box for t in rem_tracked]), np.array([d.box for d in low]))
            matches, ut, _ = self._assign(c, cfg.low_match_thresh)
            for i, j in matches:
                rem_tracked[i].update(low[j], cfg.feature_momentum, trust_feature=False)
                rem_tracked[i].state = _Track.TRACKED
            rem_tracked = [rem_tracked[i] for i in ut]

        # Stage 3: tentative tracks vs leftover high detections
        left_dets = [high[j] for j in unmatched_high]
        if tentative and left_dets:
            c = 1.0 - iou_matrix(np.array([t.box for t in tentative]), np.array([d.box for d in left_dets]))
            matches, ut, ud = self._assign(c, cfg.tentative_match_thresh)
            for i, j in matches:
                tentative[i].update(left_dets[j], cfg.feature_momentum, trust_feature=True)
            for i in ut:
                tentative[i].state = "removed"
            left_dets = [left_dets[j] for j in ud]
        else:
            for t in tentative:
                t.state = "removed"                 # tentative track missed a frame: discard (no ID burned)

        # Confirm tentative tracks that have enough consecutive hits -> assign public ID now
        for t in self.tracks:
            if t.state == _Track.TENTATIVE and t.hits >= cfg.min_hits:
                t.state = _Track.TRACKED; t.public_id = self._next_id; self._next_id += 1

        # Unmatched confirmed tracks become lost
        for t in rem_tracked:
            t.state = _Track.LOST
        for t in self.tracks:
            if t.state == _Track.LOST and t.tsu > cfg.max_lost:
                t.state = "removed"

        # Spawn new tentative tracks from unmatched, confident detections
        for d in left_dets:
            if d.score >= cfg.new_track_thresh:
                self.tracks.append(_Track(d, frame_idx))
        self.tracks = [t for t in self.tracks if t.state != "removed"]

        return [TrackOutput(t.public_id, self.role, t.box, t.score, t.id_confidence, t.ambiguous,
                            frame_idx - t.recovered_at <= 5, t.hits, t.age)
                for t in self.tracks if t.state == _Track.TRACKED and t.tsu == 0 and t.public_id is not None]


# ---------------- Ultralytics adapter (proven implementations) ------------------
class _UltraResults:
    """Minimal container exposing the attributes Ultralytics trackers read."""
    def __init__(self, xyxy, conf, cls):
        self.xyxy = np.asarray(xyxy, float).reshape(-1, 4); self.conf = np.asarray(conf, float)
        self.cls = np.asarray(cls, float)
        x1, y1, x2, y2 = self.xyxy.T if len(self.xyxy) else (np.array([]),) * 4
        self.xywh = np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], 1) if len(self.xyxy) else np.zeros((0, 4))
    def __len__(self): return len(self.conf)
    def __getitem__(self, idx):
        return _UltraResults(self.xyxy[idx], self.conf[idx], self.cls[idx])


def _scaled_track_buffer(track_buffer: int, fps: float, reference_fps: float = 30.0) -> int:
    """Frames a lost track survives, scaled by video fps.

    Older Ultralytics versions did this inside the tracker (`max_time_lost = frame_rate / 30 * track_buffer`).
    Ultralytics 8.4.x removed the `frame_rate` argument and uses `track_buffer` as a plain frame count, so the
    scaling is done here to keep the same behaviour on every version.
    """
    try:
        fps = float(fps)
    except (TypeError, ValueError):
        fps = reference_fps
    if not (fps > 0):
        fps = reference_fps
    return max(1, int(round(fps / reference_fps * int(track_buffer))))


def _accepts_frame_rate(tracker_cls) -> bool:
    """True if the tracker class constructor really declares a `frame_rate` parameter (checked, not assumed)."""
    try:
        params = inspect.signature(tracker_cls.__init__).parameters
    except (TypeError, ValueError):                                       # pragma: no cover
        return False
    return "frame_rate" in params


class UltralyticsTracker:
    """Thin adapter over Ultralytics BoT-SORT / ByteTrack.

    Compatible with both constructor signatures:
      * Ultralytics <= 8.3.x : Tracker(args, frame_rate=30)
      * Ultralytics >= 8.4.x : Tracker(args)  (verified for 8.4.229: no `frame_rate`; `track_buffer` = frames)
    The accepted signature is detected with `inspect`, never guessed.
    id_confidence / ambiguity are not provided by these trackers and are reported as unavailable."""
    def __init__(self, role: str, cfg: Optional[TrackerConfig] = None, kind: str = "botsort", fps: float = 25.0):
        try:
            from ultralytics.trackers.byte_tracker import BYTETracker
            from ultralytics.trackers.bot_sort import BOTSORT
        except ImportError as e:                                         # only a genuine ImportError means "unavailable"
            # Any other exception (RuntimeError, OSError, ...) propagates unchanged: it is a real fault, not a
            # missing package, and must never trigger a silent fallback in backend="auto".
            raise ImportError("Ultralytics is not installed or failed to import. "
                              "Run: pip install ultralytics  (original error: %s)" % e) from e
        cfg = cfg or TrackerConfig()
        tracker_cls = BOTSORT if kind == "botsort" else BYTETracker
        legacy = _accepts_frame_rate(tracker_cls)
        # Legacy trackers scale track_buffer by frame_rate themselves; new ones need it pre-scaled.
        buffer = cfg.max_lost if legacy else _scaled_track_buffer(cfg.max_lost, fps)
        args = SimpleNamespace(tracker_type=kind, track_high_thresh=cfg.high_thresh, track_low_thresh=cfg.low_thresh,
                               new_track_thresh=cfg.new_track_thresh, track_buffer=buffer,
                               match_thresh=cfg.match_thresh, fuse_score=True,
                               gmc_method="sparseOptFlow", proximity_thresh=0.5, appearance_thresh=0.25,
                               with_reid=False, model="auto")
        self.role, self.backend = role, f"ultralytics-{kind}"
        self.track_buffer_frames = buffer
        self.impl = tracker_cls(args, frame_rate=int(round(fps))) if legacy else tracker_cls(args)
        # The library may restart its own ID counter in reset(), so its IDs are never published directly.
        self._public_ids: dict = {}                                        # library ID -> public ID, current shot only
        self._next_public_id = 1                                           # survives reset(): never reused

    def reset(self):                                                        # pragma: no cover
        try:
            self.impl.reset()
        except Exception:
            pass
        self._public_ids.clear()                                            # the next library ID 1 is a new person

    def _public_id(self, library_id: int) -> int:
        public = self._public_ids.get(library_id)
        if public is None:
            public = self._public_ids[library_id] = self._next_public_id
            self._next_public_id += 1
        return public

    def update(self, dets, frame_idx, camera_motion=None, frame=None):    # pragma: no cover
        d = [x for x in dets if x.role == self.role]
        res = _UltraResults([x.box for x in d], [x.score for x in d], [0] * len(d))
        out = self.impl.update(res, frame)
        return [TrackOutput(self._public_id(int(r[4])), self.role, r[:4].copy(), float(r[5]), None, False, False, 0, 0) for r in out]


def create_person_tracker(role: str, backend: str = "auto", cfg: Optional[TrackerConfig] = None, fps: float = 25.0):
    if backend == "builtin":
        return ByteTrackLike(role, cfg)
    if backend in ("auto", "ultralytics-botsort", "ultralytics-bytetrack"):
        kind = "bytetrack" if backend.endswith("bytetrack") else "botsort"
        try:
            return UltralyticsTracker(role, cfg, kind, fps)
        except ImportError:
            if backend != "auto":
                raise
            return ByteTrackLike(role, cfg)
    raise ValueError(f"unknown tracker backend {backend!r}")
