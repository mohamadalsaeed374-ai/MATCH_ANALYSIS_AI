"""Team identification from jersey colour, evidence-based, with an explicit UNKNOWN state.

Method
  1. Per detection: take the torso crop, discard grass-coloured pixels, take the MEDIAN CIELAB colour.
     Overlapped / ambiguous / low-score detections are not used (mixed colours).
  2. Samples accumulate PER TRACK over many frames (never a single frame). One track = one vote.
  3. Robust 2-cluster fit over track descriptors: multi-start Lloyd iterations with trimmed centre updates.
  4. The split is only accepted if the two colour centres are far apart relative to their spread and
     both clusters hold enough tracks; otherwise every track is UNKNOWN ("teams not distinguishable").
  5. Per-track confidence = temporal consistency of its samples x distance margin.
     Outliers (e.g. a referee or substitute detected as 'player') and tracks with mixed colour histories
     (typical after an ID switch) become UNKNOWN.
Goalkeepers and referees must not be fed to this class."""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional
import cv2
import numpy as np
from .appearance import torso_crop

TEAM_1, TEAM_2, UNKNOWN = "TEAM_1", "TEAM_2", "UNKNOWN"


def bgr_to_lab(bgr) -> np.ndarray:
    """BGR uint8 -> CIELAB in real units (L 0..100, a/b ~ -128..127). Accepts (N,3) or (3,)."""
    a = np.asarray(bgr, np.uint8).reshape(-1, 1, 3)
    lab = cv2.cvtColor(a, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    lab[:, 0] *= 100.0 / 255.0; lab[:, 1:] -= 128.0
    return lab[0] if lab.shape[0] == 1 else lab


def lab_to_hex(lab) -> str:
    l, a, b = lab
    px = np.array([[[l * 255 / 100, a + 128, b + 128]]]).clip(0, 255).astype(np.uint8)
    B, G, R = cv2.cvtColor(px, cv2.COLOR_LAB2BGR)[0, 0]
    return "#%02x%02x%02x" % (R, G, B)


# Default colour hints (burgundy / white) used ONLY to decide which cluster is called Team 1 vs Team 2.
BURGUNDY_LAB = bgr_to_lab([40, 20, 110])
WHITE_LAB = bgr_to_lab([235, 235, 235])


def torso_sample(frame, box, min_pixels: int = 40, min_keep_fraction: float = 0.0):
    """Median LAB of non-grass torso pixels, or None when there is not enough evidence."""
    crop = torso_crop(frame, box)
    if crop is None:
        return None
    h, s, _ = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    keep = ~((h > 30) & (h < 90) & (s > 60))                   # drop grass-green
    if int(keep.sum()) < min_pixels or float(keep.mean()) < min_keep_fraction:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[keep].astype(float)
    med = np.median(lab, axis=0); med[0] *= 100.0 / 255.0; med[1:] -= 128.0
    return med


@dataclass
class TeamAssignment:
    label: str                 # TEAM_1 | TEAM_2 | UNKNOWN
    confidence: float          # 0..1 (0 for UNKNOWN)
    n_samples: int
    reason: str                # why UNKNOWN, or "ok"

    def to_dict(self):
        return {"label": self.label, "confidence": round(self.confidence, 3), "n_samples": self.n_samples, "reason": self.reason}


@dataclass
class TeamModel:
    centers: Dict[str, np.ndarray]
    separation: float          # CIELAB distance between the two team colours
    spread: Dict[str, float]
    n_tracks: Dict[str, int]
    hint_matched: bool

    def to_dict(self):
        return {"colors": {k: lab_to_hex(v) for k, v in self.centers.items()},
                "separation_deltaE": round(self.separation, 1),
                "spread": {k: round(v, 1) for k, v in self.spread.items()},
                "tracks_per_team": self.n_tracks, "hint_matched": self.hint_matched}


def _two_means(X: np.ndarray, rng, restarts: int = 8, iters: int = 30, trim: float = 0.85):
    best = None
    n = len(X)
    # deterministic farthest-pair start + random k-means++ starts
    d = np.linalg.norm(X[:, None] - X[None], axis=-1)
    i, j = np.unravel_index(d.argmax(), d.shape)
    starts = [np.array([X[i], X[j]])]
    for _ in range(restarts - 1):
        a = X[rng.integers(n)]; p = np.linalg.norm(X - a, axis=1) ** 2 + 1e-9
        starts.append(np.array([a, X[rng.choice(n, p=p / p.sum())]]))
    for C in starts:
        C = C.copy()
        for _ in range(iters):
            dist = np.linalg.norm(X[:, None] - C[None], axis=-1); lab = dist.argmin(1)
            newC = C.copy()
            for k in (0, 1):
                m = lab == k
                if m.sum() == 0:
                    break
                pts, dk = X[m], dist[m, k]
                keep = dk <= np.quantile(dk, trim)                  # trimmed update: outliers don't drag centres
                newC[k] = pts[keep].mean(0)
            if np.allclose(newC, C, atol=1e-3):
                break
            C = newC
        dist = np.linalg.norm(X[:, None] - C[None], axis=-1); lab = dist.argmin(1)
        cost = np.sort(dist[np.arange(n), lab])[: max(1, int(trim * n))].sum()
        if best is None or cost < best[0]:
            best = (cost, C, lab)
    return best[1], best[2]


class TeamAssigner:
    def __init__(self, min_samples: int = 6, max_samples: int = 80, min_tracks: int = 4,
                 min_cluster_tracks: int = 2, min_separation: float = 18.0, min_sep_ratio: float = 2.0,
                 confidence_threshold: float = 0.7, outlier_factor: float = 3.5, min_score: float = 0.5, seed: int = 0,
                 min_keep_fraction: float = 0.6):
        self.min_samples, self.min_tracks, self.min_cluster_tracks = min_samples, min_tracks, min_cluster_tracks
        self.min_separation, self.min_sep_ratio = min_separation, min_sep_ratio
        self.confidence_threshold, self.outlier_factor, self.min_score = confidence_threshold, outlier_factor, min_score
        if max_samples < 2 * min_samples:
            raise ValueError('max_samples must be at least 2 * min_samples')
        self.max_samples = max_samples
        self.min_keep_fraction = min_keep_fraction
        self.samples: Dict[int, list] = defaultdict(list)
        self.excluded: Dict[int, str] = {}
        self._seen: Dict[int, int] = defaultdict(int)
        self._step: Dict[int, int] = defaultdict(lambda: 1)
        self.team_names = {TEAM_1: "Team 1", TEAM_2: "Team 2"}
        self.model: Optional[TeamModel] = None
        self.model_status = "not fitted"
        self._assign: Dict[int, TeamAssignment] = {}
        self._rng = np.random.default_rng(seed)

    # ---- evidence collection ----
    def add_observation(self, track_id: int, frame, box, score: float = 1.0, ambiguous: bool = False) -> bool:
        if ambiguous or score < self.min_score:
            return False
        s = torso_sample(frame, box, min_keep_fraction=self.min_keep_fraction)
        if s is None:
            return False
        return self._store(track_id, s)

    def _store(self, track_id: int, sample) -> bool:
        """Keep samples spread over the whole track."""
        n = self._seen[track_id]
        self._seen[track_id] = n + 1
        if n % self._step[track_id]:
            return False
        buf = self.samples[track_id]
        if len(buf) >= self.max_samples:
            buf[:] = buf[::2]
            self._step[track_id] *= 2
            if n % self._step[track_id]:
                return False
        buf.append(sample)
        return True
        return True

    def exclude(self, track_id: int, reason: str):
        """Keep an unreliable track out of the fit; it stays UNKNOWN."""
        self.excluded[track_id] = reason

    # ---- naming ----
    def set_team_name(self, label: str, name: str):
        if label not in self.team_names:
            raise ValueError("label must be TEAM_1 or TEAM_2")
        name = (name or "").strip()
        if not name:
            raise ValueError("team name cannot be empty")
        self.team_names[label] = name[:40]

    def display_name(self, label: str) -> str:
        return self.team_names.get(label, "UNKNOWN")

    # ---- fitting ----
    def fit(self) -> Optional[TeamModel]:
        self._assign = {}; self.model = None
        ids = [t for t, s in self.samples.items() if len(s) >= self.min_samples and t not in self.excluded]
        for t, why in self.excluded.items():
            self._assign[t] = TeamAssignment(UNKNOWN, 0.0, len(self.samples.get(t, ())), why)
        for t, s in self.samples.items():
            if t not in ids and t not in self.excluded:
                self._assign[t] = TeamAssignment(UNKNOWN, 0.0, len(s), f"too few samples (<{self.min_samples})")
        if len(ids) < self.min_tracks:
            self.model_status = f"not enough tracks with evidence ({len(ids)} < {self.min_tracks})"
            for t in ids:
                self._assign[t] = TeamAssignment(UNKNOWN, 0.0, len(self.samples[t]), self.model_status)
            return None
        X = np.array([np.median(np.array(self.samples[t]), axis=0) for t in ids])
        C, lab = _two_means(X, self._rng)
        counts = [int((lab == k).sum()) for k in (0, 1)]
        dist = np.linalg.norm(X[:, None] - C[None], axis=-1)
        spread = [float(np.median(dist[lab == k, k])) if counts[k] else 0.0 for k in (0, 1)]
        sep = float(np.linalg.norm(C[0] - C[1]))
        ratio = sep / (spread[0] + spread[1] + 4.0)
        reason = None
        if min(counts) < self.min_cluster_tracks:
            reason = f"one colour group has only {min(counts)} track(s): not a team"
        elif sep < self.min_separation:
            reason = f"team colours not distinguishable (distance {sep:.1f} < {self.min_separation})"
        elif ratio < self.min_sep_ratio:
            reason = f"colour groups overlap too much (separation/spread {ratio:.2f})"
        if reason:
            self.model_status = reason
            for t in ids:
                self._assign[t] = TeamAssignment(UNKNOWN, 0.0, len(self.samples[t]), reason)
            return None

        # order the clusters: which is Team 1 / Team 2 (burgundy / white hints, else arbitrary)
        direct = np.linalg.norm(C[0] - BURGUNDY_LAB) + np.linalg.norm(C[1] - WHITE_LAB)
        swap = np.linalg.norm(C[1] - BURGUNDY_LAB) + np.linalg.norm(C[0] - WHITE_LAB)
        order = (0, 1) if direct <= swap else (1, 0)
        hint_ok = min(direct, swap) < 70.0
        labels = {order[0]: TEAM_1, order[1]: TEAM_2}
        self.model = TeamModel({labels[k]: C[k] for k in (0, 1)}, sep,
                               {labels[k]: spread[k] for k in (0, 1)}, {labels[k]: counts[k] for k in (0, 1)}, hint_ok)
        self.model_status = "ok"
        scale = [max(spread[k], 6.0) for k in (0, 1)]
        for idx, t in enumerate(ids):
            k = int(lab[idx]); o = 1 - k
            d_own, d_other = dist[idx, k], dist[idx, o]
            samp = np.array(self.samples[t])
            sd = np.linalg.norm(samp[:, None] - C[None], axis=-1)
            consistency = float((sd.argmin(1) == k).mean())
            margin = (d_other - d_own) / (d_other + d_own + 1e-9)
            conf = consistency * float(np.clip(2.0 * margin, 0, 1))
            if d_own > self.outlier_factor * scale[k]:
                self._assign[t] = TeamAssignment(UNKNOWN, 0.0, len(samp), "colour is an outlier for both teams")
            elif conf < self.confidence_threshold:
                why = "inconsistent colour over time" if consistency < 0.85 else "colour between the two teams"
                self._assign[t] = TeamAssignment(UNKNOWN, conf, len(samp), why)
            else:
                self._assign[t] = TeamAssignment(labels[k], conf, len(samp), "ok")
        return self.model

    def team_of(self, track_id: int) -> TeamAssignment:
        if track_id in self._assign:
            return self._assign[track_id]
        n = len(self.samples.get(track_id, ()))
        return TeamAssignment(UNKNOWN, 0.0, n, "not fitted yet" if self.model_status == "not fitted" else "no evidence for this track")

    def export_assignments(self) -> dict:
        """JSON-safe final team result (colours, quality, per-track label/confidence/reason, names)."""
        return {"status": self.model_status, "model": self.model.to_dict() if self.model else None, "names": dict(self.team_names),
                "assignments": {str(t): a.to_dict() for t, a in self._assign.items()}}

    def assignments(self) -> Dict[int, TeamAssignment]:
        return dict(self._assign)
