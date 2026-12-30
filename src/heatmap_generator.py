"""Heatmaps from tracked pitch positions (individual, team, time interval, comparison) + PNG rendering.

Honesty rules
  * Only CALIBRATED positions are used by default. APPROXIMATE ones are used only on request and the heatmap is then
    labelled quality='approximate'. Positions of an uncalibrated pitch do not exist, so nothing is drawn from them.
  * Too few samples -> unavailable (grid=None). A sparse noisy blob is never presented as a heatmap.
  * Each sample is splatted as a Gaussian whose width follows the position uncertainty (never narrower than base_sigma).
  * Values are RELATIVE presence (the grid sums to 1), not metres or seconds.
  * Broadcast footage shows only part of the pitch: a heatmap shows where people were SEEN, not where they were.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import math
import numpy as np
import cv2

from .pitch_model import PitchModel
from .metric_types import MEASURED, LOW_CONFIDENCE, UNAVAILABLE
from .team_assigner import UNKNOWN

VISIBILITY_NOTE = ("Broadcast footage shows only part of the pitch: the map shows where people were SEEN, "
                   "not everywhere they were.")


@dataclass
class Heatmap:
    label: str
    grid: Optional[np.ndarray]                 # (ny, nx) normalised to sum 1, or None
    pitch: PitchModel
    cell_m: float
    quality: str                               # calibrated | approximate | unavailable
    n_samples: int = 0
    n_calibrated: int = 0
    n_approximate_used: int = 0
    n_excluded_approximate: int = 0
    n_outside_pitch: int = 0
    frame_range: Optional[Tuple[int, int]] = None
    reason: Optional[str] = None
    notes: List[str] = field(default_factory=list)
    identities: Optional[int] = None
    include_approximate: bool = False

    @property
    def available(self) -> bool:
        return self.grid is not None

    def peak_xy(self):
        if self.grid is None:
            return None
        iy, ix = np.unravel_index(int(self.grid.argmax()), self.grid.shape)
        return ((ix + 0.5) * self.cell_m, (iy + 0.5) * self.cell_m)

    def centroid_xy(self):
        if self.grid is None:
            return None
        ys, xs = np.mgrid[0:self.grid.shape[0], 0:self.grid.shape[1]]
        return (float(((xs + 0.5) * self.cell_m * self.grid).sum()), float(((ys + 0.5) * self.cell_m * self.grid).sum()))

    def zone_shares(self, attack_direction: Optional[int] = None) -> Optional[dict]:
        """Share of presence per pitch third / lane. Thirds follow the absolute pitch axes unless an attack direction
        (+1 = towards x=L, -1 = towards x=0) is supplied, in which case defensive/middle/attacking thirds are added."""
        if self.grid is None:
            return None
        L, W = self.pitch.length, self.pitch.width; ny, nx = self.grid.shape
        xc = (np.arange(nx) + 0.5) * self.cell_m; yc = (np.arange(ny) + 0.5) * self.cell_m
        col = self.grid.sum(0); row = self.grid.sum(1)
        thirds = [float(col[(xc >= a) & (xc < b + (1e-9 if b >= L else 0))].sum()) for a, b in ((0, L / 3), (L / 3, 2 * L / 3), (2 * L / 3, L))]
        lanes = [float(row[(yc >= a) & (yc < b + (1e-9 if b >= W else 0))].sum()) for a, b in ((0, W / 3), (W / 3, 2 * W / 3), (2 * W / 3, W))]
        out = {"x_thirds_low_to_high": thirds, "y_lanes_low_to_high": lanes, "axes": "absolute pitch axes"}
        if attack_direction in (1, -1):
            t = thirds if attack_direction == 1 else thirds[::-1]
            out.update(defensive_third=t[0], middle_third=t[1], attacking_third=t[2])
        return out

    def to_dict(self, include_grid: bool = True, attack_direction: Optional[int] = None) -> dict:
        kind = UNAVAILABLE if not self.available else LOW_CONFIDENCE if self.quality == "approximate" else MEASURED
        d = {"kind": kind, "include_approximate": self.include_approximate, "label": self.label, "available": self.available,
             "quality": self.quality, "reason": self.reason, "n_samples": self.n_samples, "n_calibrated": self.n_calibrated,
             "n_approximate_used": self.n_approximate_used, "n_excluded_approximate": self.n_excluded_approximate,
             "n_outside_pitch": self.n_outside_pitch, "frame_range": list(self.frame_range) if self.frame_range else None,
             "cell_m": self.cell_m, "pitch_m": [self.pitch.length, self.pitch.width],
             "pitch_dimensions_assumed": self.pitch.dimensions_assumed, "identities": self.identities,
             "notes": list(self.notes)}
        if self.grid is not None:
            d["peak_xy"] = [round(v, 2) for v in self.peak_xy()]; d["max_value"] = round(float(self.grid.max()), 6)
            d["centroid_xy"] = [round(v, 2) for v in self.centroid_xy()]
            d["zones"] = self.zone_shares(attack_direction)
            if include_grid:
                d["grid"] = np.round(self.grid, 6).tolist()
        else:
            d["grid"] = None
        return d


def team_of_from_assigner(assigner) -> Callable[[int], str]:
    return (lambda tid: assigner.team_of(tid).label) if assigner is not None else (lambda tid: UNKNOWN)


class HeatmapGenerator:
    def __init__(self, pitch: Optional[PitchModel] = None, cell_m: float = 1.0, base_sigma_m: float = 2.0,
                 max_sigma_m: float = 5.0, min_samples: int = 30, outside_margin_m: float = 3.0):
        self.pitch = pitch or PitchModel(); self.cell_m = cell_m
        self.base_sigma, self.max_sigma, self.min_samples, self.margin = base_sigma_m, max_sigma_m, min_samples, outside_margin_m
        self.nx = int(math.ceil(self.pitch.length / cell_m)); self.ny = int(math.ceil(self.pitch.width / cell_m))

    def _unavailable(self, label, reason, **kw) -> Heatmap:
        return Heatmap(label, None, self.pitch, self.cell_m, "unavailable", reason=reason, notes=[VISIBILITY_NOTE], **kw)

    def build(self, points: Sequence[tuple], label: str = "heatmap", include_approximate: bool = False,
              frame_range: Optional[Tuple[int, int]] = None, identities: Optional[int] = None) -> Heatmap:
        """points: (frame, x, y, status, uncertainty_m)."""
        if frame_range:
            points = [p for p in points if frame_range[0] <= p[0] <= frame_range[1]]
        cal = [p for p in points if p[3] == "calibrated"]
        apx = [p for p in points if p[3] == "approximate"]
        used = cal + (apx if include_approximate else [])
        excluded = 0 if include_approximate else len(apx)
        L, W, m = self.pitch.length, self.pitch.width, self.margin
        inside = [p for p in used if -m <= p[1] <= L + m and -m <= p[2] <= W + m]
        outside = len(used) - len(inside)
        common = dict(n_calibrated=len(cal), n_excluded_approximate=excluded, n_outside_pitch=outside, frame_range=frame_range,
                      identities=identities, include_approximate=bool(include_approximate))
        if len(inside) < self.min_samples:
            hint = (f" ({excluded} approximate samples were excluded; pass include_approximate=True to use them)" if excluded else "")
            return self._unavailable(label, f"only {len(inside)} usable samples (< {self.min_samples}){hint}",
                                     n_samples=len(inside), **common)
        bins: Dict[int, np.ndarray] = {}
        for _, x, y, st, unc in inside:
            sig = min(self.max_sigma, max(self.base_sigma, float(unc) if unc else self.base_sigma))
            k = int(round(sig))
            g = bins.setdefault(k, np.zeros((self.ny, self.nx), np.float32))
            ix = min(self.nx - 1, max(0, int(x / self.cell_m))); iy = min(self.ny - 1, max(0, int(y / self.cell_m)))
            g[iy, ix] += 1.0
        grid = np.zeros((self.ny, self.nx), np.float32)
        for k, g in bins.items():
            grid += cv2.GaussianBlur(g, (0, 0), sigmaX=k / self.cell_m, borderType=cv2.BORDER_CONSTANT)
        total = float(grid.sum())
        if total <= 0:
            return self._unavailable(label, "empty density after smoothing", n_samples=len(inside), **common)
        grid = (grid / total).astype(np.float64)
        n_apx = sum(1 for p in inside if p[3] == "approximate")
        notes = [VISIBILITY_NOTE, "values are relative presence (grid sums to 1), not metres or seconds"]
        if n_apx:
            notes.append(f"{n_apx} of {len(inside)} samples come from APPROXIMATE calibration")
        if self.pitch.dimensions_assumed:
            notes.append(f"pitch size assumed {self.pitch.length:g} x {self.pitch.width:g} m")
        return Heatmap(label, grid, self.pitch, self.cell_m, "approximate" if n_apx else "calibrated", n_samples=len(inside),
                       n_approximate_used=n_apx, notes=notes, **common)

    # ---- convenience views ----
    def for_track(self, analyzer, role: str, track_id: int, **kw) -> Heatmap:
        pts = analyzer.trajectories.get((role, track_id), [])
        return self.build(pts, label=f"{role}:{track_id}", **kw)

    def for_all_players(self, analyzer, **kw) -> Heatmap:
        """Aggregate across all outfield-player tracks (never goalkeepers or referees)."""
        pts, ids = [], set()
        for (role, tid), tp in analyzer.trajectories.items():
            if role == "player":
                pts += tp; ids.add(tid)
        return self.build(pts, label="all players", identities=len(ids), **kw)

    def for_team(self, analyzer, team_of: Callable[[int], str], team_label: str, **kw) -> Heatmap:
        """All outfield-player identities currently assigned to `team_label` (UNKNOWN-team identities are never included)."""
        if team_label == UNKNOWN:
            raise ValueError("a heatmap for UNKNOWN team members would be meaningless")
        pts, ids = [], 0
        for (role, tid), tp in analyzer.trajectories.items():
            if role == "player" and team_of(tid) == team_label:
                pts += tp; ids += 1
        return self.build(pts, label=f"team:{team_label}", identities=ids, **kw)

    @staticmethod
    def compare(a: Heatmap, b: Heatmap) -> dict:
        if not (a.available and b.available):
            miss = [h.label for h in (a, b) if not h.available]
            return {"kind": UNAVAILABLE, "available": False, "reason": f"unavailable heatmap(s): {', '.join(miss)}",
                    "difference_grid": None, "overlap": None}
        diff = a.grid - b.grid
        return {"kind": MEASURED, "available": True, "labels": [a.label, b.label], "overlap": round(float(np.minimum(a.grid, b.grid).sum()), 4),
                "centroid_a": [round(v, 2) for v in a.centroid_xy()], "centroid_b": [round(v, 2) for v in b.centroid_xy()],
                "difference_grid": np.round(diff, 6).tolist(),
                "note": "difference = A minus B of relative presence; overlap = histogram intersection (1 = identical)"}


# ------------------------------------------------------------------------------------------ rendering
def render_heatmap(h: Heatmap, px_per_m: float = 8.0, margin: int = 36, legend: bool = True) -> np.ndarray:
    """Heatmap over a drawn pitch. Unavailable heatmaps render the pitch with the reason: no data is invented."""
    L, W = h.pitch.length, h.pitch.width; top = 30
    pw, ph = int(L * px_per_m), int(W * px_per_m)
    img = np.full((ph + 2 * margin + top, pw + 2 * margin + (70 if legend else 0), 3), (32, 18, 11), np.uint8)
    x0, y0 = margin, margin + top
    if h.grid is not None:
        g = h.grid / max(float(h.grid.max()), 1e-12)
        col = cv2.applyColorMap((cv2.resize(g, (pw, ph), interpolation=cv2.INTER_CUBIC).clip(0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        a = np.clip(cv2.resize(g, (pw, ph), interpolation=cv2.INTER_CUBIC) * 1.3, 0, 0.9)[..., None]
        roi = img[y0:y0 + ph, x0:x0 + pw].astype(np.float32)
        img[y0:y0 + ph, x0:x0 + pw] = (roi * (1 - a) + col.astype(np.float32) * a).astype(np.uint8)
    seg, circles, arcs = h.pitch.drawing(); P = lambda x, y: (int(x0 + x * px_per_m), int(y0 + y * px_per_m)); LINE = (150, 165, 175)
    for a_, b_, c_, d_ in seg:
        cv2.line(img, P(a_, b_), P(c_, d_), LINE, 1, cv2.LINE_AA)
    for cx, cy, r in circles:
        cv2.circle(img, P(cx, cy), max(1, int(r * px_per_m)), LINE, 1, cv2.LINE_AA)
    for cx, cy, r, a0, a1 in arcs:
        cv2.ellipse(img, P(cx, cy), (int(r * px_per_m),) * 2, 0, a0, a1, LINE, 1, cv2.LINE_AA)
    if h.grid is None:
        msg = "HEATMAP UNAVAILABLE"; cv2.putText(img, msg, (x0 + 20, y0 + ph // 2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 170, 255), 2, cv2.LINE_AA)
        cv2.putText(img, (h.reason or "")[:90], (x0 + 20, y0 + ph // 2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
        banner, color = f"{h.label} - unavailable", (60, 170, 255)
    else:
        banner = f"{h.label}  {h.quality.upper()}  samples={h.n_samples}" + (f"  identities={h.identities}" if h.identities is not None else "")
        color = (238, 211, 34) if h.quality == "calibrated" else (60, 170, 255)
    cv2.putText(img, banner[:100], (margin, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    cv2.putText(img, "seen positions only (broadcast view)", (margin, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (170, 170, 170), 1, cv2.LINE_AA)
    if legend and h.grid is not None:
        bx = x0 + pw + 22; bar = cv2.applyColorMap(np.tile(np.linspace(255, 0, ph, dtype=np.uint8)[:, None], (1, 18)), cv2.COLORMAP_INFERNO)
        img[y0:y0 + ph, bx:bx + 18] = bar
        cv2.putText(img, "high", (bx - 2, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(img, "low", (bx, y0 + ph + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1, cv2.LINE_AA)
    return img


def save_heatmap_png(h: Heatmap, path: str, **kw) -> bool:
    return bool(cv2.imwrite(path, render_heatmap(h, **kw)))
