"""Team positioning / spatial distribution from CALIBRATED positions.

IMPORTANT LIMITATION: a broadcast camera shows only a subset of the players at any moment, so these metrics describe the
VISIBLE players of a team, not the whole team. They are labelled ESTIMATED (or low_confidence when few frames qualify) and
are only computed for frames in which at least `min_visible` players of the team are visible. Formation, pressing and
other full-team structure metrics are NOT computed (they need all outfield players visible)."""
from __future__ import annotations
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import cv2

from .metric_types import ESTIMATED, LOW_CONFIDENCE, metric, unavailable
from .team_assigner import UNKNOWN

PARTIAL_NOTE = "describes the VISIBLE players of the team only (broadcast camera shows a subset)"


def _stats(v: List[float]) -> dict:
    a = np.asarray(v, float)
    return {"median": round(float(np.median(a)), 2), "p10": round(float(np.percentile(a, 10)), 2), "p90": round(float(np.percentile(a, 90)), 2)}


def hull_area(pts: np.ndarray) -> float:
    if len(pts) < 3:
        return 0.0
    h = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 1, 2)
    return float(cv2.contourArea(h))


class SpatialAnalyzer:
    def __init__(self, min_visible: int = 5, min_frames_for_estimate: int = 25, series_points: int = 300):
        self.min_visible, self.min_frames, self.series_points = min_visible, min_frames_for_estimate, series_points

    def _by_frame(self, an, team_of, team, frame_range) -> Dict[int, List[Tuple[float, float]]]:
        fr: Dict[int, list] = defaultdict(list)
        for (role, tid), pts in an.trajectories.items():
            if role != "player" or team_of(tid) != team:
                continue
            for f, x, y, st, _ in pts:
                if st == "calibrated" and (frame_range is None or frame_range[0] <= f <= frame_range[1]):
                    fr[f].append((x, y))
        return fr

    def team_shape(self, an, team_of: Callable[[int], str], team: str, frame_range=None) -> dict:
        if team == UNKNOWN:
            raise ValueError("team shape of UNKNOWN players is meaningless")
        fr = self._by_frame(an, team_of, team, frame_range)
        if not fr:
            return unavailable(f"no calibrated positions for {team}", team=team)
        rows = []
        for f in sorted(fr):
            if len(fr[f]) < self.min_visible:
                continue
            p = np.array(fr[f]); c = p.mean(0)
            rows.append((f, len(p), c[0], c[1], float(p[:, 1].max() - p[:, 1].min()), float(p[:, 0].max() - p[:, 0].min()),
                         hull_area(p), float(np.linalg.norm(p - c, axis=1).mean())))
        if not rows:
            mx = max(len(v) for v in fr.values())
            return unavailable(f"never {self.min_visible}+ {team} players visible in a calibrated frame (max {mx})", team=team,
                               frames_with_any_player=len(fr))
        a = np.array(rows); kind = ESTIMATED if len(rows) >= self.min_frames else LOW_CONFIDENCE
        step = max(1, len(rows) // self.series_points)
        value = {"frames_used": len(rows), "frames_with_any_player": len(fr), "visible_players": _stats(a[:, 1].tolist()),
                 "centroid_x_m": _stats(a[:, 2].tolist()), "centroid_y_m": _stats(a[:, 3].tolist()),
                 "lateral_spread_m": _stats(a[:, 4].tolist()), "longitudinal_spread_m": _stats(a[:, 5].tolist()),
                 "hull_area_m2": _stats(a[:, 6].tolist()), "mean_dist_to_centroid_m": _stats(a[:, 7].tolist()),
                 "series": [[int(r[0]), int(r[1]), round(r[2], 2), round(r[3], 2), round(r[4], 2), round(r[5], 2), round(r[6], 1)]
                            for r in rows[::step]],
                 "series_columns": ["frame", "visible", "centroid_x", "centroid_y", "lateral_spread", "longitudinal_spread", "hull_area"]}
        return metric(kind, value, None if kind == ESTIMATED else f"only {len(rows)} qualifying frames (< {self.min_frames})",
                      team=team, basis=PARTIAL_NOTE)

    def separation(self, an, team_of: Callable[[int], str], teams: Tuple[str, str], frame_range=None) -> dict:
        a = self._by_frame(an, team_of, teams[0], frame_range); b = self._by_frame(an, team_of, teams[1], frame_range)
        d = []
        for f in sorted(set(a) & set(b)):
            if len(a[f]) >= self.min_visible and len(b[f]) >= self.min_visible:
                d.append(float(np.linalg.norm(np.mean(a[f], 0) - np.mean(b[f], 0))))
        if not d:
            return unavailable(f"no calibrated frame with {self.min_visible}+ visible players of BOTH teams")
        kind = ESTIMATED if len(d) >= self.min_frames else LOW_CONFIDENCE
        return metric(kind, {"frames_used": len(d), "centroid_distance_m": _stats(d)},
                      None if kind == ESTIMATED else f"only {len(d)} qualifying frames", basis=PARTIAL_NOTE)
