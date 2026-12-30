"""Possession estimation from temporal evidence (NEVER 'nearest player to the ball has it').

Evidence rules
  * Only frames where the pitch calibration is CALIBRATED are used (distances in metres must be valid).
  * Only ball positions that were actually DETECTED are used (never predicted ones); positions whose implied ground
    speed is implausible (typical of an airborne ball projected onto the ground) are dropped.
  * A frame supports team T only if the nearest person within the control radius belongs to a KNOWN team T and no
    person of another/unknown team is within `contest_margin_m` of that distance. Otherwise the frame is contested.
  * The ball must move WITH the candidate (relative speed below max_rel_speed_mps): a ball rolling past a player is not control.
    Needs the frame rate; without it this check is impossible and possession is capped at low_confidence.
  * A 'control event' needs sustained evidence (min duration) from ONE player; a brief flyby is not control.
  * Possession sequences bridge short gaps only between events of the SAME team, never across opposing evidence,
    a camera cut, or a long gap. Time between sequences stays UNASSIGNED; it is not given to anyone.
  * Everything here is an ESTIMATE; weakly supported sequences are flagged low_confidence.
Limits: referees are ignored; goalkeepers have no team (they block rather than support); the ball's height is unknown;
track identities can be fragmented; time thresholds need the frame rate (frame-based fallbacks are reported)."""
from __future__ import annotations
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from math import hypot
from typing import Callable, Dict, List, Optional, Tuple

from .metric_types import ESTIMATED, LOW_CONFIDENCE, UNAVAILABLE, metric, unavailable
from .team_assigner import TEAM_1, TEAM_2, UNKNOWN

CONTESTED, NONE = "contested", "none"


@dataclass
class PossessionConfig:
    control_radius_m: float = 2.0
    contest_margin_m: float = 1.0
    max_radius_inflation_m: float = 1.5
    min_evidence_s: float = 0.3
    max_dropout_frames: int = 3
    bridge_max_s: float = 2.0
    max_ball_speed_mps: float = 40.0
    max_rel_speed_mps: float = 6.0          # |ball velocity - player velocity| must stay below this: a controlled ball moves WITH the player
    vel_window_frames: int = 3
    id_conf_min: float = 0.5
    min_sequences_for_estimate: int = 4
    min_assigned_fraction: float = 0.4
    # frame-based fallbacks when the frame rate is unknown (times are then reported as unavailable)
    fallback_min_evidence_frames: int = 8
    fallback_bridge_frames: int = 50


@dataclass
class ControlEvent:
    team: str
    player_id: int
    start: int
    end: int
    n_evidence: int
    ball_start: Tuple[float, float]
    ball_end: Tuple[float, float]
    id_uncertain: bool
    mean_dist_m: float

    def to_dict(self):
        return {"team": self.team, "player_id": self.player_id, "start_frame": self.start, "end_frame": self.end,
                "evidence_frames": self.n_evidence, "ball_start_xy": [round(v, 2) for v in self.ball_start],
                "ball_end_xy": [round(v, 2) for v in self.ball_end], "id_uncertain": self.id_uncertain,
                "mean_distance_m": round(self.mean_dist_m, 2)}


@dataclass
class PossessionSequence:
    team: str
    start: int
    end: int
    evidence_frames: int
    bridged_frames: int
    n_events: int
    player_ids: List[int]
    kind: str

    @property
    def frames(self) -> int:
        return self.end - self.start + 1

    def to_dict(self, fps: Optional[float]):
        return {"team": self.team, "start_frame": self.start, "end_frame": self.end, "frames": self.frames,
                "duration_s": None if not fps else round(self.frames / fps, 2), "evidence_frames": self.evidence_frames,
                "bridged_frames": self.bridged_frames, "evidence_ratio": round(self.evidence_frames / self.frames, 3),
                "events": self.n_events, "player_ids": self.player_ids, "kind": self.kind}


@dataclass
class PossessionResult:
    config: PossessionConfig
    fps: Optional[float]
    thresholds: dict
    events: List[ControlEvent]
    sequences: List[PossessionSequence]
    states: Dict[int, tuple]                  # frame -> (state, player_id, distance_m)
    ball: Dict[int, Tuple[float, float]]      # frames with a usable detected ball position
    cuts: List[int]
    frames_processed: int
    notes: List[str]
    dropped_implausible_ball_frames: int = 0
    near: Dict[int, list] = field(default_factory=dict)   # frame -> [(id, team)] within reach of a ball that was NOT controlled (flyby)

    def summary(self) -> dict:
        assigned = {TEAM_1: 0, TEAM_2: 0}
        for s in self.sequences:
            assigned[s.team] += s.frames
        total = sum(assigned.values()); fp = max(self.frames_processed, 1)
        if not self.sequences:
            why = self.notes[0] if self.notes else "no sustained ball control by a team of known identity was observed"
            return {"possession_share": unavailable(why), "assigned_fraction": 0.0, "sequences": 0}
        frac = total / fp
        share = {k: round(v / total, 4) for k, v in assigned.items()}
        strong = len(self.sequences) >= self.config.min_sequences_for_estimate and frac >= self.config.min_assigned_fraction and bool(self.fps)
        kind = ESTIMATED if strong else LOW_CONFIDENCE
        why = None if strong else (f"only {len(self.sequences)} sequence(s) covering {frac:.0%} of processed frames "
                                   f"(needs >= {self.config.min_sequences_for_estimate} and >= {self.config.min_assigned_fraction:.0%})"
                                   + ("" if self.fps else "; frame rate unknown so flybys cannot be separated from control"))
        return {"possession_share": metric(kind, share, why, basis="share of ASSIGNED time only; unassigned time is not given to either team"),
                "assigned_fraction": round(frac, 4), "assigned_frames": assigned, "unassigned_fraction": round(1 - frac, 4),
                "sequences": len(self.sequences)}

    def to_dict(self, include_events: bool = True) -> dict:
        sm = self.summary()
        d = {"kind": ESTIMATED if self.sequences else UNAVAILABLE, "summary": sm, "notes": self.notes,
             "thresholds": self.thresholds, "fps": self.fps, "dropped_implausible_ball_frames": self.dropped_implausible_ball_frames,
             "sequences": [s.to_dict(self.fps) for s in self.sequences]}
        if not self.sequences:
            d["reason"] = sm["possession_share"].get("reason") or "no sustained ball control was observed"   # unavailable records always explain themselves
        if include_events:
            d["control_events"] = [e.to_dict() for e in self.events]
        return d


def _vel(pos: dict, f: int, fps: float, k: int):
    """Velocity (m/s) from the nearest available positions within +-k frames; None if it cannot be estimated."""
    lo = next((g for g in range(f - k, f) if g in pos), f); hi = next((g for g in range(f + k, f, -1) if g in pos), f)
    if lo == hi or f not in pos:
        return None
    return ((pos[hi][0] - pos[lo][0]) / ((hi - lo) / fps), (pos[hi][1] - pos[lo][1]) / ((hi - lo) / fps))


class PossessionAnalyzer:
    def __init__(self, config: Optional[PossessionConfig] = None):
        self.cfg = config or PossessionConfig()

    def _thresholds(self, fps):
        c = self.cfg
        if fps:
            return {"min_evidence_frames": max(3, round(c.min_evidence_s * fps)), "bridge_frames": round(c.bridge_max_s * fps),
                    "frame_based_fallback": False}
        return {"min_evidence_frames": c.fallback_min_evidence_frames, "bridge_frames": c.fallback_bridge_frames, "frame_based_fallback": True}

    def analyze(self, an, team_of: Callable[[int], str]) -> PossessionResult:
        c, fps = self.cfg, an.fps; th = self._thresholds(fps); notes: List[str] = []
        if th["frame_based_fallback"]:
            notes.append("frame rate unknown: frame-based thresholds were used, durations are unavailable and the ball-moves-with-player check is disabled")
        cuts = sorted(an.scene_cuts)

        persons: Dict[int, list] = defaultdict(list)
        track_pos: Dict[Tuple[str, int], dict] = defaultdict(dict)
        id_unc: Dict[Tuple[str, int], bool] = {}
        for (role, tid), pts in an.trajectories.items():
            if role == "referee":
                continue
            team = team_of(tid) if role == "player" else UNKNOWN
            idc = an.id_confidence(role, tid); id_unc[(role, tid)] = bool(idc and idc["mean"] < c.id_conf_min)
            for f, x, y, st, unc in pts:
                if st == "calibrated":
                    persons[f].append((tid, role, team, x, y, float(unc) if unc else 1.0)); track_pos[(role, tid)][f] = (x, y)

        ball: Dict[int, tuple] = {}
        for f, x, y, src, unc, cal in an.ball_track:
            if src == "detected" and cal == "calibrated":
                ball[f] = (x, y, float(unc) if unc else 1.0)
        dropped = 0
        if fps and ball:
            last = None
            for f in sorted(ball):
                if last is not None and f - last <= 3:
                    v = hypot(ball[f][0] - ball[last][0], ball[f][1] - ball[last][1]) / ((f - last) / fps)
                    if v > c.max_ball_speed_mps:
                        del ball[f]; dropped += 1; continue
                last = f
        elif ball:
            notes.append("frame rate unknown: ball-speed plausibility filter disabled")

        ball_pos = {f: (v[0], v[1]) for f, v in ball.items()}
        states: Dict[int, tuple] = {}; near: Dict[int, list] = {}
        for f in sorted(ball):
            bx, by, bu = ball[f]; cands = []
            for tid, role, team, x, y, u in persons.get(f, ()):
                d = hypot(x - bx, y - by); r = c.control_radius_m + min(c.max_radius_inflation_m, 0.5 * hypot(bu, u))
                if d <= r:
                    cands.append((d, tid, role, team))
            if not cands:
                states[f] = (NONE, None, None); continue
            cands.sort(); d1, tid1, role1, team1 = cands[0]
            if fps:
                vb = _vel(ball_pos, f, fps, c.vel_window_frames); vp = _vel(track_pos[(role1, tid1)], f, fps, c.vel_window_frames)
                if vb is None or vp is None or hypot(vb[0] - vp[0], vb[1] - vp[1]) > c.max_rel_speed_mps:
                    states[f] = (NONE, None, None); near[f] = [(t, tm) for _, t, _, tm in cands]; continue   # flyby / unknown, not control
            if team1 not in (TEAM_1, TEAM_2):
                states[f] = (CONTESTED, tid1, d1); continue
            rivals = [d for d, _, _, t in cands[1:] if t != team1]
            states[f] = (CONTESTED, tid1, d1) if rivals and rivals[0] - d1 < c.contest_margin_m else (team1, tid1, d1)

        if not ball:
            notes.insert(0, "no usable ball evidence (needs detected ball positions under CALIBRATED pitch calibration)")
        elif not any(s[0] in (TEAM_1, TEAM_2) for s in states.values()):
            notes.insert(0, "no frame had a clear controlling player of known team near the ball")

        def cut_between(a, b):
            i = bisect_right(cuts, a); return i < len(cuts) and cuts[i] <= b

        non_none = sorted(f for f, s in states.items() if s[0] != NONE)

        def other_evidence(a, b, team):          # any frame in (a, b) that is contested or supports a different team?
            i, j = bisect_right(non_none, a), bisect_left(non_none, b)
            return any(states[f][0] != team for f in non_none[i:j])

        raw: List[dict] = []; cur = None
        for f in sorted(states):
            st, pid, d = states[f]
            if st in (TEAM_1, TEAM_2):
                if cur and cur["team"] == st and cur["pid"] == pid and f - cur["last"] <= c.max_dropout_frames + 1 and not cut_between(cur["last"], f):
                    cur["frames"].append(f); cur["dist"].append(d); cur["last"] = f
                else:
                    if cur: raw.append(cur)
                    cur = {"team": st, "pid": pid, "frames": [f], "dist": [d], "last": f}
            elif st == CONTESTED:
                if cur: raw.append(cur); cur = None
        if cur: raw.append(cur)
        raw = [r for r in raw if len(r["frames"]) >= th["min_evidence_frames"]]

        def mk(r):
            fr = r["frames"]; first = [ball[f][:2] for f in fr[:3]]; lastp = [ball[f][:2] for f in fr[-3:]]
            return ControlEvent(r["team"], r["pid"], fr[0], fr[-1], len(fr),
                                (sum(p[0] for p in first) / len(first), sum(p[1] for p in first) / len(first)),
                                (sum(p[0] for p in lastp) / len(lastp), sum(p[1] for p in lastp) / len(lastp)),
                                id_unc.get(("player", r["pid"]), False), sum(r["dist"]) / len(r["dist"]))
        events = [mk(r) for r in raw]
        merged: List[ControlEvent] = []
        for e in events:                                   # same player, short gap, nothing else in between -> one event
            p = merged[-1] if merged else None
            if p and p.team == e.team and p.player_id == e.player_id and e.start - p.end <= th["bridge_frames"] \
                    and not cut_between(p.end, e.start) and not other_evidence(p.end, e.start, e.team):
                p.end, p.n_evidence, p.ball_end, p.id_uncertain = e.end, p.n_evidence + e.n_evidence, e.ball_end, p.id_uncertain or e.id_uncertain
            else:
                merged.append(e)
        events = merged

        seqs: List[PossessionSequence] = []; cs = None
        for e in events:
            if cs and cs["team"] == e.team and e.start - cs["end"] <= th["bridge_frames"] and not cut_between(cs["end"], e.start) \
                    and not other_evidence(cs["end"], e.start, e.team):
                cs["bridged"] += max(0, e.start - cs["end"] - 1); cs["end"] = e.end; cs["ev"] += e.n_evidence; cs["n"] += 1
                if e.player_id not in cs["ids"]: cs["ids"].append(e.player_id)
            else:
                if cs: seqs.append(cs)
                cs = {"team": e.team, "start": e.start, "end": e.end, "ev": e.n_evidence, "bridged": 0, "n": 1, "ids": [e.player_id]}
        if cs: seqs.append(cs)
        sequences = [PossessionSequence(s["team"], s["start"], s["end"], s["ev"], s["bridged"], s["n"], s["ids"],
                                        ESTIMATED if s["ev"] >= 2 * th["min_evidence_frames"] else LOW_CONFIDENCE) for s in seqs]
        return PossessionResult(c, fps, th, events, sequences, states, {f: v[:2] for f, v in ball.items()}, cuts,
                                an.frames_processed, notes, dropped, near)
