"""Pass detection and passing networks, INFERRED from possession evidence. Passes are estimates, never ground truth.

A pass is reported only when ALL hold:
  * two consecutive sustained control events by DIFFERENT identities of the SAME known team,
  * no camera cut, no contested/other-team evidence between them, and the ball travelled at least `min_pass_len_m`
    at a plausible average speed,
  * the ball was actually seen during the flight (otherwise the pass is low_confidence, and rejected if the gap is long);
    a pass whose ball flew within reach of another person is kept but flagged low_confidence (a touch cannot be excluded).
Not computed (marked unavailable): pass completion/accuracy, because failed passes cannot be observed reliably, and
forward/backward/progressive classification unless an attack direction is supplied.
Identities are TRACK identities: one real player can appear under several IDs after tracking fragmentation."""
from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import atan2, degrees, hypot
from typing import Dict, List, Optional

from .metric_types import ESTIMATED, LOW_CONFIDENCE, UNAVAILABLE, metric, unavailable
from .possession_analyzer import PossessionResult, CONTESTED, NONE
from .team_assigner import TEAM_1, TEAM_2


@dataclass
class PassConfig:
    min_pass_len_m: float = 3.0
    max_gap_s: float = 4.0
    reject_unseen_gap_s: float = 1.5          # longer gaps with (almost) no ball sighting are rejected
    min_ball_coverage_estimated: float = 0.4
    min_avg_speed_mps: float = 1.5
    max_avg_speed_mps: float = 40.0
    progressive_forward_m: float = 10.0
    forward_cos: float = 0.7071               # within 45 degrees of the attack axis = forward/backward, else lateral
    fallback_max_gap_frames: int = 100
    fallback_unseen_gap_frames: int = 38


@dataclass
class Pass:
    team: str
    from_id: int
    to_id: int
    start_frame: int
    end_frame: int
    start_xy: tuple
    end_xy: tuple
    length_m: float
    dx_m: float
    dy_m: float
    angle_deg: float
    ball_coverage: float
    kind: str
    confidence: float
    flags: List[str]
    forward_m: Optional[float] = None
    direction: Optional[str] = None
    progressive: Optional[bool] = None

    def to_dict(self):
        r = lambda v, n=2: None if v is None else round(float(v), n)
        return {"team": self.team, "from_id": self.from_id, "to_id": self.to_id, "start_frame": self.start_frame,
                "end_frame": self.end_frame, "start_xy": [r(self.start_xy[0]), r(self.start_xy[1])],
                "end_xy": [r(self.end_xy[0]), r(self.end_xy[1])], "length_m": r(self.length_m), "dx_m": r(self.dx_m),
                "dy_m": r(self.dy_m), "angle_deg": r(self.angle_deg, 1), "ball_coverage": r(self.ball_coverage, 3),
                "kind": self.kind, "confidence": r(self.confidence, 3), "flags": self.flags, "forward_m": r(self.forward_m),
                "direction": self.direction, "progressive": self.progressive}


@dataclass
class PassResult:
    passes: List[Pass]
    rejected: Dict[str, int]
    possession_changes: int
    notes: List[str]
    attack_direction: Optional[dict]
    cfg: PassConfig

    def by_kind(self, min_kind: str = ESTIMATED) -> List[Pass]:
        return [p for p in self.passes if p.kind == ESTIMATED] if min_kind == ESTIMATED else list(self.passes)

    def network(self, an, team: str, min_kind: str = ESTIMATED) -> dict:
        ps = [p for p in self.by_kind(min_kind) if p.team == team]
        if not ps:
            return unavailable(f"no {min_kind}+ passes detected for {team}", team=team)
        edges: Dict[tuple, list] = defaultdict(list); made, recv = Counter(), Counter()
        for p in ps:
            edges[(p.from_id, p.to_id)].append(p.length_m); made[p.from_id] += 1; recv[p.to_id] += 1
        nodes = []
        for i in sorted(set(made) | set(recv)):
            tp = [t for t in an.trajectories.get(("player", i), []) if t[3] == "calibrated"]
            avg = None if not tp else [round(sum(t[1] for t in tp) / len(tp), 2), round(sum(t[2] for t in tp) / len(tp), 2)]
            nodes.append({"id": i, "avg_xy": avg, "passes_made": made[i], "passes_received": recv[i]})
        return metric(ESTIMATED, {"team": team, "nodes": nodes,
                                  "edges": [{"from": a, "to": b, "count": len(v), "mean_length_m": round(sum(v) / len(v), 2)}
                                            for (a, b), v in sorted(edges.items())]},
                      basis=f"{len(ps)} passes of kind {min_kind}", excluded_low_confidence=len(self.passes) - len(self.by_kind(min_kind)),
                      note="nodes are track identities; one player may be split across several ids")

    def direction_summary(self, team: str) -> dict:
        ps = [p for p in self.passes if p.team == team]
        if not ps:
            return unavailable(f"no passes detected for {team}")
        if self.attack_direction is None or team not in self.attack_direction:
            return unavailable("attack direction not supplied: forward/backward/progressive cannot be determined",
                               net_dx_m_available=True, passes=len(ps))
        c = Counter(p.direction for p in ps)
        return metric(ESTIMATED, {"forward": c["forward"], "lateral": c["lateral"], "backward": c["backward"],
                                  "progressive": sum(1 for p in ps if p.progressive), "passes": len(ps),
                                  "mean_length_m": round(sum(p.length_m for p in ps) / len(ps), 2),
                                  "mean_forward_m": round(sum(p.forward_m for p in ps) / len(ps), 2)},
                      basis=f"attack direction {self.attack_direction[team]:+d}; progressive = forward >= {self.cfg.progressive_forward_m:g} m")

    def to_dict(self) -> dict:
        n_est = sum(p.kind == ESTIMATED for p in self.passes)
        return {"kind": ESTIMATED if self.passes else UNAVAILABLE,
                "count": metric(ESTIMATED if n_est else (LOW_CONFIDENCE if self.passes else UNAVAILABLE),
                                len(self.passes) if self.passes else None,
                                None if self.passes else "no pass satisfied the evidence rules",
                                estimated=n_est, low_confidence=len(self.passes) - n_est),
                "passes": [p.to_dict() for p in self.passes], "rejected_candidates": dict(self.rejected),
                "possession_changes": self.possession_changes, "notes": self.notes,
                "pass_completion": unavailable("failed passes cannot be observed reliably from broadcast tracking"),
                **({} if self.passes else {"reason": self.notes[0] if self.notes else "no pass satisfied the evidence rules"})}


class PassAnalyzer:
    def __init__(self, config: Optional[PassConfig] = None):
        self.cfg = config or PassConfig()

    def detect(self, poss: PossessionResult, an, attack_direction: Optional[Dict[str, int]] = None) -> PassResult:
        c, fps = self.cfg, poss.fps
        max_gap = round(c.max_gap_s * fps) if fps else c.fallback_max_gap_frames
        unseen_gap = round(c.reject_unseen_gap_s * fps) if fps else c.fallback_unseen_gap_frames
        notes = list(poss.notes); rej: Counter = Counter(); changes = 0; passes: List[Pass] = []
        if not fps:
            notes.append("frame rate unknown: ball-speed plausibility check skipped")
        cuts = poss.cuts; frames_sorted = sorted(poss.states)
        ev = poss.events
        for e1, e2 in zip(ev, ev[1:]):
            if e1.team != e2.team:
                changes += 1; continue
            if e1.player_id == e2.player_id:
                continue
            gap = e2.start - e1.end
            if gap > max_gap:
                rej["gap_too_long"] += 1; continue
            if any(e1.end < k <= e2.start for k in cuts):
                rej["camera_cut_between"] += 1; continue
            between = [f for f in frames_sorted if e1.end < f < e2.start]
            if any(poss.states[f][0] not in (NONE, e1.team) for f in between):
                rej["contested_or_other_evidence_between"] += 1; continue
            if any(poss.states[f][0] == e1.team and poss.states[f][1] not in (e1.player_id, e2.player_id) for f in between):
                rej["intermediate_player_evidence"] += 1; continue
            sx, sy = e1.ball_end; ex, ey = e2.ball_start
            dx, dy = ex - sx, ey - sy; length = hypot(dx, dy)
            if length < c.min_pass_len_m:
                rej["too_short"] += 1; continue
            if fps:
                v = length / (gap / fps)
                if not (c.min_avg_speed_mps <= v <= c.max_avg_speed_mps):
                    rej["implausible_ball_speed"] += 1; continue
            n_between = max(gap - 1, 0)
            seen = sum(1 for f in range(e1.end + 1, e2.start) if f in poss.ball)
            coverage = (seen / n_between) if n_between else 1.0
            if gap > unseen_gap and coverage < 0.2:
                rej["ball_not_seen_in_flight"] += 1; continue
            flags = []
            if coverage < c.min_ball_coverage_estimated: flags.append("ball_barely_seen_in_flight")
            tm, op = set(), set()                   # someone was within reach of the flying ball: a touch/deflection cannot be excluded
            for f in range(e1.end + 1, e2.start):
                for tid, team in poss.near.get(f, ()):
                    if tid in (e1.player_id, e2.player_id) and team == e1.team:
                        continue
                    (tm if team == e1.team else op).add(tid)
            if tm: flags.append("ball_passed_near_teammate")
            if op: flags.append("ball_passed_near_opponent_or_unknown")
            if e1.id_uncertain or e2.id_uncertain: flags.append("identity_uncertain")
            min_ev = poss.thresholds["min_evidence_frames"]
            ev_strength = min(1.0, min(e1.n_evidence, e2.n_evidence) / (3.0 * min_ev))
            conf = 0.4 * min(1.0, coverage) + 0.3 * ev_strength + 0.3 * (0.4 if e1.id_uncertain or e2.id_uncertain else 1.0)
            kind = LOW_CONFIDENCE if flags else ESTIMATED
            p = Pass(e1.team, e1.player_id, e2.player_id, e1.end, e2.start, (sx, sy), (ex, ey), length, dx, dy,
                     degrees(atan2(dy, dx)), coverage, kind, conf, flags)
            if attack_direction and e1.team in attack_direction:
                d = attack_direction[e1.team]; fwd = dx * d; p.forward_m = fwd
                p.direction = "forward" if fwd / length >= c.forward_cos else "backward" if fwd / length <= -c.forward_cos else "lateral"
                p.progressive = bool(fwd >= c.progressive_forward_m)
            passes.append(p)
        return PassResult(passes, dict(rej), changes, notes, attack_direction, c)
