"""Assembles every Phase 5 analysis into ONE JSON-safe dictionary for the dashboard / reports.

Each statistic is a {kind, value, reason?...} record (see metric_types): measured | estimated | low_confidence | unavailable.
Nothing is filled in: when evidence is missing the value is None and `reason` says why."""
from __future__ import annotations
from typing import Callable, Dict, Optional
import numpy as np

from .heatmap_generator import HeatmapGenerator, team_of_from_assigner
from .metric_types import MEASURED, ESTIMATED, LOW_CONFIDENCE, UNAVAILABLE, metric, unavailable, jsonable
from .pass_analyzer import PassAnalyzer, PassConfig
from .possession_analyzer import PossessionAnalyzer, PossessionConfig
from .spatial_analyzer import SpatialAnalyzer
from .team_assigner import TEAM_1, TEAM_2, UNKNOWN

SPEED_BANDS_KMH = (("standing_walking", 0, 7.2), ("jogging", 7.2, 14.4), ("running", 14.4, 21.6), ("high_speed", 21.6, 25.2), ("sprinting", 25.2, 1e9))
DEADBAND_MPS = 0.7     # movement slower than this (~2.5 km/h) is treated as standing: tracker jitter must not become distance
IDENTITY_NOTE = "statistics are per TRACK identity; one real player may appear under several ids after tracking fragmentation"


def _observed_coverage(an, role, tid):
    """Share of the frames in which the track was OBSERVED that have a CALIBRATED position.
    (Frames without a usable calibration create no trajectory point, so the analyzer's own point-based coverage would
    hide them; this is measured against the observed frames instead.)"""
    info = an.track_info.get((role, tid)); n_cal = sum(1 for p in an.trajectories.get((role, tid), []) if p[3] == "calibrated")
    return (n_cal / info["n"] if info and info["n"] else 0.0), n_cal


def _distance_metric(an, role, tid) -> dict:
    d = an.distance_m(role, tid, deadband_mps=DEADBAND_MPS)
    cov, n_cal = _observed_coverage(an, role, tid)
    if d is None:
        return unavailable("no calibrated positions" if n_cal == 0 else "fewer than 2 consecutive calibrated positions")
    kind = MEASURED if cov >= 0.5 else LOW_CONFIDENCE
    why = None if kind == MEASURED else f"only {cov:.0%} of the observed frames have a calibrated position"
    return metric(kind, d["distance_m"], why, is_lower_bound=bool(d["is_lower_bound"] or cov < 0.999), coverage=round(cov, 3),
                  rejected_implausible_steps=d["rejected_implausible_steps"], deadband_mps=d["deadband_mps"], note=d["note"],
                  bias_warning="distance at walking pace is biased upward by tracker jitter; higher-speed distance is more accurate (synthetic tests only)")


def _speed_metrics(an, role, tid):
    if not an.fps:
        r = unavailable("frame rate unknown")
        return r, r
    s = an.speed_samples(role, tid)
    if s is None or not s[0]:
        r = unavailable("not enough consecutive calibrated positions")
        return r, r
    st = an.speed_stats(role, tid)
    speeds = np.array([v for _, v in s[0]]) * 3.6
    bands = {name: round(float(((speeds >= lo) & (speeds < hi)).mean()), 4) for name, lo, hi in SPEED_BANDS_KMH}
    cov, _ = _observed_coverage(an, role, tid)
    kind = MEASURED if cov >= 0.5 else LOW_CONFIDENCE
    why = None if kind == MEASURED else f"only {cov:.0%} of the observed frames have a calibrated position"
    return (metric(kind, {"avg_kmh": st["avg_kmh"], "max_kmh": st["max_kmh"], "samples": st["n_samples"]}, why, coverage=round(cov, 3), note=st["note"]),
            metric(kind, bands, why, coverage=round(cov, 3), basis="share of calibrated, smoothed speed samples (km/h bands)",
                   bands_kmh={n: [lo, None if hi > 1e8 else hi] for n, lo, hi in SPEED_BANDS_KMH}))


def player_summary(an, team_of, role: str, tid: int) -> dict:
    key = (role, tid); info = an.track_info.get(key); traj = an.trajectories.get(key, [])
    n_cal = sum(1 for p in traj if p[3] == "calibrated"); n_apx = sum(1 for p in traj if p[3] == "approximate")
    speed, bands = _speed_metrics(an, role, tid)
    idc = an.id_confidence(role, tid)
    return {"key": f"{role}:{tid}", "role": role, "track_id": tid, "team": team_of(tid) if role == "player" else UNKNOWN,
            "observed_frames": info["n"] if info else 0, "first_frame": info["first"] if info else None, "last_frame": info["last"] if info else None,
            "observed_seconds": metric(MEASURED, round(info["n"] / an.fps, 2), basis="observed frames / the effective frame rate given to the analyzer (video fps / frame stride)") if info and an.fps else unavailable("frame rate unknown"),
            "calibrated_positions": n_cal, "approximate_positions": n_apx,
            "unavailable_positions": (info["n"] - len(traj)) if info else 0,
            "distance_m": _distance_metric(an, role, tid), "speed": speed, "speed_bands": bands,
            "identity_confidence": metric(MEASURED, {"mean": round(idc["mean"], 3), "min": round(idc["min"], 3)}) if idc else unavailable("tracking backend does not report identity confidence"),
            "identity_note": IDENTITY_NOTE}


def build_match_statistics(an, team_assigner=None, team_of: Optional[Callable[[int], str]] = None,
                           attack_direction: Optional[Dict[str, int]] = None, possession_config: Optional[PossessionConfig] = None,
                           pass_config: Optional[PassConfig] = None, heatmap_generator: Optional[HeatmapGenerator] = None,
                           include_heatmap_grids: bool = False, include_players: bool = True) -> dict:
    team_of = team_of or team_of_from_assigner(team_assigner)
    hg = heatmap_generator or HeatmapGenerator(an.pitch)
    fp = max(an.frames_processed, 1); cf = an.calibration_frames
    calibrated_frames = cf.get("calibrated", 0)

    cal = {"frames_processed": an.frames_processed,
           "calibrated_fraction": round(cf.get("calibrated", 0) / fp, 4), "approximate_fraction": round(cf.get("approximate", 0) / fp, 4),
           "uncalibrated_fraction": round(cf.get("uncalibrated", 0) / fp, 4), "scene_cuts": len(an.scene_cuts),
           "pitch_dimensions_assumed": an.pitch.dimensions_assumed, "pitch_m": [an.pitch.length, an.pitch.width]}

    ids_by_role: Dict[str, int] = {}
    for (role, tid) in an.track_info:
        ids_by_role[role] = ids_by_role.get(role, 0) + 1
    all_idc = [an.id_confidence(r, t) for (r, t) in an.track_info if r == "player"]
    all_idc = [x for x in all_idc if x]
    tracking = {"unique_track_identities": metric(MEASURED, ids_by_role, note=IDENTITY_NOTE),
                "identity_confidence": metric(MEASURED, {"mean_of_track_means": round(float(np.mean([x["mean"] for x in all_idc])), 3),
                                                         "lowest_track_min": round(float(min(x["min"] for x in all_idc)), 3)}) if all_idc
                else unavailable("tracking backend does not report identity confidence"),
                "point_status_counts": metric(MEASURED, dict(an.status_counts))}

    bc = an.ball_counts
    ball = {"frames": {k: v for k, v in bc.items()},
            "detection_rate": metric(MEASURED, round(bc["detected"] / fp, 4), basis="frames with a real ball detection / frames processed"),
            "note": "ball positions are projected onto the ground plane and are unreliable while the ball is airborne"}

    poss = PossessionAnalyzer(possession_config).analyze(an, team_of)
    passes = PassAnalyzer(pass_config).detect(poss, an, attack_direction)
    spatial = SpatialAnalyzer()

    teams = {}
    for t in (TEAM_1, TEAM_2):
        ids = [tid for (role, tid) in an.track_info if role == "player" and team_of(tid) == t]
        hm = hg.for_team(an, team_of, t)
        teams[t] = {"unique_track_identities": metric(MEASURED, len(ids), note=IDENTITY_NOTE),
                    "heatmap": hm.to_dict(include_grid=include_heatmap_grids, attack_direction=(attack_direction or {}).get(t)),
                    "shape": spatial.team_shape(an, team_of, t), "passing_network": passes.network(an, t),
                    "pass_direction": passes.direction_summary(t),
                    "passes_made": metric(ESTIMATED, sum(1 for p in passes.passes if p.team == t)) if passes.passes else unavailable("no passes detected")}
    uk = [tid for (role, tid) in an.track_info if role == "player" and team_of(tid) == UNKNOWN]
    teams[UNKNOWN] = {"unique_track_identities": metric(MEASURED, len(uk), note="identities whose team could not be determined")}

    players = {}
    if include_players:
        for (role, tid) in sorted(an.track_info):
            players[f"{role}:{tid}"] = player_summary(an, team_of, role, tid)

    pass_d = passes.to_dict(); poss_d = poss.to_dict(include_events=False)
    catalog = [
        {"name": "positions_on_pitch", **_kind(MEASURED if calibrated_frames else UNAVAILABLE, None if calibrated_frames else "pitch never CALIBRATED")},
        {"name": "distance_and_speed", **_kind(MEASURED if calibrated_frames else UNAVAILABLE, None if calibrated_frames else "requires CALIBRATED pitch")},
        {"name": "heatmaps", **_kind(MEASURED if calibrated_frames else UNAVAILABLE, None if calibrated_frames else "requires calibrated positions")},
        {"name": "possession", **_kind(poss_d["summary"]["possession_share"]["kind"], poss_d["summary"]["possession_share"].get("reason"))},
        {"name": "passes", **_kind(pass_d["count"]["kind"], pass_d["count"].get("reason"))},
        {"name": "pass_direction_progression", **_kind(UNAVAILABLE if not attack_direction else ESTIMATED, None if attack_direction else "attack direction not supplied")},
        {"name": "team_shape", **_kind(ESTIMATED if any(teams[t]["shape"]["kind"] != UNAVAILABLE for t in (TEAM_1, TEAM_2)) else UNAVAILABLE, "visible players only")},
        {"name": "pass_completion_rate", **_kind(UNAVAILABLE, "failed passes cannot be observed reliably")},
        {"name": "formation", **_kind(UNAVAILABLE, "not implemented: requires all outfield players visible")},
        {"name": "defensive_pressure", **_kind(UNAVAILABLE, "not implemented")},
        {"name": "ball_detection_rate", **_kind(MEASURED)},
    ]
    return jsonable({"calibration": cal, "tracking": tracking, "ball": ball, "possession": poss_d, "passes": pass_d, "teams": teams,
                     "separation": spatial.separation(an, team_of, (TEAM_1, TEAM_2)), "players": players, "metric_catalog": catalog,
                     "legend": {MEASURED: "computed directly from calibrated tracked positions", ESTIMATED: "inferred from temporal evidence",
                                LOW_CONFIDENCE: "estimate with weak evidence", UNAVAILABLE: "cannot be computed; value is None"}})


def _kind(kind, reason=None):
    d = {"kind": kind}
    if reason: d["reason"] = reason
    return d
