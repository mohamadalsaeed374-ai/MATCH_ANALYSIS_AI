"""Plain-language 'key insights' generated ONLY from real statistics. Each insight carries the kind of the evidence it restates.
An unavailable metric produces a sentence about its unavailability, never a number."""
from __future__ import annotations
from typing import Dict, List, Optional
from .metric_types import ESTIMATED, LOW_CONFIDENCE, MEASURED, UNAVAILABLE


def generate_insights(stats: dict, team_names: Optional[Dict[str, str]] = None, synthetic: bool = False) -> List[dict]:
    nm = lambda t: (team_names or {}).get(t, {"TEAM_1": "Team 1", "TEAM_2": "Team 2"}.get(t, t))
    out: List[dict] = []
    add = lambda text, kind, source: out.append({"text": text, "kind": kind, "source": source})
    if synthetic:
        add("SYNTHETIC TEST DATA: this analysis was produced by a test-only detector and is not an analysis of real football footage.", "info", "provenance")
    cal = stats["calibration"]
    if cal["calibrated_fraction"] < 0.5:
        add(f"The pitch was calibrated in only {cal['calibrated_fraction']:.0%} of the processed frames, so positions, distances, heatmaps and events are limited.", MEASURED, "calibration")

    ps = stats["possession"]["summary"]["possession_share"]
    if ps["kind"] == UNAVAILABLE:
        add(f"Possession could not be estimated: {ps.get('reason')}", UNAVAILABLE, "possession")
    else:
        v = ps["value"]; lead = max(v, key=v.get); other = "TEAM_2" if lead == "TEAM_1" else "TEAM_1"
        asg = stats["possession"]["summary"]["assigned_fraction"]
        add(f"{nm(lead)} had an estimated {v[lead]:.0%} of assigned possession ({nm(other)} {v[other]:.0%}); assigned time covers {asg:.0%} of the processed frames."
            + (" Evidence is weak." if ps["kind"] == LOW_CONFIDENCE else ""), ps["kind"], "possession")

    pc = stats["passes"]["count"]
    if pc["kind"] == UNAVAILABLE:
        add(f"No passes could be established: {pc.get('reason')}", UNAVAILABLE, "passes")
    else:
        add(f"{pc['value']} pass(es) were detected ({pc.get('estimated', 0)} estimated, {pc.get('low_confidence', 0)} low confidence). Pass completion is not available.", pc["kind"], "passes")

    best_s = best_d = None
    for p in stats["players"].values():
        if p["role"] != "player": continue
        s = p["speed"]
        if s["kind"] in (MEASURED, LOW_CONFIDENCE) and (best_s is None or s["value"]["max_kmh"] > best_s[1]["value"]["max_kmh"]): best_s = (p, s)
        d = p["distance_m"]
        if d["kind"] in (MEASURED, LOW_CONFIDENCE) and (best_d is None or d["value"] > best_d[1]["value"]): best_d = (p, d)
    if best_s:
        p, s = best_s; add(f"Highest measured speed: track ID {p['track_id']} ({nm(p['team']) if p['team'] != 'UNKNOWN' else 'team unknown'}) at {s['value']['max_kmh']:.1f} km/h. "
                           "Maximum speed is noise-sensitive and one real player can span several IDs.", s["kind"], "speed")
    if best_d:
        p, d = best_d; add(f"Longest measured distance: track ID {p['track_id']} with {d['value']:.0f} m" + (" (lower bound: calibrated coverage is incomplete)" if d.get("is_lower_bound") else "") + ".", d["kind"], "distance")

    br = stats["ball"]["detection_rate"]["value"]
    if br is not None:
        add(f"The ball was detected in {br:.0%} of the processed frames." + (" Possession and pass estimates are limited by the low ball visibility." if br < 0.3 else ""), MEASURED, "ball")
    return out
