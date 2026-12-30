"""Possession over time from possession SEQUENCES. A bin with no assigned time is None (unknown), never 0 or 50/50."""
from __future__ import annotations
from typing import List, Optional


def possession_timeline(poss: dict, total_frames: int, fps: Optional[float], bins: int = 18) -> List[dict]:
    bins = max(1, int(bins)); total = max(1, int(total_frames)); seqs = poss.get("sequences", []) if poss else []
    edges = [round(total * i / bins) for i in range(bins + 1)]; out = []
    for b in range(bins):
        b0, b1 = edges[b], edges[b + 1]
        if b1 <= b0: continue
        acc = {"TEAM_1": 0, "TEAM_2": 0}
        for s in seqs:
            ov = min(s["end_frame"] + 1, b1) - max(s["start_frame"], b0)
            if ov > 0 and s["team"] in acc: acc[s["team"]] += ov
        assigned = acc["TEAM_1"] + acc["TEAM_2"]
        out.append({"start_frame": b0, "end_frame": b1 - 1, "start_s": None if not fps else round(b0 / fps, 2), "end_s": None if not fps else round(b1 / fps, 2),
                    "shares": None if assigned == 0 else {k: round(v / assigned, 4) for k, v in acc.items()},
                    "assigned_fraction": round(assigned / (b1 - b0), 4)})
    return out
