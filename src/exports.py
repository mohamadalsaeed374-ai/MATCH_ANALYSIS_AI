"""Export builders (JSON / CSV). Every export carries provenance: synthetic test data is labelled in every row/field.
Unavailable values are exported as EMPTY cells with their kind (never 0)."""
from __future__ import annotations
import csv, io
from typing import Iterator, List
import config
from .metric_types import jsonable, KINDS

NOTICE = ("Statistics are per TRACK identity (one real player can span several ids) and describe players SEEN in the broadcast view. "
          "'measured' = from calibrated tracked positions; 'estimated' = inferred from temporal evidence; 'low_confidence' = weak evidence; "
          "'unavailable' = cannot be computed (empty value).")


def provenance_label(meta: dict) -> str:
    return "synthetic_test" if meta.get("synthetic") else "real_detector"


def _cell(v):
    if v is None: return ""
    if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r"): return "'" + v          # spreadsheet formula injection guard
    return v


def export_json(meta: dict, stats: dict, insights: list, passes: dict) -> dict:
    return jsonable({"identity": {"application": config.APP_NAME, "developed_and_owned_by": config.OWNER_NOTICE, "supervision": config.SUPERVISOR_NOTICE, "copyright": config.COPYRIGHT},
                     "data_provenance": provenance_label(meta), "synthetic_test_data": bool(meta.get("synthetic")),
                     "synthetic_warning": meta["warnings"][0] if meta.get("synthetic") else None, "notice": NOTICE, "metric_kinds": list(KINDS),
                     "match": meta, "statistics": stats, "insights": insights, "passes": passes})


def _csv(rows, header) -> str:
    buf = io.StringIO(); w = csv.writer(buf, lineterminator="\n"); w.writerow(header)
    for r in rows: w.writerow([_cell(c) for c in r])
    return buf.getvalue()


def players_csv(meta: dict, stats: dict) -> str:
    prov = provenance_label(meta); rows = []
    for key, p in stats["players"].items():
        d, sp, idc = p["distance_m"], p["speed"], p["identity_confidence"]
        rows.append([prov, key, p["role"], p["track_id"], p["team"], p["observed_frames"], p["calibrated_positions"], p["approximate_positions"],
                     d["value"], d["kind"], sp["value"]["avg_kmh"] if sp["value"] else None, sp["value"]["max_kmh"] if sp["value"] else None, sp["kind"],
                     idc["value"]["mean"] if idc["value"] else None])
    return _csv(rows, ["data_provenance", "key", "role", "track_id", "team", "observed_frames", "calibrated_positions", "approximate_positions",
                       "distance_m", "distance_kind", "avg_speed_kmh", "max_speed_kmh", "speed_kind", "identity_confidence_mean"])


def passes_csv(meta: dict, passes: dict) -> str:
    prov = provenance_label(meta)
    rows = [[prov, p["team"], p["from_id"], p["to_id"], p["start_frame"], p["end_frame"], p["length_m"], p["dx_m"], p["dy_m"], p["angle_deg"], p["kind"], p["confidence"],
             p["ball_coverage"], ";".join(p["flags"]), p["direction"], p["forward_m"], p["progressive"]] for p in passes["passes"]["passes"]]
    return _csv(rows, ["data_provenance", "team", "from_track_id", "to_track_id", "start_frame", "end_frame", "length_m", "dx_m", "dy_m", "angle_deg", "kind", "confidence",
                       "ball_coverage", "flags", "direction", "forward_m", "progressive"])


def trajectories_csv(meta: dict, analyzer, team_of, fps) -> Iterator[str]:
    prov = provenance_label(meta); yield ",".join(["data_provenance", "role", "track_id", "team", "frame", "time_s", "x_m", "y_m", "position_status", "uncertainty_m"]) + "\n"
    for (role, tid), pts in sorted(analyzer.trajectories.items()):
        team = team_of(tid) if role == "player" else "UNKNOWN"
        for f, x, y, st, unc in pts:
            yield ",".join(str(_cell(c)) for c in (prov, role, tid, team, f, "" if not meta["video"].get("fps_used") else round(f / meta["video"]["fps_used"], 3), x, y, st, "" if unc is None else unc)) + "\n"
