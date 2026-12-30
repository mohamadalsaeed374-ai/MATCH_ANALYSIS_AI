"""Shared vocabulary that labels every statistic with HOW it was obtained.

  measured        computed directly from calibrated tracked positions (no inference about events):
                  positions, distance, speed, heatmaps, detection counts
  estimated       inferred from temporal evidence: possession, passes, team shape from partially visible players
  low_confidence  an estimate backed by weak evidence (kept visible but flagged)
  unavailable     cannot be computed from the data: value is ALWAYS None, with a reason. Nothing is filled in.
"""
from __future__ import annotations
import math
from typing import Any
import numpy as np

MEASURED, ESTIMATED, LOW_CONFIDENCE, UNAVAILABLE = "measured", "estimated", "low_confidence", "unavailable"
KINDS = (MEASURED, ESTIMATED, LOW_CONFIDENCE, UNAVAILABLE)


def metric(kind: str, value: Any = None, reason: str | None = None, **extra) -> dict:
    if kind not in KINDS:
        raise ValueError(f"unknown metric kind {kind!r}")
    if kind == UNAVAILABLE:
        value = None                                  # an unavailable metric can never carry a number
    d = {"kind": kind, "value": value}
    if reason:
        d["reason"] = reason
    d.update(extra)
    return d


def unavailable(reason: str, **extra) -> dict:
    return metric(UNAVAILABLE, None, reason, **extra)


def jsonable(o: Any) -> Any:
    """Recursively convert numpy types / tuples / NaN to JSON-safe python values (NaN and inf become None)."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o
