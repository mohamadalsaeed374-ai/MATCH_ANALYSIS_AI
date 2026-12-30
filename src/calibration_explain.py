"""Turns a CalibrationResult into plain language for the calibration tool, and projects the fitted pitch back onto the image."""
from __future__ import annotations
import re
from typing import List
import numpy as np
from .homography import CalibrationResult, CALIBRATED, APPROXIMATE, apply_h
from .pitch_model import PitchModel

LABELS = {"CORNER": "corner", "HALF": "halfway line / touchline", "CC": "centre circle / halfway line", "CENTER": "centre spot",
          "PA": "penalty area", "GA": "goal area", "PEN": "penalty spot", "PARC": "penalty arc / box edge"}


def describe_landmark(name: str) -> str:
    side = {"L": "Left", "R": "Right"}.get(name[:2].rstrip("_"), "")
    parts = name.split("_"); body = parts[1:] if side else parts
    pos = "top" if "TOP" in body else "bottom" if "BOT" in body else ""
    kind = {"CORNER": "Corner flag", "PA": "Penalty area", "GA": "Goal area", "PEN": "Penalty spot", "PARC": "Penalty arc meets box"}.get(body[0] if body else "", "")
    if name == "CENTER": return "Centre spot"
    if name == "HALF_TOP": return "Halfway line meets top touchline"
    if name == "HALF_BOT": return "Halfway line meets bottom touchline"
    if name == "CC_TOP": return "Centre circle meets halfway line (top)"
    if name == "CC_BOT": return "Centre circle meets halfway line (bottom)"
    extra = {"GL": "goal-line corner", "IN": "inner corner"}.get(body[1], "") if len(body) > 1 else ""
    return " ".join(x for x in (side, kind, f"- {extra}" if extra else "", f"({pos})" if pos else "") if x)


_UNKNOWN = re.compile(r"^unknown landmark '(.*)'$")
_NAMED = re.compile(r"^'(.*?)': (.*)$")


def describe_rejection(raw: str, catalogue=None) -> str:
    """The engine's rejection reasons come in several shapes; present them all as  Ignored: 'NAME' - reason
    (with the landmark's plain-language description when it is a real pitch landmark)."""
    cat = catalogue if catalogue is not None else PitchModel().landmarks()
    m = _UNKNOWN.match(raw)
    name, reason = (m.group(1), "not a known pitch landmark") if m else (None, None)
    if name is None:
        m = _NAMED.match(raw)
        if m: name, reason = m.group(1), m.group(2)
    if name is None:
        return "Ignored: a malformed entry (not a landmark)" if raw == "malformed observation" else f"Ignored: {raw}"
    return f"Ignored: '{name}'" + (f" ({describe_landmark(name)})" if name in cat else "") + f" - {reason}"


def explain_calibration(res: CalibrationResult) -> dict:
    d: List[dict] = []; add = lambda level, text: d.append({"level": level, "text": text})
    if res.status == CALIBRATED:
        head = "Calibration accepted: positions, distances and speeds will be computed."
        add("info", "All checks passed: enough consistent landmarks, cross-validated, good coverage, plausible geometry.")
    elif res.status == APPROXIMATE:
        head = "Calibration is APPROXIMATE: positions will be shown flagged as approximate. Distances and speeds will NOT be computed."
    else:
        head = "Calibration REJECTED: no pitch positions, distances, speeds, heatmaps, possession or passes will be produced."
    tips = {"at least 4": "Mark at least 4 landmarks (6 or more is better) that are clearly visible.",
            "collinear": "Do not place all landmarks on one line: include points from different lines of the pitch.",
            "unique": "Three of four landmarks lie on one line. Add a point that is off that line.",
            "MIRRORED": "Left/right labels look swapped: check that L_ and R_ landmarks belong to the correct ends of the pitch.",
            "not verifiable": "Add a 5th (and more) landmark so the fit can be checked against points it was not fitted to.",
            "small part of the pitch": "Spread the landmarks over a larger part of the visible pitch.",
            "cross-validated error": "Re-click the landmarks more precisely, or remove one that is hard to locate.",
            "behind the camera": "Landmarks look physically impossible: check the labels.",
            "no consistent homography": "The landmarks contradict each other: check for a mislabelled one.",
            "confidence": "Add more, better-spread landmarks."}
    for r in res.reasons:
        add("error" if res.status != APPROXIMATE else "warning", r)
        for k, t in tips.items():
            if k in r: add("tip", t); break
    for w in res.warnings: add("warning", w)
    if res.outliers: add("warning", "Landmarks that disagree with the others (check them): " + ", ".join(f"{n} ({describe_landmark(n)})" for n in res.outliers))
    cat = res.pitch.landmarks()
    for r in res.rejected: add("warning", describe_rejection(r, cat))
    return {"status": res.status, "confidence": round(float(res.confidence), 3), "headline": head, "can_place_positions": res.usable,
            "can_measure_distance_and_speed": res.allows_metric, "details": d,
            "quality": {"landmarks_used": res.n_inliers, "landmarks_given": res.n_input,
                        "reprojection_error_px": None if res.rmse_px is None else round(res.rmse_px, 2),
                        "cross_validated_error_m": None if res.loo_rmse_m is None else round(res.loo_rmse_m, 2),
                        "pitch_area_covered": round(res.spread, 3), "confidence_note": "heuristic score, not a probability"}}


def projected_pitch_lines(res: CalibrationResult, n_arc: int = 24) -> List[List[List[float]]]:
    """Pitch markings projected into the image (polylines of [x, y]); parts behind the camera are dropped. [] if no homography."""
    if res.H is None: return []
    seg, circles, arcs = res.pitch.drawing(); lines: List[List[List[float]]] = []
    def proj(pts):
        xy, w = apply_h(res.H, pts); cur, out = [], []
        for p in xy:
            if np.isnan(p).any() or abs(p[0]) > 1e5 or abs(p[1]) > 1e5:
                if len(cur) > 1: out.append(cur)
                cur = []
            else: cur.append([round(float(p[0]), 1), round(float(p[1]), 1)])
        if len(cur) > 1: out.append(cur)
        return out
    for a, b, c, e in seg: lines += proj([(a, b), (c, e)])
    for cx, cy, r in circles[:1]: lines += proj([(cx + r * np.cos(t), cy + r * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 2 * n_arc + 1)])
    for cx, cy, r, a0, a1 in arcs: lines += proj([(cx + r * np.cos(t), cy + r * np.sin(t)) for t in np.radians(np.linspace(a0, a1, n_arc))])
    return lines


def reprojection(res: CalibrationResult, landmarks: list) -> List[dict]:
    """Per landmark: where the fitted pitch says it should be vs where it was clicked (px)."""
    if res.H is None: return []
    cat = res.pitch.landmarks(); out = []
    for l in landmarks:
        n = l.get("name")
        if n not in cat: continue
        try: x, y = float(l["x"]), float(l["y"])
        except (TypeError, ValueError, KeyError): continue
        p = res.pitch_to_image([cat[n]])[0]
        if np.isnan(p).any(): continue
        out.append({"name": n, "clicked": [x, y], "fitted": [round(float(p[0]), 1), round(float(p[1]), 1)], "error_px": round(float(np.hypot(p[0] - x, p[1] - y)), 1),
                    "outlier": n in res.outliers})
    return out
