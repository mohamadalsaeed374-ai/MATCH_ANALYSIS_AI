"""Per-match team settings, keyed by the SHA-256 of the video, so re-analysing the same recording reuses them."""
from __future__ import annotations
import hashlib, json, math
from pathlib import Path

OVERRIDES_PATH = Path(__file__).resolve().parents[1] / "data" / "team_overrides.json"
RATIO_RANGE = (1.0, 5.0)


def video_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _check_exclusion(e):
    """Two or more points on DIFFERENT frames are required; one point is not enough evidence."""
    points = e["points"]
    frames = {p["frame"] for p in points}
    if len(frames) < 2 or len(frames) != len(points):
        raise ValueError("an exclusion needs at least 2 points on different frames")
    for p in points:
        if type(p["frame"]) is not int or len(p["box"]) != 4 or not all(_number(v) for v in p["box"]):
            raise ValueError("invalid exclusion point")


def load(video_path, path=None):
    """(settings, warning). A missing entry gives ({}, None); a bad file gives the defaults and a warning."""
    path = Path(path or OVERRIDES_PATH)
    if not path.exists():
        return {}, None
    try:
        entry = json.loads(path.read_text(encoding="utf-8-sig")).get(video_sha256(video_path))
        if entry is None:
            return {}, None
        r = entry.get("min_sep_ratio")
        if r is not None and not (_number(r) and RATIO_RANGE[0] <= r <= RATIO_RANGE[1]):
            raise ValueError("min_sep_ratio out of range")
        for e in entry.get("exclude", []):
            _check_exclusion(e)
        return entry, None
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as ex:
        return {}, f"team override file ignored, defaults used: {ex}"


def _iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


class TrackExcluder:
    """Excludes a track only if ONE track id covers ALL evidence points of an entry.
    Track ids are never stored, so a new run with different numbering still works; if the tracker now separates
    the players correctly, nothing is excluded."""
    def __init__(self, entries=()):
        self.entries = list(entries)
        for e in self.entries:
            _check_exclusion(e)
        self.hits = [[None] * len(e["points"]) for e in self.entries]

    def observe(self, frame_idx, players):
        for i, e in enumerate(self.entries):
            for j, p in enumerate(e["points"]):
                if p["frame"] != frame_idx or not players:
                    continue
                best = max(players, key=lambda t: _iou(t.box, p["box"]))
                if _iou(best.box, p["box"]) >= 0.5:
                    self.hits[i][j] = int(best.track_id)

    def apply(self, assigner):
        """Returns (excluded track ids, notes)."""
        done, notes = [], []
        for e, hit in zip(self.entries, self.hits):
            if hit[0] is not None and len(set(hit)) == 1:
                assigner.exclude(hit[0], e.get("reason", "excluded by manual review"))
                done.append(hit[0])
            else:
                notes.append(f"team exclusion not applied (no single track matches its evidence): {e.get('reason', '')}")
        return done, notes
