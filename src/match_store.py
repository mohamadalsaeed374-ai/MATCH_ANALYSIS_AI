"""Persistent store of finished analyses: one folder per match under data/matches/<match_id>/.
Reads everything back WITHOUT re-running the video: frames, teams, analyzer state, statistics, heatmaps, passes, possession."""
from __future__ import annotations
import json, os, re, secrets, shutil, time
from bisect import bisect_left
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional

from .heatmap_generator import HeatmapGenerator
from .metric_types import jsonable
from .match_statistics import build_match_statistics
from .pass_analyzer import PassAnalyzer
from .possession_analyzer import PossessionAnalyzer
from .tactical_analyzer import TacticalAnalyzer
from .team_assigner import TEAM_1, TEAM_2, UNKNOWN
from .timeline import possession_timeline

MATCH_ID_RE = re.compile(r"^m-\d{8}-\d{6}-[0-9a-f]{6}$")


class StoreError(Exception):
    def __init__(self, code, message): super().__init__(message); self.code, self.message = code, message


class StoredTeams:
    """Adapter exposing the TeamAssigner interface (team_of) over saved assignments."""
    def __init__(self, data: dict):
        self.data = data; self.names = data.get("names", {})
        self._a = {int(k): v for k, v in data.get("assignments", {}).items()}

    def team_of(self, tid: int):
        a = self._a.get(int(tid))
        if a is None:
            return SimpleNamespace(label=UNKNOWN, confidence=0.0, n_samples=0, reason="no team evidence for this track")
        return SimpleNamespace(label=a["label"], confidence=a["confidence"], n_samples=a["n_samples"], reason=a["reason"])

    def display_name(self, label): return self.names.get(label, "Unknown")


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".part"); tmp.write_text(json.dumps(jsonable(obj), separators=(",", ":"), allow_nan=False), encoding="utf-8"); os.replace(tmp, path)


def parse_attack(s: Optional[str]) -> Optional[Dict[str, int]]:
    """'TEAM_1:1,TEAM_2:-1' -> {...}; raises ValueError on anything else."""
    if not s: return None
    out = {}
    for part in s.split(","):
        k, _, v = part.partition(":")
        if k not in (TEAM_1, TEAM_2) or v not in ("1", "-1", "+1"): raise ValueError("attack must look like TEAM_1:1,TEAM_2:-1")
        out[k] = int(v)
    return out


class MatchStore:
    def __init__(self, root):
        self.root = Path(root); self.root.mkdir(parents=True, exist_ok=True)
        self._an: Dict[str, TacticalAnalyzer] = {}; self._idx: Dict[str, dict] = {}; self._stats: Dict[tuple, dict] = {}
        self.cleanup_stale()

    # ---- identity / paths ----
    def _dir(self, match_id: str) -> Path:
        if not isinstance(match_id, str) or not MATCH_ID_RE.match(match_id):
            raise StoreError("bad_match_id", "invalid match id")
        d = self.root / match_id
        if not d.is_dir(): raise StoreError("not_found", "match not found")
        return d

    def exists(self, match_id) -> bool:
        try: self._dir(match_id); return True
        except StoreError: return False

    def new_temp_dir(self) -> Path:
        d = self.root / f".tmp-{secrets.token_hex(6)}"; d.mkdir(); return d

    def commit(self, temp_dir: Path) -> str:
        mid = f"m-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
        os.replace(temp_dir, self.root / mid)                               # atomic: a match either exists completely or not at all
        return mid

    def cleanup_stale(self):
        for d in self.root.glob(".tmp-*"): shutil.rmtree(d, ignore_errors=True)

    # ---- listing / meta ----
    def get_meta(self, match_id) -> dict: return _read(self._dir(match_id) / "meta.json")

    def list_matches(self) -> List[dict]:
        out = []
        for d in sorted(self.root.iterdir(), reverse=True):
            if d.is_dir() and MATCH_ID_RE.match(d.name) and (d / "meta.json").is_file():
                try: m = _read(d / "meta.json")
                except Exception: continue
                out.append({"id": d.name, "created_utc": m.get("created_utc"), "synthetic": m.get("synthetic", False), "display_name": m["video"]["display_name"],
                            "width": m["video"]["width"], "height": m["video"]["height"], "duration_s": m["video"].get("duration_s"),
                            "frames_processed": m["frames_processed"], "team_names": m.get("team_names")})
        return out

    def delete(self, match_id):
        d = self._dir(match_id); shutil.rmtree(d)
        for c in (self._an, self._idx): c.pop(match_id, None)
        for k in [k for k in self._stats if k[0] == match_id]: del self._stats[k]

    def update_meta(self, match_id, patch: dict) -> dict:
        d = self._dir(match_id); m = _read(d / "meta.json"); m.update(patch); _write(d / "meta.json", m); return m

    # ---- teams ----
    def load_teams(self, match_id) -> StoredTeams: return StoredTeams(_read(self._dir(match_id) / "teams.json"))

    def rename_teams(self, match_id, names: dict) -> dict:
        d = self._dir(match_id); t = _read(d / "teams.json"); m = _read(d / "meta.json")
        for k, v in names.items():
            if k not in (TEAM_1, TEAM_2): raise StoreError("bad_request", "only TEAM_1 and TEAM_2 can be renamed")
            if not isinstance(v, str) or not v.strip() or len(v.strip()) > 40: raise StoreError("bad_request", "team names must be 1-40 characters")
            t["names"][k] = v.strip(); m["team_names"][k] = v.strip()
        _write(d / "teams.json", t); _write(d / "meta.json", m); return dict(t["names"])

    # ---- analyzer / statistics ----
    def load_analyzer(self, match_id) -> TacticalAnalyzer:
        if match_id not in self._an:
            if len(self._an) >= 2: self._an.pop(next(iter(self._an)))
            self._an[match_id] = TacticalAnalyzer.from_state(_read(self._dir(match_id) / "state.json"))
        return self._an[match_id]

    def get_stats(self, match_id, attack: Optional[Dict[str, int]] = None) -> dict:
        d = self._dir(match_id); key = (match_id, tuple(sorted((attack or {}).items())))
        if key not in self._stats:
            if not attack: self._stats[key] = _read(d / "stats.json")
            else: self._stats[key] = build_match_statistics(self.load_analyzer(match_id), self.load_teams(match_id), attack_direction=attack)
        return self._stats[key]

    def heatmap(self, match_id, scope: str, team: Optional[str] = None, role: str = "player", track_id: Optional[int] = None,
                start: Optional[int] = None, end: Optional[int] = None, include_approximate: bool = False):
        an = self.load_analyzer(match_id); teams = self.load_teams(match_id); g = HeatmapGenerator(an.pitch)
        fr = (start if start is not None else 0, end if end is not None else 10**9) if (start is not None or end is not None) else None
        if scope == "team":
            if team not in (TEAM_1, TEAM_2): raise StoreError("bad_request", "team must be TEAM_1 or TEAM_2")
            return g.for_team(an, lambda t: teams.team_of(t).label, team, frame_range=fr, include_approximate=include_approximate)
        if scope == "player":
            if track_id is None: raise StoreError("bad_request", "id is required for a player heatmap")
            return g.for_track(an, role, track_id, frame_range=fr, include_approximate=include_approximate)
        if scope == "all":
            return g.for_all_players(an, frame_range=fr, include_approximate=include_approximate)
        raise StoreError("bad_request", "scope must be team, player or all")

    def get_passes(self, match_id, attack=None, include_low: bool = False) -> dict:
        an = self.load_analyzer(match_id); teams = self.load_teams(match_id)
        poss = PossessionAnalyzer().analyze(an, lambda t: teams.team_of(t).label); ps = PassAnalyzer().detect(poss, an, attack)
        kind = "low_confidence" if include_low else "estimated"
        return jsonable({"passes": ps.to_dict(), "networks": {t: ps.network(an, t, kind) for t in (TEAM_1, TEAM_2)},
                         "direction": {t: ps.direction_summary(t) for t in (TEAM_1, TEAM_2)}, "include_low_confidence": include_low})

    def get_possession(self, match_id, bins: int = 18) -> dict:
        stats = self.get_stats(match_id); meta = self.get_meta(match_id)
        return jsonable({"possession": stats["possession"], "timeline": possession_timeline(stats["possession"], meta["last_frame_index"] + 1, meta["video"].get("fps_used"), bins)})

    def trajectory(self, match_id, role: str, track_id: int) -> List[list]:
        return [list(p) for p in self.load_analyzer(match_id).trajectories.get((role, track_id), [])]

    # ---- frames ----
    def _index(self, match_id) -> dict:
        if match_id not in self._idx: self._idx[match_id] = _read(self._dir(match_id) / "frames_index.json")
        return self._idx[match_id]

    def read_frames(self, match_id, start: int = 0, end: Optional[int] = None, step: int = 1, limit: int = 1500) -> List[dict]:
        d = self._dir(match_id); ix = self._index(match_id); frames, offs = ix["frames"], ix["offsets"]
        teams = self.load_teams(match_id); meta = self.get_meta(match_id); cols, bcols = meta["person_columns"], meta["ball_columns"]
        i = bisect_left(frames, start); out = []; n = 0
        with open(d / "frames.jsonl", "rb") as fh:
            while i < len(frames) and len(out) < limit:
                if end is not None and frames[i] > end: break
                if n % max(1, step) == 0:
                    fh.seek(offs[i]); out.append(expand_record(json.loads(fh.readline()), teams, cols, bcols))
                i += 1; n += 1
        return out

    def frame_at(self, match_id, frame: int) -> Optional[dict]:
        """Nearest processed frame at or before `frame` (None before the first). `gap` = how many video frames earlier it is."""
        ix = self._index(match_id); i = bisect_left(ix["frames"], frame + 1) - 1
        if i < 0: return None
        rec = self.read_frames(match_id, ix["frames"][i], ix["frames"][i], limit=1)[0]; rec["gap"] = frame - rec["f"]; return rec


def expand_record(rec: dict, teams: StoredTeams, cols, bcols) -> dict:
    role_name = {"p": "player", "g": "goalkeeper", "r": "referee"}; people = []
    for row in rec["p"]:
        d = dict(zip(cols, row)); role = role_name[d["role"]]
        people.append({"role": role, "id": d["id"], "box": [d["x1"], d["y1"], d["x2"], d["y2"]], "score": d["score"], "id_confidence": d["id_conf"],
                       "ambiguous": bool(d["ambiguous"]), "pitch_xy": None if d["px"] is None else [d["px"], d["py"]], "status": d["pstatus"],
                       "uncertainty_m": d["unc"], "team": teams.team_of(d["id"]).label if role == "player" else UNKNOWN})
    b = rec["b"]; ball = None
    if b:
        bd = dict(zip(bcols, b)); ball = {"status": bd["status"], "xy": [bd["x"], bd["y"]], "pitch_xy": None if bd["px"] is None else [bd["px"], bd["py"]],
                                           "pitch_status": bd["pstatus"], "uncertainty_m": bd["unc"], "score": bd["score"]}
    return {"f": rec["f"], "t": rec["t"], "calibration": {"status": rec["cal"][0], "confidence": rec["cal"][1]}, "scene_cut": bool(rec["cut"]),
            "camera_reliable": bool(rec["cr"]), "people": people, "ball": ball}
