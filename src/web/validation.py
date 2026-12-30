"""Request validation helpers. User-supplied text never becomes part of a file-system path."""
from __future__ import annotations
import math, re, unicodedata
from typing import Optional


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, hint: str = ""):
        super().__init__(message); self.status, self.code, self.message, self.hint = status, code, message, hint

    def to_dict(self):
        return {"error": {"code": self.code, "message": self.message, **({"hint": self.hint} if self.hint else {})}}


_SAFE = re.compile(r"[^A-Za-z0-9._ ()\-]")


def sanitize_display_name(name) -> str:
    """Display-only file name: no directories, no control/odd characters, bounded length. Never used as a path."""
    s = unicodedata.normalize("NFKC", str(name or "")).replace("\\", "/").split("/")[-1]
    s = _SAFE.sub("_", s); s = re.sub(r"_{2,}", "_", s).strip(" .")
    if len(s) > 80:
        stem, dot, ext = s.rpartition("."); s = (stem[: 80 - len(ext) - 1] + "." + ext) if dot and len(ext) <= 6 else s[:80]
    return s or "video"


def q_int(args, key: str, default: Optional[int] = None, lo: Optional[int] = None, hi: Optional[int] = None) -> Optional[int]:
    raw = args.get(key)
    if raw is None or raw == "":
        return default
    try:
        v = int(raw)
    except (TypeError, ValueError):
        raise ApiError(400, "bad_request", f"query parameter '{key}' must be an integer")
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise ApiError(400, "bad_request", f"query parameter '{key}' must be between {lo} and {hi}")
    return v


def q_float(args, key: str, default: Optional[float] = None, lo: Optional[float] = None, hi: Optional[float] = None) -> Optional[float]:
    raw = args.get(key)
    if raw is None or raw == "":
        return default
    try:
        v = float(raw)
    except (TypeError, ValueError):
        raise ApiError(400, "bad_request", f"query parameter '{key}' must be a number")
    return finite(v, key, lo, hi)


def q_bool(args, key: str, default: bool = False) -> bool:
    raw = args.get(key)
    if raw is None: return default
    if raw in ("1", "true", "yes"): return True
    if raw in ("0", "false", "no", ""): return False
    raise ApiError(400, "bad_request", f"query parameter '{key}' must be 0 or 1")


def finite(v, name: str, lo=None, hi=None) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ApiError(400, "bad_request", f"'{name}' must be a finite number")
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise ApiError(400, "bad_request", f"'{name}' must be between {lo} and {hi}")
    return float(v)
