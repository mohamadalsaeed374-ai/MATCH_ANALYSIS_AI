"""Persistent user settings (data/settings.json) with strict validation. Unknown keys are rejected."""
from __future__ import annotations
import json, os
from pathlib import Path
from .validation import ApiError, finite

DEFAULTS = {"device": "auto", "tracker_backend": "auto", "default_stride": 1, "pitch_length": 105.0, "pitch_width": 68.0,
            "pitch_dimensions_confirmed": False, "show_approximate_positions": True}
BACKENDS = ("auto", "builtin", "ultralytics-botsort", "ultralytics-bytetrack")


def validate(patch: dict) -> dict:
    out = {}
    for k, v in patch.items():
        if k not in DEFAULTS: raise ApiError(400, "bad_request", f"unknown setting '{k}'")
        if k == "device":
            if v not in ("auto", "cuda", "cpu"): raise ApiError(400, "bad_request", "device must be auto, cuda or cpu")
        elif k == "tracker_backend":
            if v not in BACKENDS: raise ApiError(400, "bad_request", f"tracker_backend must be one of {BACKENDS}")
        elif k == "default_stride":
            if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 30: raise ApiError(400, "bad_request", "default_stride must be an integer 1-30")
        elif k == "pitch_length": v = finite(v, k, 90, 120)
        elif k == "pitch_width": v = finite(v, k, 45, 90)
        else:
            if not isinstance(v, bool): raise ApiError(400, "bad_request", f"{k} must be true or false")
        out[k] = v
    return out


class SettingsStore:
    def __init__(self, path):
        self.path = Path(path); self.load_warning = None

    def get(self) -> dict:
        data = dict(DEFAULTS)
        if self.path.is_file():
            try: data.update(validate(json.loads(self.path.read_text(encoding="utf-8"))))
            except Exception: self.load_warning = "settings file was unreadable: defaults are in use"
        return data

    def update(self, patch: dict) -> dict:
        if not isinstance(patch, dict): raise ApiError(400, "bad_request", "settings must be a JSON object")
        data = self.get(); data.update(validate(patch)); tmp = self.path.with_suffix(".part")
        tmp.write_text(json.dumps(data), encoding="utf-8"); os.replace(tmp, self.path); return data
