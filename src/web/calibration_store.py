"""Persistent manual pitch-calibration profiles per uploaded video.

Coordinates are ALWAYS original-video pixels (never preview-JPEG pixels). Every anchor is validated and fitted again
on the server before an atomic write. A rejected update leaves the previous saved profile untouched.
"""
from __future__ import annotations

import json, logging, os, threading, time
from pathlib import Path

from ..homography import Landmark, calibrate
from ..pitch_model import PitchModel
from .validation import ApiError, finite
from .videos import ID_RE

log = logging.getLogger("match_analysis_ai")
VERSION = 1


# Present (true) only when the user ticked or unticked "Size confirmed" for this profile's pitch size. Without it a
# stored value is only an inherited default (every profile saved before this field existed is read that way).
EXPLICIT = "pitch_confirmation_explicit"


def same_size(profile: dict, other: dict) -> bool:
    try:
        return all(abs(float(profile[k]) - float(other.get(k, d))) < 1e-6 for k, d in (("pitch_length", 105.0), ("pitch_width", 68.0)))
    except (KeyError, TypeError, ValueError):
        return False


def _inherit_confirmation(profile: dict, defaults) -> dict:
    """Effective value (never written back): a non-explicit 'false' follows a confirmed global setting of the SAME size."""
    d = defaults or {}
    if (profile.get(EXPLICIT) is not True and profile.get("pitch_dimensions_confirmed") is False
            and d.get("pitch_dimensions_confirmed") is True and same_size(profile, d)):
        return {**profile, "pitch_dimensions_confirmed": True}
    return profile


class ManualCalibrationStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _path(self, vid) -> Path:
        if not isinstance(vid, str) or not ID_RE.match(vid):
            raise KeyError(vid)
        return self.root / f"{vid}.json"

    @staticmethod
    def _empty(video_meta, defaults) -> dict:
        defaults = defaults or {}
        return {
            "version": VERSION,
            "video_id": video_meta["id"],
            "coordinate_space": "original_video",
            "video_width": int(video_meta["width"]),
            "video_height": int(video_meta["height"]),
            "pitch_length": float(defaults.get("pitch_length", 105.0)),
            "pitch_width": float(defaults.get("pitch_width", 68.0)),
            "pitch_dimensions_confirmed": bool(defaults.get("pitch_dimensions_confirmed", False)),
            "stride": int(defaults.get("default_stride", 1)),
            "anchors": [],
            "checks": [],
            "updated_utc": None,
            "load_warning": None,
        }

    def get(self, video_meta, defaults=None) -> dict:
        p = self._path(video_meta["id"])
        with self._lock:
            if not p.is_file():
                return self._empty(video_meta, defaults)
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if not isinstance(data, dict) or data.get("version") != VERSION or data.get("video_id") != video_meta["id"]:
                    raise ValueError("unsupported or mismatched calibration profile")
                if not isinstance(data.get("anchors"), list) or not isinstance(data.get("checks"), list):
                    raise ValueError("incomplete calibration profile")
                out = dict(data)
                out["coordinate_space"] = "original_video"
                out["video_width"] = int(video_meta["width"])
                out["video_height"] = int(video_meta["height"])
                out["load_warning"] = None
                return _inherit_confirmation(out, defaults)
            except Exception as e:
                log.warning("saved manual calibration for %s could not be read: %s", video_meta["id"], e)
                out = self._empty(video_meta, defaults)
                out["load_warning"] = f"A saved calibration file could not be read and was not used ({e.__class__.__name__}). Saving a new valid calibration will replace it."
                return out

    def put(self, video_meta, payload: dict, defaults=None) -> dict:
        if not isinstance(payload, dict):
            raise ApiError(400, "bad_request", "calibration profile must be a JSON object")
        unknown = set(payload) - {"pitch_length", "pitch_width", "pitch_dimensions_confirmed", "stride", "anchors", EXPLICIT}
        if unknown:
            raise ApiError(400, "bad_request", f"unknown calibration field(s): {', '.join(sorted(unknown))}")
        defaults = defaults or {}
        length = finite(payload.get("pitch_length", defaults.get("pitch_length", 105.0)), "pitch_length", 90, 120)
        width = finite(payload.get("pitch_width", defaults.get("pitch_width", 68.0)), "pitch_width", 45, 90)
        size = {"pitch_length": length, "pitch_width": width}
        inherited = bool(defaults.get("pitch_dimensions_confirmed", False)) and same_size(size, defaults)
        confirmed = payload.get("pitch_dimensions_confirmed", inherited)
        if not isinstance(confirmed, bool):
            raise ApiError(400, "bad_request", "pitch_dimensions_confirmed must be true or false")
        explicit = payload.get(EXPLICIT, False)
        if not isinstance(explicit, bool):
            raise ApiError(400, "bad_request", f"{EXPLICIT} must be true or false")
        if EXPLICIT not in payload:          # a caller unaware of the field must not erase an earlier explicit choice
            old = self.get(video_meta)
            if old.get(EXPLICIT) is True and same_size(size, old):
                if "pitch_dimensions_confirmed" not in payload:
                    confirmed = old["pitch_dimensions_confirmed"]
                explicit = confirmed == old["pitch_dimensions_confirmed"]
        stride = payload.get("stride", defaults.get("default_stride", 1))
        if isinstance(stride, bool) or not isinstance(stride, int) or not 1 <= stride <= 30:
            raise ApiError(400, "bad_request", "stride must be an integer between 1 and 30")
        try:
            pm = PitchModel(length, width, not confirmed)
        except ValueError as e:
            raise ApiError(400, "bad_request", str(e))

        anchors_in = payload.get("anchors")
        if not isinstance(anchors_in, list) or len(anchors_in) > 50:
            raise ApiError(400, "bad_request", "anchors must be a list of at most 50 entries")

        vw, vh = int(video_meta["width"]), int(video_meta["height"])
        max_frame = int(video_meta.get("frame_count") or 0)
        cat = pm.landmarks()
        clean, checks, seen_frames = [], [], set()

        # Validate EVERY anchor before touching disk (atomic all-or-nothing update).
        for idx, a in enumerate(anchors_in):
            if not isinstance(a, dict) or set(a) - {"frame", "landmarks"}:
                raise ApiError(400, "bad_request", f"anchor {idx} must contain only frame and landmarks")
            f = a.get("frame")
            if isinstance(f, bool) or not isinstance(f, int) or f < 0 or (max_frame and f >= max_frame) or f > 10**8:
                raise ApiError(400, "bad_request", f"anchor {idx}: frame must be an integer within the video frame range (0..{max(max_frame - 1, 0)})")
            if f in seen_frames:
                raise ApiError(400, "bad_request", f"duplicate calibration anchor for frame {f}")
            seen_frames.add(f)
            lms = a.get("landmarks")
            if not isinstance(lms, list) or not 4 <= len(lms) <= 40:
                raise ApiError(400, "bad_request", f"anchor at frame {f} must contain between 4 and 40 landmarks")
            clean_lms = []
            for j, l in enumerate(lms):
                if not isinstance(l, dict) or set(l) - {"name", "x", "y", "confidence"}:
                    raise ApiError(400, "bad_request", f"anchor at frame {f}: malformed landmark {j}")
                name = l.get("name")
                if not isinstance(name, str) or name not in cat:
                    raise ApiError(400, "bad_request", f"anchor at frame {f}: unknown landmark {name!r}")
                x = finite(l.get("x"), f"{name}.x", 0, vw)
                y = finite(l.get("y"), f"{name}.y", 0, vh)
                c = finite(l.get("confidence", 1.0), f"{name}.confidence", 0, 1)
                clean_lms.append({"name": name, "x": x, "y": y, "confidence": c})
            obs = [Landmark(l["name"], l["x"], l["y"], l["confidence"]) for l in clean_lms]
            res = calibrate(obs, (vh, vw), pm)
            if not res.usable:
                why = "; ".join(res.reasons[:3]) or "landmarks did not form a usable calibration"
                raise ApiError(400, "bad_calibration", f"anchor at frame {f} was rejected ({res.status}): {why}",
                               "Check landmark labels and positions, spread them over the pitch, and run Check fit first.")
            clean.append({"frame": f, "landmarks": clean_lms})
            checks.append({"frame": f, "status": res.status, "confidence": round(float(res.confidence), 3),
                           "allows_metric": res.allows_metric, "n_inliers": int(res.n_inliers),
                           "loo_rmse_m": None if res.loo_rmse_m is None else round(float(res.loo_rmse_m), 3)})

        clean.sort(key=lambda a: a["frame"])
        checks.sort(key=lambda c: c["frame"])
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        data = {
            "version": VERSION,
            "video_id": video_meta["id"],
            "coordinate_space": "original_video",
            "video_width": vw,
            "video_height": vh,
            "pitch_length": length,
            "pitch_width": width,
            "pitch_dimensions_confirmed": confirmed,
            "stride": stride,
            "anchors": clean,
            "checks": checks,
            "updated_utc": now,
            "load_warning": None,
        }
        if explicit:
            data[EXPLICIT] = True
        p = self._path(video_meta["id"])
        with self._lock:
            tmp = p.with_suffix(".json.part")
            tmp.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8")
            os.replace(tmp, p)
        return _inherit_confirmation(data, defaults)

    def delete(self, video_id) -> None:
        try:
            p = self._path(video_id)
        except KeyError:
            return
        with self._lock:
            p.unlink(missing_ok=True)
