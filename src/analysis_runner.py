"""End-to-end analysis: video -> detector -> tracking -> team assignment -> calibration -> tactical analysis -> statistics,
persisted to disk so a finished analysis can be reopened without touching the video again.

Provenance: every saved analysis records which detector produced it. A detector must declare `kind`:
  "yolo"            real detection (src/detector.py)
  "synthetic_test"  TEST ONLY (tests/synthetic_detector.py). Such an analysis is flagged `synthetic=True` in meta, and the
                    flag follows it into the API, exports and reports. It must never be presented as real football analysis.
Files written (inside a temporary directory that is atomically renamed on success; cancel/failure leaves nothing behind):
  meta.json  stats.json  state.json (analyzer state)  teams.json  frames.jsonl + frames_index.json (per-frame tracking/tactical)"""
from __future__ import annotations
import json, math, os, pickle, shutil, tempfile, time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, NamedTuple, Optional

import config
from . import team_overrides
from .anchor_registration import AnchorRegistrar
from .homography import PitchCalibrator, Landmark, calibrate, merge_backward
from .match_statistics import build_match_statistics
from .metric_types import jsonable
from .pitch_model import PitchModel
from .tactical_analyzer import TacticalAnalyzer
from .team_assigner import TeamAssigner
from .tracking_pipeline import TrackingPipeline
from .video_processor import CancelToken, iter_frames, probe, VideoError
from .detector import ModelMissingError

SCHEMA_VERSION = 1
KINDS = ("yolo", "synthetic_test")
BACKENDS = ("auto", "builtin", "ultralytics-botsort", "ultralytics-bytetrack")
PERSON_COLUMNS = ["role", "id", "x1", "y1", "x2", "y2", "score", "id_conf", "ambiguous", "px", "py", "pstatus", "unc"]
BALL_COLUMNS = ["status", "x", "y", "px", "py", "pstatus", "unc", "score"]
ROLE_CODE = {"player": "p", "goalkeeper": "g", "referee": "r"}


class AnalysisError(Exception):
    def __init__(self, code: str, message: str, hint: str = ""):
        super().__init__(message); self.code, self.message, self.hint = code, message, hint


class AnalysisCancelled(Exception):
    pass


class _Step(NamedTuple):
    """The only per-frame tracking data kept in RAM between the two passes (what calibration propagation needs)."""
    camera_motion: object
    scene_cut: bool


def _num(v, name, lo=None, hi=None, integer=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"{name} must be a finite number")
    if integer and int(v) != v:
        raise ValueError(f"{name} must be an integer")
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise ValueError(f"{name} must be between {lo} and {hi}")
    return int(v) if integer else float(v)


@dataclass
class AnalysisOptions:
    stride: int = 1
    backend: str = "auto"
    device: str = "auto"
    weights: Optional[str] = None            # FILE NAME inside models/ only (never a path: loading weights can execute code)
    imgsz: Optional[int] = None              # detector input size; None = the detector default (1280). A multiple of 32 in 320..1920
    pitch_length: float = 105.0
    pitch_width: float = 68.0
    pitch_dimensions_confirmed: bool = False
    anchors: list = field(default_factory=list)
    fps_override: Optional[float] = None
    max_frames: Optional[int] = None
    min_sep_ratio: Optional[float] = None    # None = per-match override, else TeamAssigner default

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "AnalysisOptions":
        d = dict(d or {}); unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown option(s): {', '.join(sorted(unknown))}")
        o = cls()
        if "stride" in d: o.stride = _num(d["stride"], "stride", 1, 30, True)
        if "backend" in d:
            if d["backend"] not in BACKENDS: raise ValueError(f"backend must be one of {BACKENDS}")
            o.backend = d["backend"]
        if "device" in d:
            if d["device"] not in ("auto", "cuda", "cpu"): raise ValueError("device must be auto, cuda or cpu")
            o.device = d["device"]
        if d.get("weights") is not None:
            w = d["weights"]
            if not isinstance(w, str) or w != Path(w).name or "\\" in w or not w.lower().endswith(".pt") or w.startswith("."):
                raise ValueError("weights must be a plain .pt file name located in the models folder")
            o.weights = w
        if d.get("imgsz") is not None:
            o.imgsz = _num(d["imgsz"], "imgsz", 320, 1920, True)
            if o.imgsz % 32: raise ValueError("imgsz must be a multiple of 32")
        if "pitch_length" in d: o.pitch_length = _num(d["pitch_length"], "pitch_length", 90, 120)
        if "pitch_width" in d: o.pitch_width = _num(d["pitch_width"], "pitch_width", 45, 90)
        if "pitch_dimensions_confirmed" in d: o.pitch_dimensions_confirmed = bool(d["pitch_dimensions_confirmed"])
        if d.get("fps_override") is not None: o.fps_override = _num(d["fps_override"], "fps_override", 1, 240)
        if d.get("max_frames") is not None: o.max_frames = _num(d["max_frames"], "max_frames", 1, 10**7, True)
        if d.get("min_sep_ratio") is not None: o.min_sep_ratio = _num(d["min_sep_ratio"], "min_sep_ratio", *team_overrides.RATIO_RANGE)
        anchors = d.get("anchors", [])
        if not isinstance(anchors, list) or len(anchors) > 50: raise ValueError("anchors must be a list of at most 50 entries")
        clean = []
        for a in anchors:
            if not isinstance(a, dict) or set(a) - {"frame", "landmarks"}: raise ValueError("each anchor needs frame and landmarks")
            lms = a.get("landmarks")
            if not isinstance(lms, list) or len(lms) > 40: raise ValueError("landmarks must be a list of at most 40 entries")
            clean.append({"frame": _num(a.get("frame"), "anchor frame", 0, 10**8, True),
                          "landmarks": [{"name": str(l.get("name")), "x": l.get("x"), "y": l.get("y"), "confidence": l.get("confidence", 1.0)}
                                        for l in lms if isinstance(l, dict)]})
        o.anchors = sorted(clean, key=lambda a: a["frame"])
        PitchModel(o.pitch_length, o.pitch_width)                                  # validates the range
        return o

    def to_dict(self):
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def _provenance(detector) -> dict:
    kind = getattr(detector, "kind", None)
    if kind not in KINDS:
        raise AnalysisError("invalid_detector", f"detector must declare kind in {KINDS} (got {kind!r})")
    return {"kind": kind, "synthetic": kind != "yolo" or bool(getattr(detector, "is_synthetic", False)), "name": type(detector).__name__,
            "device": getattr(detector, "device", None), "weights": getattr(detector, "weights_name", None),
            "imgsz": getattr(detector, "imgsz", None)}


def _time_s(idx, fps, pts_ms):
    """Record time in seconds. Prefer the TRUE container timestamp (exact for variable-frame-rate video, Stage 3.1 finding);
    fall back to idx / fps. None when the frame rate is unknown (time is then unavailable, as before)."""
    if not fps: return None
    if pts_ms is not None: return round(pts_ms / 1000.0, 3)
    return round(idx / fps, 3)


def _record(idx, fps, ft, tf, pts_ms=None) -> dict:
    people = []
    outs = [(r, o) for r, a in (("player", ft.players), ("goalkeeper", ft.goalkeepers), ("referee", ft.referees)) for o in a]
    for (role, o), p in zip(outs, tf.points):
        x1, y1, x2, y2 = (round(float(v), 1) for v in o.box)
        xy = p.pitch_xy
        people.append([ROLE_CODE[role], int(o.track_id), x1, y1, x2, y2, round(float(o.score), 3),
                       None if o.id_confidence is None else round(float(o.id_confidence), 3), int(bool(o.ambiguous)),
                       None if xy is None else round(xy[0], 2), None if xy is None else round(xy[1], 2), p.status,
                       None if p.uncertainty_m is None else round(float(p.uncertainty_m), 2)])
    ball = None
    if ft.ball is not None and ft.ball.position is not None and ft.ball.status != "lost":
        tb = tf.ball or {}; pxy = tb.get("pitch_xy")
        ball = [ft.ball.status, round(float(ft.ball.position[0]), 1), round(float(ft.ball.position[1]), 1),
                None if not pxy else pxy[0], None if not pxy else pxy[1], tb.get("status", "unavailable"), tb.get("uncertainty_m"),
                None if ft.ball.score is None else round(float(ft.ball.score), 3)]
    return {"f": idx, "t": _time_s(idx, fps, pts_ms), "cal": [tf.calibration["status"], tf.calibration["confidence"]],
            "cut": int(bool(ft.scene_cut)), "cr": int(bool(ft.camera_reliable)), "p": people, "b": ball}


def _write_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(jsonable(obj), separators=(",", ":"), allow_nan=False), encoding="utf-8"); os.replace(tmp, path)


def run_analysis(video_path, work_dir, options: AnalysisOptions, detector, token: Optional[CancelToken] = None,
                 progress: Optional[Callable[[int, Optional[int], int], None]] = None, display_name: Optional[str] = None) -> dict:
    prov = _provenance(detector)
    work = Path(work_dir); work.mkdir(parents=True, exist_ok=True)
    started = time.time()
    try:
        info = probe(video_path)
    except VideoError as e:
        raise AnalysisError("video_unreadable", str(e)) from e
    fps = options.fps_override or (info.fps or None)
    stride = options.stride; eff_fps = (fps / stride) if fps else None
    total = math.ceil(info.frame_count / stride) if info.frame_count > 0 else None
    if options.max_frames and total: total = min(total, options.max_frames)
    pitch = PitchModel(options.pitch_length, options.pitch_width, not options.pitch_dimensions_confirmed)
    team_cfg, team_warning = team_overrides.load(video_path)
    ratio, ratio_source = options.min_sep_ratio, "option"
    if ratio is None:
        ratio = team_cfg.get("min_sep_ratio"); ratio_source = "match_override" if ratio is not None else "default"
    assigner = TeamAssigner() if ratio is None else TeamAssigner(min_sep_ratio=ratio)
    excluder = team_overrides.TrackExcluder(team_cfg.get("exclude", []))
    pipeline = TrackingPipeline(info.width, eff_fps or 25.0, backend=options.backend, team_assigner=assigner)
    calibrator = PitchCalibrator(pitch)
    registrar = AnchorRegistrar()
    analyzer = TacticalAnalyzer((info.height, info.width), eff_fps, assigner, pitch, frame_fps=fps)
    anchors = list(options.anchors); a_ptr = 0; calib_log: List[dict] = []
    offsets: List[list] = []; done = 0
    last_shape = (info.height, info.width)

    def skip_anchor(a, shape, why):
        lms = [Landmark(l.get("name"), l.get("x"), l.get("y"), l.get("confidence", 1.0)) for l in a["landmarks"] if isinstance(l, dict)]
        res = calibrate(lms, shape, pitch)
        calib_log.append({"requested_frame": a["frame"], "applied_frame": None, "adopted": False,
                          "skip_reason": why, "result": res.to_dict()})

    # Per-frame tracking results go to an anonymous temporary file, not RAM. It is removed as soon as it is closed,
    # which the `with` block does on success, failure and cancellation alike.
    with tempfile.TemporaryFile(prefix="tracks-", dir=work) as spool:
        # Pass 1 decodes, detects, tracks and propagates calibration forward. Projection waits for pass 2, because a later
        # anchor can only be propagated backwards once the camera motion up to it is known.
        steps: list = []; forward: list = []; adopted_at = {}
        pts = {}; pts_used = 0; pts_missing = 0
        gen = iter_frames(video_path, stride, token, pts_ms=pts)
        try:
            for idx, frame in gen:
                last_shape = frame.shape
                raw = detector.detect(frame)
                ft = pipeline.process(frame, raw, idx)
                excluder.observe(idx, ft.players)
                calibrator.advance_from_frame_tracks(ft)
                people = [t.box for t in (*ft.players, *ft.goalkeepers, *ft.referees)]
                calibrator.state = registrar.update(frame, people, ft.camera_motion, ft.scene_cut, calibrator.state)
                # Manual coordinates belong to the exact frame on which they were clicked. Applying them to a later
                # frame (e.g. frame 31's clicks on frame 32 because stride=2) silently calibrates the wrong camera pose.
                while a_ptr < len(anchors) and anchors[a_ptr]["frame"] < idx:
                    a = anchors[a_ptr]; a_ptr += 1
                    why = (f"anchor frame {a['frame']} is not on the analysed frame grid for stride {stride} "
                           f"(next processed frame is {idx}); re-save it on a processed frame") if a["frame"] % stride else \
                          f"anchor frame {a['frame']} could not be decoded before processed frame {idx}"
                    skip_anchor(a, frame.shape, why)
                while a_ptr < len(anchors) and anchors[a_ptr]["frame"] == idx:
                    a = anchors[a_ptr]; a_ptr += 1
                    lms = [Landmark(l["name"], l["x"], l["y"], l.get("confidence", 1.0)) for l in a["landmarks"]]
                    res = calibrator.set_anchor(lms, frame.shape, prefer_usable=True)
                    if calibrator.state is res:
                        adopted_at[len(steps)] = res
                        registrar.set_reference(frame, people, res)
                    calib_log.append({"requested_frame": a["frame"], "applied_frame": idx, "adopted": calibrator.state is res,
                                      "skip_reason": None if calibrator.state is res else "anchor did not produce a usable fit or did not replace the active calibration",
                                      "result": res.to_dict()})
                use_pts = None if options.fps_override else pts.get("last")        # a user-forced frame rate means "trust idx / fps"
                if fps:
                    if use_pts is None: pts_missing += 1
                    else: pts_used += 1
                pickle.dump((idx, ft, use_pts), spool, pickle.HIGHEST_PROTOCOL)
                steps.append(_Step(ft.camera_motion, ft.scene_cut)); forward.append(calibrator.state); done += 1
                if progress: progress(done, total, idx)
                if options.max_frames and done >= options.max_frames:
                    break
        except ModelMissingError as e:
            raise AnalysisError("model_missing", str(e)) from e
        finally:
            gen.close()
        while a_ptr < len(anchors):
            a = anchors[a_ptr]; a_ptr += 1
            skip_anchor(a, last_shape, f"anchor frame {a['frame']} was beyond the processed range of this analysis")
        if token is not None and token.cancelled:
            raise AnalysisCancelled()
        if done == 0:
            raise AnalysisError("no_frames", "no frames could be decoded from the video")

        # Pass 2: same frame order as before, using the better of the forward and backward calibration.
        states = merge_backward(steps, forward, adopted_at, pitch)
        spool.seek(0)
        with open(work / "frames.jsonl", "wb") as out:
            for cal in states:
                if token is not None and token.cancelled:
                    raise AnalysisCancelled()
                idx, ft, use_pts = pickle.load(spool)        # written by pass 1 of this run; same order
                tf = analyzer.process(ft, cal)
                line = json.dumps(jsonable(_record(idx, fps, ft, tf, use_pts)), separators=(",", ":"), allow_nan=False).encode() + b"\n"
                offsets.append([idx, out.tell()]); out.write(line)

    excluded_tracks, team_notes = excluder.apply(assigner)
    assigner.fit()
    teams = assigner.export_assignments()
    stats = build_match_statistics(analyzer, assigner)
    warnings = []
    if stride > 1: warnings.append(f"frame stride {stride}: tracking and event detection are less reliable at low effective frame rates")
    if not fps: warnings.append("frame rate unknown: speeds, durations and time-based thresholds are unavailable")
    if not anchors: warnings.append("no pitch calibration was supplied: pitch positions, distances, speeds, heatmaps, possession and passes are unavailable")
    elif not any(c["adopted"] for c in calib_log): warnings.append("every calibration attempt was rejected or skipped: pitch-based metrics are unavailable")
    if pitch.dimensions_assumed: warnings.append(f"pitch size assumed {pitch.length:g} x {pitch.width:g} m (not confirmed): metric values scale with the real size")
    warnings += list(getattr(detector, "device_warnings", []) or [])
    warnings += list(getattr(detector, "model_warnings", []) or [])
    if pipeline.backend.startswith("ultralytics"): warnings.append(f"tracker backend {pipeline.backend} has not been validated in this project's test environment")
    if prov["synthetic"]: warnings.insert(0, "SYNTHETIC TEST DATA: produced by a test-only detector. This is NOT an analysis of real football footage.")
    warnings += ([team_warning] if team_warning else []) + team_notes
    last_idx = offsets[-1][0]
    meta = {"schema_version": SCHEMA_VERSION, "app_version": config.APP_VERSION, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "synthetic": prov["synthetic"], "provenance": prov, "tracker_backend": pipeline.backend,
            "video": {**{k: v for k, v in info.to_dict().items() if k != "path"}, "display_name": display_name or Path(video_path).name,
                      "fps_used": fps, "fps_known": bool(fps),
                      "time_source": ("container_pts" if pts_used and not pts_missing else "mixed_pts_and_index" if pts_used else "frame_index_over_fps") if fps else "unavailable"},
            "options": options.to_dict(), "stride": stride, "effective_fps": eff_fps, "frames_processed": done, "last_frame_index": last_idx,
            "processing_seconds": round(time.time() - started, 2), "calibration_log": calib_log, "calibration_registration": registrar.summary(),
            "calibration_frames": dict(analyzer.calibration_frames), "team_names": dict(assigner.team_names),
            "team_status": teams["status"],
            "team_settings": {"min_sep_ratio": assigner.min_sep_ratio, "source": ratio_source, "excluded_tracks": excluded_tracks}, "warnings": warnings, "person_columns": PERSON_COLUMNS, "ball_columns": BALL_COLUMNS}
    _write_json(work / "teams.json", teams); _write_json(work / "state.json", analyzer.export_state())
    _write_json(work / "stats.json", stats); _write_json(work / "frames_index.json", {"frames": [o[0] for o in offsets], "offsets": [o[1] for o in offsets]})
    _write_json(work / "meta.json", meta)
    return meta


def analyze_into_store(store, video_path, options: AnalysisOptions, detector, token: Optional[CancelToken] = None, progress=None,
                       display_name: Optional[str] = None) -> str:
    """Run the full pipeline and commit the result atomically. On cancel or ANY failure nothing is left behind
    (no partial match, no temp folder) and previously saved matches are untouched. Returns the new match id."""
    tmp = store.new_temp_dir()
    try:
        run_analysis(video_path, tmp, options, detector, token, progress, display_name)
        return store.commit(tmp)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True); raise
