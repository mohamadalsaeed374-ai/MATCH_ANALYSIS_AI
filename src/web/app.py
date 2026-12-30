"""Flask application factory: local JSON API + static single-page dashboard.
SECURITY MODEL: the server is meant to run on 127.0.0.1 only (app.py never offers another host). Defence in depth against other web pages
or DNS-rebinding attacks that can reach localhost: Host must be loopback; every mutating request needs the X-MAI-Client header and, if an
Origin is sent, it must be this server; strict Content-Security-Policy; no user text is ever used in a file path."""
from __future__ import annotations
import json, logging, os, platform, shutil
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

import cv2, numpy as np
from flask import Blueprint, Flask, Response, jsonify, request, send_file, send_from_directory
from werkzeug.exceptions import HTTPException

import config
from .. import exports
from ..analysis_runner import AnalysisOptions
from ..calibration_explain import describe_landmark, explain_calibration, projected_pitch_lines, reprojection
from ..detector_factory import INSTALL_HINT, create_detector, detector_status
from ..heatmap_generator import render_heatmap
from ..homography import Landmark, calibrate
from ..insights import generate_insights
from ..logging_setup import recent_problems, setup_logging
from ..match_store import MatchStore, StoreError, parse_attack
from ..prerun_check import run_checks
from ..pitch_model import PitchModel
from ..video_processor import VideoError, validate_extension
from .jobs import JobManager
from .calibration_store import ManualCalibrationStore, EXPLICIT, same_size
from .settings_store import SettingsStore
from .validation import ApiError, finite, q_bool, q_float, q_int, sanitize_display_name
from .videos import MIMES, VideoRegistry

log = logging.getLogger("match_analysis_ai")
LOOPBACK = {"127.0.0.1", "localhost", "[::1]"}
ROLES = ("player", "goalkeeper", "referee")
CSP = "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"


def _real_factory(options: AnalysisOptions):
    weights = str(config.MODEL_DIR / options.weights) if options.weights else None
    return create_detector(weights, options.device, imgsz=options.imgsz)


def create_app(data_dir=None, detector_factory: Optional[Callable[[AnalysisOptions], object]] = None, max_upload_bytes: Optional[int] = None) -> Flask:
    """`detector_factory` exists for TESTS ONLY (it is the single place a non-YOLO detector can enter the application)."""
    data = Path(data_dir or config.DATA_DIR); data.mkdir(parents=True, exist_ok=True); log_file = setup_logging(data / "logs")
    store = MatchStore(data / "matches"); videos = VideoRegistry(data / "input_videos"); settings = SettingsStore(data / "settings.json")
    manual_calibrations = ManualCalibrationStore(data / "manual_calibrations")
    injected = detector_factory is not None; jobs = JobManager(store, videos, detector_factory or _real_factory); max_upload = max_upload_bytes or config.MAX_UPLOAD_BYTES
    app = Flask(__name__, static_folder=str(config.BASE_DIR / "static"), static_url_path="/static")
    app.extensions["mai"] = type("State", (), dict(store=store, videos=videos, settings=settings, jobs=jobs, manual_calibrations=manual_calibrations, injected=injected, data=data, log_file=log_file))()
    api = Blueprint("api", __name__, url_prefix="/api")

    # ------------------------------------------------------------------ security & errors
    def host_ok() -> bool:
        h = request.host; h = h[: h.rindex(":")] if ":" in h and not h.endswith("]") else h
        return h in LOOPBACK

    @app.before_request
    def guard():
        if not host_ok(): raise ApiError(403, "bad_host", "this server only answers on 127.0.0.1 / localhost")
        if request.method in ("POST", "PUT", "DELETE", "PATCH"):
            if request.headers.get("X-MAI-Client") != "1": raise ApiError(403, "missing_client_header", "mutating requests must come from the application (X-MAI-Client header)")
            o = request.headers.get("Origin")
            if o and urlparse(o).netloc != request.host: raise ApiError(403, "bad_origin", "cross-origin requests are not allowed")

    @app.after_request
    def headers(resp):
        resp.headers.update({"Content-Security-Policy": CSP, "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY"})
        if request.path.startswith("/api/") and "Cache-Control" not in resp.headers: resp.headers["Cache-Control"] = "no-store"
        elif not request.path.startswith("/api/"): resp.headers["Cache-Control"] = "no-cache"          # app files: always revalidate, so an update never serves a stale module
        return resp

    @app.errorhandler(ApiError)
    def _api_error(e):
        if e.status >= 500: log.error("API %s %s -> %s %s: %s", request.method, request.path, e.status, e.code, e)
        elif e.code in ("model_missing", "bad_host", "bad_origin"): log.warning("API %s %s refused: %s (%s)", request.method, request.path, e.code, e)
        return jsonify(e.to_dict()), e.status

    @app.errorhandler(StoreError)
    def _store_error(e): return jsonify({"error": {"code": e.code, "message": e.message}}), {"not_found": 404, "bad_match_id": 404, "bad_request": 400}.get(e.code, 400)

    @app.errorhandler(HTTPException)
    def _http_error(e): return jsonify({"error": {"code": e.name.lower().replace(" ", "_"), "message": e.description}}), e.code

    @app.errorhandler(Exception)
    def _unexpected(e):
        log.exception("unhandled error on %s %s", request.method, request.path)
        return jsonify({"error": {"code": "internal_error", "message": "unexpected server error" + (f" (details are in the log file: {Path(log_file).as_posix()})" if log_file else " (see the console log)")}}), 500

    def body() -> dict:
        if request.content_length and request.content_length > config.MAX_JSON_BYTES: raise ApiError(413, "too_large", "request body too large")
        d = request.get_json(silent=True)
        if not isinstance(d, dict): raise ApiError(400, "bad_request", "a JSON object body is required")
        return d

    def video_or_404(vid):
        try: return videos.get(vid)
        except KeyError: raise ApiError(404, "not_found", "video not found")

    def attack_arg():
        try: return parse_attack(request.args.get("attack"))
        except ValueError as e: raise ApiError(400, "bad_request", str(e))

    def jdump(obj, name):
        return Response(json.dumps(obj, separators=(",", ":"), allow_nan=False), mimetype="application/json", headers={"Content-Disposition": f'attachment; filename="{name}"'})

    # ------------------------------------------------------------------ system
    @api.get("/health")
    def health(): return jsonify({"status": "ok", "app": config.APP_NAME, "version": config.APP_VERSION})

    @api.get("/system")
    def system():
        st = detector_status(); real_ok = st["available"]
        return jsonify({"app": {"name": config.APP_NAME, "version": config.APP_VERSION, "identity": list(config.IDENTITY_LINES)},
                        "python": platform.python_version(), "platform": platform.system(), "opencv": cv2.__version__, "numpy": np.__version__,
                        "detector": st, "real_detection_available": real_ok,
                        "real_detection_message": None if real_ok else f"Real detection is unavailable: {st['reason']}",
                        "test_detector_active": injected,
                        "test_detector_message": "A TEST-ONLY detector is active: every analysis will be flagged SYNTHETIC TEST DATA." if injected else None,
                        "analysis_possible": real_ok or injected, "limits": {"max_upload_bytes": max_upload}, "allowed_extensions": sorted(config.ALLOWED_EXTENSIONS),
                        "settings": settings.get(), "settings_warning": settings.load_warning})

    @api.get("/prerun")
    def prerun():
        """Pre-run system check (Stage 3.9). Never raises: a failing probe becomes a FAIL entry. ?deep=1 also loads the YOLO model (slow)."""
        deep = q_bool(request.args, "deep", False)
        rep = run_checks(data, deep=deep, test_detector_active=injected, settings=settings.get(), settings_warning=settings.load_warning, log_file=log_file)
        rep["recent_problems"] = recent_problems(log_file)
        log.info("pre-run check: %s (PASS %s, WARNING %s, FAIL %s)%s", rep["overall"]["state"], rep["counts"]["PASS"], rep["counts"]["WARNING"], rep["counts"]["FAIL"], " [deep]" if deep else "")
        return jsonify(rep)

    @api.get("/pitch/landmarks")
    def landmarks():
        try:
            pl = q_float(request.args, "pitch_length", 105.0, 90, 120)
            pw = q_float(request.args, "pitch_width", 68.0, 45, 90)
            pm = PitchModel(pl, pw)
        except ValueError as e:
            raise ApiError(400, "bad_request", str(e))
        return jsonify({"pitch_m": [pm.length, pm.width], "landmarks": [
            {"name": n, "label": describe_landmark(n), "x_m": x, "y_m": y, "group": "left" if n.startswith("L_") else "right" if n.startswith("R_") else "centre"} for n, (x, y) in pm.landmarks().items()]})

    @api.get("/settings")
    def get_settings(): return jsonify(settings.get())

    @api.put("/settings")
    def put_settings(): return jsonify(settings.update(body()))

    # ------------------------------------------------------------------ videos
    @api.post("/upload")
    def upload():
        name = sanitize_display_name(request.args.get("filename", ""))
        try: ext = validate_extension(name)
        except VideoError as e: raise ApiError(415, "unsupported_format", str(e))
        n = request.content_length
        if n is None: raise ApiError(411, "length_required", "Content-Length is required for uploads")
        if n == 0: raise ApiError(400, "empty_file", "the file is empty")
        if n > max_upload: raise ApiError(413, "too_large", f"file exceeds the {max_upload // 2**20} MiB limit")
        if shutil.disk_usage(videos.root).free < n * 1.1 + 2**28: raise ApiError(507, "disk_full", "not enough free disk space for this upload")
        vid, part = videos.new_part(); total = 0
        try:
            with open(part, "wb") as out:
                while True:
                    chunk = request.stream.read(1 << 20)
                    if not chunk: break
                    total += len(chunk)
                    if total > max_upload: raise ApiError(413, "too_large", "file exceeds the upload limit")
                    out.write(chunk)
            if total == 0: raise ApiError(400, "empty_file", "the file is empty")
            meta = videos.commit(vid, part, ext, name)
        except VideoError as e: raise ApiError(422, "unreadable_video", f"this file could not be read as a video: {e}", "Check the file is a valid, non-corrupt video.")
        finally: part.unlink(missing_ok=True)
        return jsonify(meta), 201

    @api.get("/videos")
    def list_videos(): return jsonify({"videos": videos.list()})

    @api.get("/videos/<vid>")
    def get_video(vid): return jsonify(video_or_404(vid))

    @api.delete("/videos/<vid>")
    def del_video(vid):
        video_or_404(vid)
        if jobs.uses_video(vid): raise ApiError(409, "busy", "this video is being processed")
        videos.delete(vid); manual_calibrations.delete(vid); return jsonify({"deleted": vid})

    @api.get("/videos/<vid>/calibration")
    def get_video_calibration(vid):
        m = video_or_404(vid)
        return jsonify(manual_calibrations.get(m, settings.get()))

    @api.put("/videos/<vid>/calibration")
    def put_video_calibration(vid):
        m = video_or_404(vid)
        return jsonify(manual_calibrations.put(m, body(), settings.get()))

    @api.get("/videos/<vid>/file")
    def video_file(vid):
        m = video_or_404(vid)
        try: p = videos.path(vid)
        except KeyError: raise ApiError(404, "not_found", "video file missing")
        return send_file(p, mimetype=MIMES.get(m["ext"], "application/octet-stream"), conditional=True, max_age=0)       # supports Range (seeking)

    @api.get("/videos/<vid>/frame")
    def video_frame(vid):
        m = video_or_404(vid); idx = q_int(request.args, "index", 0, 0, 10**8); mw = q_int(request.args, "max_width", 1280, 160, 1920)
        if m["frame_count"] and idx >= m["frame_count"]: raise ApiError(400, "bad_request", f"index must be below the frame count ({m['frame_count']})")
        cap = cv2.VideoCapture(str(videos.path(vid)))
        try:
            if idx: cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
        finally: cap.release()
        if not ok: raise ApiError(422, "frame_unreadable", "that frame could not be decoded")
        if frame.shape[1] > mw: frame = cv2.resize(frame, (mw, round(frame.shape[0] * mw / frame.shape[1])), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return Response(buf.tobytes(), mimetype="image/jpeg", headers={"X-Frame-Original-Size": f"{m['width']}x{m['height']}", "X-Frame-Index": str(idx)})

    # ------------------------------------------------------------------ calibration tool
    @api.post("/calibration/check")
    def calibration_check():
        d = body(); w = finite(d.get("image_width"), "image_width", 16, 16384); h = finite(d.get("image_height"), "image_height", 16, 16384)
        lms = d.get("landmarks")
        if not isinstance(lms, list) or len(lms) > 40: raise ApiError(400, "bad_request", "landmarks must be a list of at most 40 entries")
        try: pm = PitchModel(finite(d.get("pitch_length", 105), "pitch_length"), finite(d.get("pitch_width", 68), "pitch_width"), not bool(d.get("pitch_dimensions_confirmed")))
        except ValueError as e: raise ApiError(400, "bad_request", str(e))
        obs = [Landmark(str(l.get("name")), l.get("x"), l.get("y"), l.get("confidence", 1.0)) for l in lms if isinstance(l, dict)]
        res = calibrate(obs, (int(h), int(w)), pm)
        return jsonify({"result": res.to_dict(), "explanation": explain_calibration(res), "reprojection": reprojection(res, [l for l in lms if isinstance(l, dict)]),
                        "pitch_lines": projected_pitch_lines(res)})

    # ------------------------------------------------------------------ jobs
    @api.post("/analyze")
    def analyze():
        d = body(); vid = d.get("video_id"); m = video_or_404(vid)
        s = settings.get()
        raw_opts = d.get("options")
        if raw_opts is None: raw_opts = {}
        if not isinstance(raw_opts, dict): raise ApiError(400, "bad_options", "options must be a JSON object")
        merged = {"stride": s["default_stride"], "backend": s["tracker_backend"], "device": s["device"], "pitch_length": s["pitch_length"], "pitch_width": s["pitch_width"],
                  "pitch_dimensions_confirmed": s["pitch_dimensions_confirmed"]}
        # A saved manual calibration belongs to the video and works even when the caller omits options.anchors.
        # Passing anchors (including an explicit []) deliberately overrides the saved profile.
        prof = manual_calibrations.get(m, s)
        if "anchors" not in raw_opts:
            if prof["anchors"] and not prof.get("load_warning"):
                merged.update({"anchors": [{"frame": a["frame"], "landmarks": a["landmarks"]} for a in prof["anchors"]],
                               "pitch_length": prof["pitch_length"], "pitch_width": prof["pitch_width"],
                               "pitch_dimensions_confirmed": prof["pitch_dimensions_confirmed"], "stride": prof.get("stride", merged["stride"])})
        base = dict(merged)
        merged.update(raw_opts)
        # Without an explicit value in the request: the user's explicit choice for this size wins (with or without anchors),
        # and a confirmation inherited from another size is never carried over to the requested one.
        if "pitch_dimensions_confirmed" not in raw_opts:
            if prof.get(EXPLICIT) is True and same_size(merged, prof):
                merged["pitch_dimensions_confirmed"] = prof["pitch_dimensions_confirmed"]
            elif not same_size(merged, base):
                merged["pitch_dimensions_confirmed"] = s["pitch_dimensions_confirmed"] and same_size(merged, s)
        try: options = AnalysisOptions.from_dict(merged)
        except (ValueError, TypeError) as e: raise ApiError(400, "bad_options", str(e) or "invalid analysis options")
        if not injected:
            st = detector_status(str(config.MODEL_DIR / options.weights) if options.weights else None)
            if not st["available"]: raise ApiError(409, "model_missing", f"Real detection is unavailable: {st['reason']}. Open 'System Readiness' for the exact steps.", INSTALL_HINT)
        return jsonify(jobs.start_analysis(vid, options).to_dict()), 202

    @api.get("/jobs")
    def list_jobs(): return jsonify({"jobs": jobs.list()})

    @api.get("/jobs/<jid>")
    def get_job(jid): return jsonify(jobs.get(jid).to_dict())

    @api.post("/jobs/<jid>/cancel")
    def cancel_job(jid): return jsonify(jobs.cancel(jid).to_dict())

    @api.post("/jobs/<jid>/pause")
    def pause_job(jid): return jsonify(jobs.pause(jid).to_dict())

    @api.post("/jobs/<jid>/resume")
    def resume_job(jid): return jsonify(jobs.resume(jid).to_dict())

    # ------------------------------------------------------------------ matches
    @api.get("/matches")
    def list_matches(): return jsonify({"matches": store.list_matches()})

    @api.get("/matches/<mid>")
    def get_match(mid):
        m = store.get_meta(mid); return jsonify({"meta": m, "has_annotated": (store.root / mid / "annotated.mp4").is_file(), "teams": store.load_teams(mid).data})

    @api.delete("/matches/<mid>")
    def del_match(mid):
        a = jobs.active()
        if a and a.match_id == mid: raise ApiError(409, "busy", "this match is being processed")
        store.delete(mid); return jsonify({"deleted": mid})

    @api.put("/matches/<mid>/teams")
    def rename(mid):
        names = body().get("names")
        if not isinstance(names, dict): raise ApiError(400, "bad_request", "names must be an object")
        return jsonify({"names": store.rename_teams(mid, names)})

    @api.get("/matches/<mid>/stats")
    def stats(mid): return jsonify(store.get_stats(mid, attack_arg()))

    @api.get("/matches/<mid>/insights")
    def insights(mid):
        m = store.get_meta(mid); return jsonify({"insights": generate_insights(store.get_stats(mid, attack_arg()), m.get("team_names"), bool(m.get("synthetic")))})

    @api.get("/matches/<mid>/frames")
    def frames(mid):
        recs = store.read_frames(mid, q_int(request.args, "start", 0, 0), q_int(request.args, "end", None, 0), q_int(request.args, "step", 1, 1, 1000), q_int(request.args, "limit", 600, 1, 3000))
        return jsonify({"match_id": mid, "count": len(recs), "frames": recs})

    @api.get("/matches/<mid>/frame/<int:idx>")
    def frame_at(mid, idx):
        r = store.frame_at(mid, idx)
        if r is None: raise ApiError(404, "no_frame", "no processed frame at or before that index")
        return jsonify(r)

    @api.get("/matches/<mid>/trajectory")
    def trajectory(mid):
        role = request.args.get("role", "player")
        if role not in ROLES: raise ApiError(400, "bad_request", "role must be player, goalkeeper or referee")
        tid = q_int(request.args, "id", None, 0)
        if tid is None: raise ApiError(400, "bad_request", "id is required")
        return jsonify({"role": role, "id": tid, "columns": ["frame", "x_m", "y_m", "status", "uncertainty_m"], "points": store.trajectory(mid, role, tid),
                        "note": "only positions with a usable pitch calibration exist; nothing is interpolated"})

    def heat(mid):
        role = request.args.get("role", "player")
        if role not in ROLES: raise ApiError(400, "bad_request", "role must be player, goalkeeper or referee")
        return store.heatmap(mid, request.args.get("scope", "team"), request.args.get("team"), role, q_int(request.args, "id", None, 0),
                             q_int(request.args, "start", None, 0), q_int(request.args, "end", None, 0), q_bool(request.args, "approx"))

    @api.get("/matches/<mid>/heatmap")
    def heatmap(mid):
        h = heat(mid); a = attack_arg() or {}
        return jsonify(h.to_dict(include_grid=q_bool(request.args, "grid", True), attack_direction=a.get(request.args.get("team", ""))))

    @api.get("/matches/<mid>/heatmap.png")
    def heatmap_png(mid):
        ok, buf = cv2.imencode(".png", render_heatmap(heat(mid)))
        return Response(buf.tobytes(), mimetype="image/png")

    @api.get("/matches/<mid>/passes")
    def passes(mid): return jsonify(store.get_passes(mid, attack_arg(), q_bool(request.args, "include_low")))

    @api.get("/matches/<mid>/possession")
    def possession(mid): return jsonify(store.get_possession(mid, q_int(request.args, "bins", 18, 1, 120)))

    @api.get("/matches/<mid>/calibration")
    def calibration_log(mid):
        m = store.get_meta(mid); return jsonify({"log": m["calibration_log"], "frames": m["calibration_frames"], "warnings": m["warnings"]})

    # ------------------------------------------------------------------ exports
    @api.get("/matches/<mid>/export.json")
    def export_json(mid):
        m = store.get_meta(mid); st = store.get_stats(mid)
        return jdump(exports.export_json(m, st, generate_insights(st, m.get("team_names"), bool(m.get("synthetic"))), store.get_passes(mid)), f"match-{mid}.json")

    @api.get("/matches/<mid>/export/players.csv")
    def export_players(mid):
        return Response(exports.players_csv(store.get_meta(mid), store.get_stats(mid)), mimetype="text/csv", headers={"Content-Disposition": f'attachment; filename="players-{mid}.csv"'})

    @api.get("/matches/<mid>/export/passes.csv")
    def export_passes(mid):
        return Response(exports.passes_csv(store.get_meta(mid), store.get_passes(mid, None, True)), mimetype="text/csv", headers={"Content-Disposition": f'attachment; filename="passes-{mid}.csv"'})

    @api.get("/matches/<mid>/export/trajectories.csv")
    def export_traj(mid):
        m = store.get_meta(mid); t = store.load_teams(mid)
        return Response(exports.trajectories_csv(m, store.load_analyzer(mid), lambda i: t.team_of(i).label, m["video"].get("fps_used")), mimetype="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="trajectories-{mid}.csv"'})

    @api.post("/matches/<mid>/annotated")
    def make_annotated(mid): store.get_meta(mid); return jsonify(jobs.start_annotation(mid).to_dict()), 202

    @api.get("/matches/<mid>/annotated.mp4")
    def get_annotated(mid):
        store.get_meta(mid); p = store.root / mid / "annotated.mp4"
        if not p.is_file(): raise ApiError(404, "not_rendered", "the annotated video has not been rendered yet")
        return send_file(p, mimetype="video/mp4", as_attachment=True, download_name=f"annotated-{mid}.mp4", conditional=True)

    @api.get("/matches/<mid>/report.html")
    def report_html(mid):
        """Minimal standalone HTML summary for printing / offline reading. Numbers come only from stored stats."""
        m = store.get_meta(mid); st = store.get_stats(mid, attack_arg()); ins = generate_insights(st, m.get("team_names"), bool(m.get("synthetic")))
        from html import escape as esc
        def cell(rec):
            if not isinstance(rec, dict): return esc(str(rec))
            k, v = rec.get("kind"), rec.get("value")
            if v is None or k == "unavailable": return f"<span class=ua>— <small>{esc(k or 'unavailable')}</small></span>"
            return f"{esc(str(v))} <small class=k>{esc(k or '')}</small>"
        names = m.get("team_names") or {}; tn = lambda t: esc(names.get(t) or t)
        rows = "".join(
            f"<tr><td>{esc(k)}</td><td>{esc(p.get('role',''))}</td><td>{esc(str(p.get('team','')))}</td>"
            f"<td>{cell(p.get('distance_m'))}</td><td>{cell(p.get('speed'))}</td><td>{p.get('observed_frames','')}</td></tr>"
            for k, p in (st.get("players") or {}).items())
        insights = "".join(f"<li class='{esc(i.get('level',''))}'>{esc(i.get('text',''))} <small>{esc(i.get('kind',''))}</small></li>" for i in ins)
        syn = "SYNTHETIC TEST DATA — not real football footage." if m.get("synthetic") else ""
        html = f"""<!doctype html><html lang=en><meta charset=utf-8><title>Report · {esc(m.get('video',{}).get('display_name', mid))}</title>
<style>
body{{font:14px/1.45 system-ui,sans-serif;max-width:960px;margin:24px auto;padding:0 16px;color:#111;background:#fafafa}}
h1{{font-size:1.4rem}} h2{{font-size:1.1rem;margin-top:1.6rem}} table{{border-collapse:collapse;width:100%}}
th,td{{border:1px solid #ddd;padding:6px 8px;text-align:left}} th{{background:#f0f0f0}}
.ua{{color:#888}} .k{{color:#666}} .banner{{background:#fee;border:1px solid #c66;padding:10px;margin:12px 0}}
.foot{{margin-top:2rem;color:#666;font-size:12px}}
</style>
<h1>Match Analysis AI — Report</h1>
{f'<div class=banner>{esc(syn)}</div>' if syn else ''}
<p><b>Video:</b> {esc(m.get('video',{}).get('display_name','—'))} ·
<b>Frames:</b> {m.get('frames_processed','—')} ·
<b>Created:</b> {esc(str(m.get('created_utc','—')))}</p>
<p>Teams: {tn('TEAM_1')} / {tn('TEAM_2')}</p>
<h2>Key insights</h2><ul>{insights or '<li>None</li>'}</ul>
<h2>Players (track identities)</h2>
<table><thead><tr><th>Key</th><th>Role</th><th>Team</th><th>Distance</th><th>Speed</th><th>Frames</th></tr></thead>
<tbody>{rows or '<tr><td colspan=6>No players</td></tr>'}</tbody></table>
<div class=foot>MATCH ANALYSIS AI · {esc(config.OWNER_NOTICE)} · {esc(config.SUPERVISOR_NOTICE)} · {esc(config.COPYRIGHT)}
<br>Unavailable values are shown as an em dash, never as zero. Statistics are per track identity.</div>"""
        return Response(html, mimetype="text/html; charset=utf-8",
                        headers={"Content-Disposition": f'inline; filename="report-{mid}.html"'})

    app.register_blueprint(api)

    @app.get("/")
    def index():
        t = config.BASE_DIR / "templates" / "index.html"
        if t.is_file(): return send_from_directory(t.parent, "index.html")
        return Response(f"<!doctype html><meta charset=utf-8><title>{config.APP_NAME}</title><h1>{config.APP_NAME}</h1><p>The dashboard front end is not installed in this build.</p>"
                        f"<p>{config.OWNER_NOTICE}<br>{config.SUPERVISOR_NOTICE}<br>{config.COPYRIGHT}</p>", mimetype="text/html", status=503)

    return app
