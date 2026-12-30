"""Builds docs/API.md and docs/INTEGRATION.md from the LIVE Flask app, and VERIFIES them:
  * every route in the URL map is called at least once with a real request (statuses recorded and asserted),
  * the documented error cases are really produced,
  * every field in tests/api_contract.py exists in the real responses.
Everything runs against a SYNTHETIC test analysis (test-only detector): shapes and statuses are real, values are not football data.
Run:  python -m tools.generate_api_docs            (developer tool: needs the tests/ package)"""
import json, shutil, sys, tempfile, time
from pathlib import Path

from tests.api_contract import CONTRACT, resolve


def shape(v, depth=0, maxd=5):
    if v is None: return "null"
    if isinstance(v, bool): return "bool"
    if isinstance(v, (int, float)): return "number"
    if isinstance(v, str): return "string"
    if isinstance(v, list):
        if not v: return "[]"
        inner = shape(v[0], depth + 1, maxd) if depth < maxd else "..."
        return {f"[{len(v)} item(s)] of": inner} if isinstance(inner, dict) else f"[{len(v)} item(s)] of {inner}"
    if isinstance(v, dict):
        if depth >= maxd: return "{...}"
        return {k: shape(x, depth + 1, maxd) for k, x in list(v.items())[:40]}
    return type(v).__name__


def render(s, ind=0):
    pad = "  " * ind
    if not isinstance(s, dict): return pad + str(s)
    lines = []
    for k, v in s.items():
        if isinstance(v, dict): lines += [f"{pad}{k}:", render(v, ind + 1)]
        else: lines.append(f"{pad}{k}: {v}")
    return "\n".join(lines)


class Verifier:
    def __init__(self, app):
        self.app, self.c, self.rows, self.errors = app, app.test_client(), [], []
        self.bind = app.url_map.bind("localhost")

    def _rule(self, method, path):
        try: return self.bind.match(path.split("?")[0], method=method, return_rule=True)[0].rule
        except Exception: return None

    def call(self, method, path, expect, **kw):
        h = dict(kw.pop("headers", {}))
        if method != "GET": h.setdefault("X-MAI-Client", "1")
        r = getattr(self.c, method.lower())(path, headers=h, **kw); exp = (expect,) if isinstance(expect, int) else tuple(expect)
        self.rows.append({"method": method, "rule": self._rule(method, path), "status": r.status_code, "expected": list(exp), "ok": r.status_code in exp, "mime": r.mimetype})
        return r

    def err(self, label, response, expect_status, expect_code=None):
        j = response.get_json(silent=True) or {}; code = (j.get("error") or {}).get("code")
        self.errors.append({"label": label, "status": response.status_code, "code": code, "ok": response.status_code == expect_status and (expect_code is None or code == expect_code), "body": j})


def build_report():
    from tests.test_pipeline_integration import Rig, landmarks
    from tests.synthetic_detector import SyntheticTestDetector
    from src.web.app import create_app
    rig = Rig(1); tmp = Path(tempfile.mkdtemp()); slow = {"s": 0.0}

    def factory(opts):
        d = SyntheticTestDetector(rig.gt, opts.stride)
        if slow["s"]:
            orig = d.detect
            def detect(frame): time.sleep(slow["s"]); return orig(frame)
            d.detect = detect
        return d

    app = create_app(tmp, detector_factory=factory); V = Verifier(app); mai = app.extensions["mai"]; vb = rig.video.read_bytes(); OCT = "application/octet-stream"
    V.call("GET", "/api/health", 200); V.call("GET", "/api/system", 200); V.call("GET", "/api/prerun", 200); V.call("GET", "/api/pitch/landmarks", 200); V.call("GET", "/api/settings", 200)
    V.call("PUT", "/api/settings", 200, json={"device": "cpu"}); V.call("PUT", "/api/settings", 200, json={"device": "auto"})
    up = V.call("POST", "/api/upload?filename=demo.mp4", 201, data=vb, content_type=OCT); vid = up.get_json()["id"]
    V.call("GET", "/api/videos", 200); V.call("GET", f"/api/videos/{vid}", 200); V.call("GET", f"/api/videos/{vid}/file", 200); V.call("GET", f"/api/videos/{vid}/file", 206, headers={"Range": "bytes=0-99"})
    V.call("GET", f"/api/videos/{vid}/frame?index=10&max_width=640", 200)
    V.call("GET", "/api/pitch/landmarks?pitch_length=105&pitch_width=68", 200)
    V.call("GET", f"/api/videos/{vid}/calibration", 200)
    manual_body = {"anchors": [{"frame": 0, "landmarks": landmarks()}], "pitch_length": 105, "pitch_width": 68, "pitch_dimensions_confirmed": True, "stride": 1}
    V.call("PUT", f"/api/videos/{vid}/calibration", 200, json=manual_body)
    cal_body = {"landmarks": landmarks(), "image_width": 1280, "image_height": 720}; V.call("POST", "/api/calibration/check", 200, json=cal_body)
    opts = {"anchors": [{"frame": 0, "landmarks": landmarks()}], "pitch_dimensions_confirmed": True}
    slow["s"] = 0.05; a1 = V.call("POST", "/api/analyze", 202, json={"video_id": vid, "options": opts}); j1 = a1.get_json()["id"]; time.sleep(0.4)
    V.err("a second analysis while one is running", V.call("POST", "/api/analyze", 409, json={"video_id": vid, "options": opts}), 409, "busy")
    V.call("GET", "/api/jobs", 200); V.call("GET", f"/api/jobs/{j1}", 200); V.err("resume a job that is not paused", V.call("POST", f"/api/jobs/{j1}/resume", 409), 409, "bad_state")
    V.call("POST", f"/api/jobs/{j1}/pause", 200); V.call("POST", f"/api/jobs/{j1}/resume", 200); V.call("POST", f"/api/jobs/{j1}/cancel", 200); cancelled = mai.jobs.wait(j1, 60).state
    slow["s"] = 0.0; a2 = V.call("POST", "/api/analyze", 202, json={"video_id": vid, "options": opts}); j2 = a2.get_json()["id"]; job = mai.jobs.wait(j2, 120); mid = job.match_id
    U = f"/api/matches/{mid}"; tid = next(p["id"] for p in V.call("GET", U + "/frames?start=20&end=20", 200).get_json()["frames"][0]["people"] if p["role"] == "player")
    for p in ("", "/stats", "/insights", "/frames?start=20&end=22", "/frame/20", f"/trajectory?role=player&id={tid}", "/heatmap?scope=team&team=TEAM_1", "/heatmap.png?scope=team&team=TEAM_1", "/passes", "/possession?bins=4", "/calibration",
              "/export.json", "/report.html", "/export/players.csv", "/export/passes.csv", "/export/trajectories.csv"): V.call("GET", U + p, 200)
    V.call("PUT", U + "/teams", 200, json={"names": {"TEAM_1": "Team 1"}}); V.call("GET", "/api/matches", 200)
    V.err("annotated video before it is rendered", V.call("GET", U + "/annotated.mp4", 404), 404, "not_rendered")
    an = V.call("POST", U + "/annotated", 202); done = mai.jobs.wait(an.get_json()["id"], 120); V.call("GET", U + "/annotated.mp4", 200)
    V.call("GET", "/", (200, 503))

    # ---- contract: every field the front end relies on exists in the real responses
    ctx = {"match": mid, "video": vid, "job": j2, "pid": tid}; fill = lambda s: s.format(**ctx); contract = []; ncalls = 0
    for area, (title, notes, reqs) in CONTRACT.items():
        for label, request, paths in reqs:
            method, path = request.split(" ", 1)
            r = V.c.post(fill(path), json=cal_body, headers={"X-MAI-Client": "1"}) if method == "POST" else V.c.get(fill(path))
            data = r.get_json(silent=True); missing = []
            for p in paths:
                try: resolve(data, fill(p))
                except Exception: missing.append(p)
            contract.append({"area": area, "label": label, "request": request, "status": r.status_code, "checked": len(paths), "missing": missing})
    # ---- documented error cases
    c = V.c
    V.err("host that is not loopback", c.get("/api/health", base_url="http://evil.example.com"), 403, "bad_host")
    V.err("mutating call without the client header", app.test_client().post("/api/analyze", json={}), 403, "missing_client_header")
    V.err("cross-origin mutating call", c.put("/api/settings", json={"device": "cpu"}, headers={"X-MAI-Client": "1", "Origin": "http://evil.example.com"}), 403, "bad_origin")
    V.err("unknown match", c.get("/api/matches/m-20260101-000000-abcdef/stats"), 404, "not_found")
    V.err("malformed match id", c.get("/api/matches/..%2fetc/stats"), 404)
    V.err("query parameter out of range", c.get(U + "/frames?limit=0"), 400, "bad_request")
    V.err("invalid analysis option", c.post("/api/analyze", json={"video_id": vid, "options": {"stride": 0}}, headers={"X-MAI-Client": "1"}), 400, "bad_options")
    V.err("path-like weights name", c.post("/api/analyze", json={"video_id": vid, "options": {"weights": "../x.pt"}}, headers={"X-MAI-Client": "1"}), 400, "bad_options")
    V.err("unknown video id", c.post("/api/analyze", json={"video_id": "0123456789abcdef"}, headers={"X-MAI-Client": "1"}), 404, "not_found")
    V.err("unsupported file type", c.post("/api/upload?filename=x.exe", data=b"x", headers={"X-MAI-Client": "1"}, content_type=OCT), 415, "unsupported_format")
    V.err("corrupt video", c.post("/api/upload?filename=bad.mp4", data=b"not a video" * 50, headers={"X-MAI-Client": "1"}, content_type=OCT), 422, "unreadable_video")
    V.err("empty upload", c.post("/api/upload?filename=e.mp4", data=b"", headers={"X-MAI-Client": "1"}, content_type=OCT, environ_overrides={"CONTENT_LENGTH": "0"}), 400, "empty_file")
    V.err("upload without Content-Length", c.post("/api/upload?filename=e.mp4", data=b"", headers={"X-MAI-Client": "1"}, content_type=OCT), 411, "length_required")
    V.err("invalid setting", c.put("/api/settings", json={"device": "tpu"}, headers={"X-MAI-Client": "1"}), 400, "bad_request")
    V.err("invalid calibration request", c.post("/api/calibration/check", json={}, headers={"X-MAI-Client": "1"}), 400, "bad_request")
    V.err("invalid manual calibration profile save", c.put(f"/api/videos/{vid}/calibration", json={**manual_body, "anchors": [{"frame": 0, "landmarks": landmarks()[:3]}]}, headers={"X-MAI-Client": "1"}), 400, "bad_request")
    V.err("analysis options not an object", c.post("/api/analyze", json={"video_id": vid, "options": [1]}, headers={"X-MAI-Client": "1"}), 400, "bad_options")
    V.err("oversized JSON body", c.post("/api/calibration/check", data="x" * (2 * 1024 * 1024 + 10), content_type="application/json", headers={"X-MAI-Client": "1"}), 413)
    V.err("unknown route", c.get("/api/nope"), 404); V.err("wrong method", c.delete("/api/health", headers={"X-MAI-Client": "1"}), 405)
    small = Verifier(create_app(Path(tempfile.mkdtemp()), detector_factory=factory, max_upload_bytes=5000)); V.err("file over the size limit", small.c.post("/api/upload?filename=big.mp4", data=vb, headers={"X-MAI-Client": "1"}, content_type=OCT), 413, "too_large")
    try:
        import torch, ultralytics  # noqa
    except ImportError:
        other = create_app(Path(tempfile.mkdtemp())); oc = other.test_client(); ovid = oc.post("/api/upload?filename=d.mp4", data=vb, headers={"X-MAI-Client": "1"}, content_type=OCT).get_json()["id"]
        V.err("analysis without real detection (no test detector)", oc.post("/api/analyze", json={"video_id": ovid}, headers={"X-MAI-Client": "1"}), 409, "model_missing")
    V.call("DELETE", U, 200); V.call("DELETE", f"/api/videos/{vid}", 200)
    required = sorted({(m, r.rule) for r in app.url_map.iter_rules() if r.endpoint != "static" for m in r.methods - {"HEAD", "OPTIONS"}})
    covered = {(r["method"], r["rule"]) for r in V.rows if r["ok"]}; missing_routes = [x for x in required if x not in covered]
    shapes = {}; tmp2 = Path(tempfile.mkdtemp())
    app2 = create_app(tmp2, detector_factory=factory); c2 = app2.test_client(); H = {"X-MAI-Client": "1"}   # fresh analysis for the shape capture (the first one was deleted above)
    v2 = c2.post("/api/upload?filename=demo.mp4", data=vb, headers=H, content_type=OCT).get_json()["id"]; jj = c2.post("/api/analyze", json={"video_id": v2, "options": opts}, headers=H).get_json(); m2 = app2.extensions["mai"].jobs.wait(jj["id"], 120).match_id
    U2 = f"/api/matches/{m2}"; t2 = next(p["id"] for p in c2.get(U2 + "/frames?start=20&end=20").get_json()["frames"][0]["people"] if p["role"] == "player")
    for path in ("/api/health", "/api/system", "/api/prerun", "/api/pitch/landmarks", "/api/settings", "/api/videos", f"/api/videos/{v2}", f"/api/videos/{v2}/calibration", "/api/jobs", f"/api/jobs/{jj['id']}", "/api/matches", U2, U2 + "/stats", U2 + "/insights", U2 + "/frames?start=20&end=22", U2 + "/frame/20",
                 U2 + f"/trajectory?role=player&id={t2}", U2 + "/heatmap?scope=team&team=TEAM_1&grid=0", U2 + "/passes", U2 + "/possession?bins=4", U2 + "/calibration"):
        shapes[path.replace(m2, "<match_id>").replace(v2, "<video_id>").replace(jj["id"], "<job_id>").replace(f"id={t2}", "id=<track_id>")] = shape(c2.get(path).get_json())
    shutil.rmtree(tmp, ignore_errors=True); shutil.rmtree(tmp2, ignore_errors=True); rig.close()
    return {"rows": V.rows, "errors": V.errors, "contract": contract, "required": required, "missing_routes": missing_routes, "shapes": shapes, "cancelled_state": cancelled, "annotation_state": done.state, "analysis_state": job.state}


def write_docs(rep, api_path="docs/API.md", integ_path="docs/INTEGRATION.md"):
    byroute = {}
    for r in rep["rows"]: byroute.setdefault((r["method"], r["rule"]), []).append(r)
    L = ["# MATCH ANALYSIS AI - API reference", "", "Developed & Owned by Mohammed Alsaeed | Supervised by Eng. Hasan Hajjar", "",
         "Generated by `python -m tools.generate_api_docs` from the **live Flask route table**. Every route below was called with a real request and the status code is recorded in the *Verified* column. "
         "Response shapes were captured from a **SYNTHETIC TEST analysis** (test-only detector): the shapes and statuses are real, the values are not football data. Nothing here was verified with a real YOLO model or real match footage.", "",
         "## Conventions", "", "- Server: `http://127.0.0.1:<port>` only; the `Host` header must be loopback.",
         "- **Mutating requests (POST/PUT/DELETE) must send `X-MAI-Client: 1`**; if an `Origin` header is present it must be this server. JSON bodies must be objects (max 2 MiB).",
         "- Errors are always JSON: `{\"error\": {\"code\", \"message\", \"hint\"?}}`.",
         "- Every statistic is `{kind, value, reason?, ...}`, kind in `measured | estimated | low_confidence | unavailable`. **`unavailable` always has `value: null`** and a `reason`.",
         "- Ids: `match_id` = `m-YYYYMMDD-HHMMSS-xxxxxx`, `video_id` = 16 hex chars; anything else is a 404.", "",
         f"## Routes ({len(rep['required'])} in the live URL map)", "", "| Method | Path | Verified (live status) |", "|---|---|---|"]
    for m, rule in rep["required"]:
        rs = byroute.get((m, rule), []); L.append(f"| {m} | `{rule}` | " + (", ".join(sorted({str(x['status']) + ('' if x['ok'] else ' (UNEXPECTED)') for x in rs})) if rs else "**NOT EXERCISED**") + " |")
    L += ["", f"Routes exercised with a live request: **{len(rep['required']) - len(rep['missing_routes'])} / {len(rep['required'])}**." + (f" NOT exercised: {rep['missing_routes']}" if rep["missing_routes"] else ""), "",
          "## Request bodies", "", "| Request | Body / query | Success | Notable errors |", "|---|---|---|---|",
          "| `POST /api/upload?filename=<name>` | raw file bytes (`Content-Type: application/octet-stream`); `Content-Length` required | 201 video metadata | 415 unsupported_format, 411 length_required, 400 empty_file, 413 too_large, 422 unreadable_video, 507 disk_full |",
          "| `DELETE /api/videos/<id>` | - | 200 `{deleted}` | 404, 409 busy |",
          "| `POST /api/calibration/check` | `{landmarks:[{name,x,y,confidence?}] (<=40), image_width, image_height, pitch_length?, pitch_width?, pitch_dimensions_confirmed?}` | 200 `{result, explanation, reprojection, pitch_lines}` | 400 bad_request, 413 |",
          "| `GET/PUT /api/videos/<id>/calibration` | GET: no body. PUT: `{pitch_length?, pitch_width?, pitch_dimensions_confirmed?, stride? (1-30), anchors:[{frame, landmarks:[{name,x,y,confidence?}]}]}` — landmarks in ORIGINAL video pixels; every anchor is fitted again on the server and must be usable; all-or-nothing atomic save; `anchors:[]` clears | 200 profile (`coordinate_space:'original_video'`, `anchors`, `checks`) | 400 bad_request / bad_calibration, 404 not_found |",
          "| `POST /api/analyze` | `{video_id, options?:{stride 1-30, backend, device, weights (plain .pt name in models/), imgsz (320-1920, multiple of 32; default = detector default 1280), pitch_length, pitch_width, pitch_dimensions_confirmed, anchors:[{frame, landmarks}] (<=50, original video pixels; OMIT anchors to use the video's saved manual calibration, pass [] to disable it), fps_override, max_frames}}` | 202 job | 400 bad_options, 404 not_found, **409 model_missing (+hint)**, 409 busy |",
          "| `GET /api/matches/<id>/heatmap` | query `scope=team&team=TEAM_1` or `scope=player&role=player&id=N` or `scope=all`; optional `start`, `end`, `approx=1` (approximate heatmaps are `quality='approximate'`, `kind='low_confidence'`), `grid=0` | 200 heatmap | 400 bad_request, 404 |",
          "| `POST /api/jobs/<id>/pause \\| resume \\| cancel` | - | 200 job | 404, 409 bad_state |",
          "| `PUT /api/matches/<id>/teams` | `{names:{TEAM_1?, TEAM_2?}}`, 1-40 chars each | 200 `{names}` | 400, 404 |", "| `DELETE /api/matches/<id>` | - | 200 `{deleted}` | 404, 409 busy |",
          "| `POST /api/matches/<id>/annotated` | - | 202 job (kind `annotation`) | 409 video_missing, 409 busy |",
          "| `PUT /api/settings` | any of `device, tracker_backend, default_stride, pitch_length, pitch_width, pitch_dimensions_confirmed, show_approximate_positions` | 200 settings | 400 (unknown key or invalid value) |", "",
          "## Error cases (each really produced during verification)", "", "| Case | Status | Code | Reproduced |", "|---|---|---|---|"]
    for e in rep["errors"]: L.append(f"| {e['label']} | {e['status']} | {e['code'] or '-'} | {'yes' if e['ok'] else '**NO**'} |")
    L += ["", "## Response shapes (GET, captured from the SYNTHETIC analysis)", ""]
    for path, sh in rep["shapes"].items(): L += [f"### GET `{path}`", "", "```", render(sh), "```", ""]
    Path(api_path).write_text("\n".join(L) + "\n", encoding="utf-8")
    I = ["# Front-end integration points", "", "Developed & Owned by Mohammed Alsaeed | Supervised by Eng. Hasan Hajjar", "",
         "Generated from `tests/api_contract.py`, the single source of truth. **Every field path listed was checked against real responses** (SYNTHETIC test analysis) by `python -m tools.generate_api_docs` and by `tests/test_api_docs.py`.", ""]
    bya = {}
    for c_ in rep["contract"]: bya.setdefault(c_["area"], []).append(c_)
    for area, (title, notes, reqs) in CONTRACT.items():
        I += [f"## {title}", ""] + [f"- {n}" for n in notes] + ["", "| Request | Status | Fields relied upon | Missing |", "|---|---|---|---|"]
        for c_ in bya[area]: I.append(f"| `{c_['request']}` ({c_['label']}) | {c_['status']} | {c_['checked']} | {', '.join(c_['missing']) or 'none'} |")
        I += ["", "<details><summary>field paths</summary>", ""] + [f"- `{r[1].split(' ', 1)[1].split('?')[0]}` -> " + ", ".join(f"`{p}`" for p in r[2]) for r in reqs] + ["", "</details>", ""]
    Path(integ_path).write_text("\n".join(I) + "\n", encoding="utf-8")


def main():
    rep = build_report(); write_docs(rep)
    bad = [r for r in rep["rows"] if not r["ok"]] + [e for e in rep["errors"] if not e["ok"]]; miss = [c for c in rep["contract"] if c["missing"]]
    print(f"routes in URL map: {len(rep['required'])}; exercised: {len(rep['required']) - len(rep['missing_routes'])}; live calls: {len(rep['rows'])} ({sum(r['ok'] for r in rep['rows'])} as expected)")
    print(f"error cases reproduced: {sum(e['ok'] for e in rep['errors'])}/{len(rep['errors'])}; contract fields checked: {sum(c['checked'] for c in rep['contract'])}, missing: {sum(len(c['missing']) for c in rep['contract'])}")
    print(f"jobs: cancel->{rep['cancelled_state']}, analysis->{rep['analysis_state']}, annotation->{rep['annotation_state']}")
    if bad or miss or rep["missing_routes"]: print("PROBLEMS:", bad, miss, rep["missing_routes"]); sys.exit(1)


if __name__ == "__main__":
    main()
