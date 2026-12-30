"""PRE-RUN SYSTEM CHECK (Stage 3.9).

Answers, WITHOUT starting an analysis: can this computer run MATCH ANALYSIS AI, and which features are limited or blocked and why?
Every check returns PASS / WARNING / FAIL with a plain-language detail and, when something is wrong, a concrete fix.

  PASS     the check succeeded
  WARNING  the feature works with limits (e.g. no GPU: CPU is used, slower)
  FAIL     this check prevents a feature (the reason says which one) - it never prevents the INTERFACE from opening

Rules that matter:
  * a missing GPU is never a FAIL (CPU is supported);
  * a missing YOLO model / PyTorch / Ultralytics blocks REAL analysis only (the interface and all stored analyses keep working);
  * a check that itself crashes is reported as a FAIL of that check - it never crashes the report or the application;
  * overall READY is only given when every requirement of real analysis is met (READY_WITH_LIMITS when only warnings remain);
  * nothing here fabricates a result: every value comes from a real probe, and every probe can be replaced in tests.
Nothing is imported eagerly: PyTorch is only imported (lazily) by the CUDA probe, and Ultralytics only in the optional `deep` check."""
from __future__ import annotations
import importlib, importlib.metadata, importlib.util, os, platform, re, shutil, sys, tempfile, time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import config

PASS, WARNING, FAIL = "PASS", "WARNING", "FAIL"
READY, READY_WITH_LIMITS, NOT_READY = "READY", "READY_WITH_LIMITS", "NOT_READY"
MIN_PYTHON = (3, 10)                 # hard minimum; the project is developed and tested on 3.12
TARGET_PYTHON = (3, 12)
DISK_FAIL_MB, DISK_WARN_MB = 200, 5 * 1024    # free space thresholds for the data drive (engineering choice, not a measured requirement)
FEATURES = {"ui": "Open the interface", "existing_analyses": "View stored analyses", "real_analysis": "Run a REAL analysis (YOLO)", "annotated_video": "Render annotated video"}
GROUPS = [("application", "Application Status"), ("python", "Python Environment"), ("dependencies", "Dependencies Status"), ("yolo", "YOLO Model Status"),
          ("gpu_cpu", "GPU / CPU Status"), ("video", "Video Processing Status"), ("storage", "Storage Status"), ("readiness", "Analysis Readiness")]

# package -> (importable module, distribution names tried for the version, required?)
LIBS = [("numpy", "numpy", ("numpy",), True), ("scipy", "scipy", ("scipy",), True), ("opencv-python", "cv2", ("opencv-python", "opencv-python-headless", "opencv-contrib-python"), True),
        ("flask", "flask", ("flask", "Flask"), True), ("torch", "torch", ("torch",), False), ("ultralytics", "ultralytics", ("ultralytics",), False)]
AI_LABEL = " (needed for real analysis)"


def _chk(cid, label, status, detail, fix=None, blocks=()):
    return {"id": cid, "label": label, "status": status, "detail": detail, "fix": fix, "blocks": list(blocks)}


def _vtuple(v: str):
    return tuple(int(x) for x in re.findall(r"\d+", v.split("+")[0])[:3])


def parse_requirements(path: Path) -> dict:
    """{package: minimum version string} from a requirements file (only 'name>=x' lines; follows nothing else)."""
    out = {}
    try:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            m = re.match(r"^\s*([A-Za-z0-9_.-]+)\s*>=\s*([0-9][0-9.]*)", line.split("#")[0])
            if m: out[m.group(1).lower()] = m.group(2)
    except OSError:
        pass
    return out


class Probes:
    """Every environment probe in one place so tests can replace them (missing library, no GPU, old Python, full disk ...)."""
    def __init__(self, **over):
        self.find_spec: Callable = importlib.util.find_spec
        self.version_of: Callable = self._version_of
        self.cuda_probe: Callable = self._cuda_probe
        self.python_version: tuple = tuple(sys.version_info[:3])
        self.is_64bit: bool = sys.maxsize > 2**32
        self.in_venv: bool = sys.prefix != getattr(sys, "base_prefix", sys.prefix) or bool(os.environ.get("VIRTUAL_ENV"))
        self.disk_free_mb: Callable = lambda p: shutil.disk_usage(p).free // (1024 * 1024)
        self.cpu_count: Callable = lambda: os.cpu_count() or 0
        self.video_roundtrip: Callable = self._video_roundtrip
        self.__dict__.update(over)

    @staticmethod
    def _version_of(module: str, dists: tuple) -> Optional[str]:
        for d in dists:
            try: return importlib.metadata.version(d)
            except importlib.metadata.PackageNotFoundError: continue
        try: return str(importlib.import_module(module).__version__)                 # e.g. cv2 shipped without metadata
        except Exception: return None

    @staticmethod
    def _cuda_probe():
        """(cuda_available, device_name, vram_gb, torch_cuda_version, note). Imports torch lazily; any failure is a note, never an exception."""
        try:
            import torch
            if torch.cuda.is_available():
                p = torch.cuda.get_device_properties(0)
                return True, torch.cuda.get_device_name(0), round(p.total_memory / 1024**3, 1), getattr(torch.version, "cuda", None), None
            return False, None, None, getattr(torch.version, "cuda", None), "PyTorch is installed but reports no usable CUDA device"
        except Exception as e:
            return False, None, None, None, f"PyTorch could not be used: {e.__class__.__name__}: {e}"

    @staticmethod
    def _video_roundtrip(tmp: Path):
        """Encode 6 frames with OpenCV (mp4v, what annotated rendering uses) and decode them again. -> (encoded_ok, decoded_frames, ffmpeg_backend, note)"""
        import cv2, numpy as np
        info = cv2.getBuildInformation(); ff = bool(re.search(r"FFMPEG:\s+YES", info))
        p = tmp / "prerun_probe.mp4"
        w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
        if not w.isOpened(): return False, 0, ff, "cv2.VideoWriter could not open an mp4v file"
        for i in range(6): w.write(np.full((48, 64, 3), i * 30, np.uint8))
        w.release()
        cap = cv2.VideoCapture(str(p)); n = 0
        while cap.isOpened():
            ok, _ = cap.read()
            if not ok: break
            n += 1
        cap.release(); return True, n, ff, None


# ----------------------------------------------------------------------------------------------------------------- groups
def _application(ctx):
    out = []
    ok = all(getattr(config, a, None) for a in ("APP_NAME", "OWNER_NOTICE", "COPYRIGHT", "APP_VERSION"))
    out.append(_chk("identity", "Project identity & version", PASS if ok else FAIL, f"{config.APP_NAME} v{config.APP_VERSION}" if ok else "config.py is missing identity fields", None if ok else "Restore config.py from the original ZIP.", ["ui"]))
    base = config.BASE_DIR; idx = base / "templates" / "index.html"; need = ["templates/index.html"]
    try:                                                                                 # every file the page links to, and every view module the router can open
        need += [m.lstrip("/") for m in re.findall(r'(?:href|src)="(/static/[^"]+)"', idx.read_text(encoding="utf-8"))]
        need += ["static/js/" + m for m in re.findall(r"module:\s*'(views/[A-Za-z0-9_]+\.js)'", (base / "static/js/core/routes.js").read_text(encoding="utf-8"))]
    except OSError: need += ["static/js/core/routes.js"]
    missing = sorted({p for p in need if not (base / p).is_file()})
    out.append(_chk("assets", "Interface files (templates / static / views)", PASS if not missing else FAIL, f"all {len(set(need))} interface files found" if not missing else f"missing: {', '.join(missing)}", None if not missing else "Re-extract the project ZIP completely; do not copy single folders.", ["ui"]))
    ld = Path(ctx["data_dir"]) / "logs"
    try: ld.mkdir(parents=True, exist_ok=True); (ld / ".write_probe").write_text("x"); (ld / ".write_probe").unlink(); lf = True
    except OSError: lf = False
    out.append(_chk("logging", "Log file", PASS if lf else WARNING, f"errors are written to {(Path(ctx['log_file']) if ctx.get('log_file') else ld / 'app.log').as_posix()}" if lf else "the log folder is not writable: errors appear in the console only",
                    None if lf else "Make <data>/logs writable (see Storage Status).", []))
    sw = ctx.get("settings_warning")
    out.append(_chk("settings", "Settings file", PASS if not sw else WARNING, "settings are valid" if not sw else str(sw), None if not sw else "Delete data/settings.json to restore the defaults (or fix it in Settings).", []))
    return out


def _python(ctx):
    pr = ctx["probes"]; v = pr.python_version; vs = ".".join(map(str, v)); out = []
    if v < MIN_PYTHON: st, d, fx = FAIL, f"Python {vs} is too old (minimum {'.'.join(map(str, MIN_PYTHON))})", "Install Python 3.12 from python.org and recreate the virtual environment."
    elif v < TARGET_PYTHON: st, d, fx = WARNING, f"Python {vs} should work but the project is developed on {'.'.join(map(str, TARGET_PYTHON))}", "Python 3.12 is recommended."
    else: st, d, fx = PASS, f"Python {vs}", None
    out.append(_chk("python_version", "Python version", st, d, fx, ["ui", "existing_analyses", "real_analysis", "annotated_video"] if st == FAIL else []))
    out.append(_chk("arch", "64-bit Python", PASS if pr.is_64bit else WARNING, "64-bit" if pr.is_64bit else "32-bit Python cannot load PyTorch / large videos reliably", None if pr.is_64bit else "Install the 64-bit Python.", ["real_analysis"] if not pr.is_64bit else []))
    out.append(_chk("venv", "Virtual environment", PASS if pr.in_venv else WARNING, "a virtual environment is active" if pr.in_venv else "not running inside a virtual environment (works, but libraries mix with other projects)",
                    None if pr.in_venv else "python -m venv .venv  then  .venv\\Scripts\\activate  (Windows)", []))
    out.append(_chk("platform", "Platform", PASS, f"{platform.system()} {platform.release()} · {Path(sys.executable).as_posix()}", None, []))
    return out


def _dependencies(ctx):
    pr = ctx["probes"]; out = []; mins = ctx["requirements"]
    for pkg, mod, dists, required in LIBS:
        if pr.find_spec(mod) is None:
            if required: out.append(_chk(f"dep_{pkg}", f"{pkg} (required)", FAIL, "not installed", f"pip install -r requirements.txt", ["ui", "existing_analyses", "real_analysis", "annotated_video"]))
            elif pkg == "torch": out.append(_chk("dep_torch", "torch" + AI_LABEL, FAIL, "not installed: real analysis is blocked (the interface still works)", "CPU: pip install torch torchvision   |   NVIDIA GPU: see README 'Install PyTorch with CUDA'", ["real_analysis"]))
            else: out.append(_chk(f"dep_{pkg}", f"{pkg}" + AI_LABEL, FAIL, "not installed: real analysis is blocked (the interface still works)", "pip install -r requirements-ai.txt", ["real_analysis"]))
            continue
        ver = pr.version_of(mod, dists); mn = mins.get(pkg.lower())
        if ver and mn and _vtuple(ver) < _vtuple(mn):
            out.append(_chk(f"dep_{pkg}", f"{pkg}{'' if required else AI_LABEL}", WARNING, f"{ver} is older than the minimum in requirements ({mn}): untested", f"pip install -U {pkg}", []))
        else:
            out.append(_chk(f"dep_{pkg}", f"{pkg}{'' if required else AI_LABEL}", PASS, f"{ver or 'installed (version unknown)'}", None, []))
    return out


def _yolo(ctx):
    pr = ctx["probes"]; w = Path(ctx["weights"]) if ctx.get("weights") else config.MODEL_DIR / "football_yolo.pt"; out = []
    if not w.is_file():
        other = sorted(p.name for p in config.MODEL_DIR.glob("*.pt")) if config.MODEL_DIR.is_dir() else []
        extra = f" Other .pt files found in models/: {', '.join(other)} (rename or select one)." if other else ""
        out.append(_chk("weights", "Football YOLO weights", FAIL, f"not found at {w.as_posix()}.{extra}", "Place a football-specific YOLO model (classes: player, goalkeeper, referee, ball) at models/football_yolo.pt. See README 'Adding a YOLO model'.", ["real_analysis"]))
        return out
    try: size = w.stat().st_size; open(w, "rb").close()
    except OSError as e:
        out.append(_chk("weights", "Football YOLO weights", FAIL, f"found but not readable: {e.__class__.__name__}", "Check the file permissions of the models folder.", ["real_analysis"])); return out
    if size == 0: out.append(_chk("weights", "Football YOLO weights", FAIL, f"{w.name} is an empty file", "Re-copy the model file (the download probably failed).", ["real_analysis"]))
    elif size < 1_000_000: out.append(_chk("weights", "Football YOLO weights", WARNING, f"{w.name} is only {size} bytes: suspiciously small for a YOLO model", "Verify the file is a real .pt model.", []))
    else: out.append(_chk("weights", "Football YOLO weights", PASS, f"{w.name} · {size / 1024**2:.1f} MB (file present; whether it loads is only proven by the deep check or a real run)", None, []))
    if ctx.get("deep"):
        out.append(_deep_model_check(w, pr))
    else:
        out.append(_chk("deep", "Load model & read classes", WARNING, "not run (loading a model takes seconds): use the 'Deep model check' button or  python -m tools.prerun_check --deep", None, []))
    return out


def _deep_model_check(w: Path, pr):
    """Loads the weights with Ultralytics and checks the class names against what detector.py understands. Optional and slow."""
    from src.detector import _NAME_TO_ROLE
    try:
        if pr.find_spec("ultralytics") is None or pr.find_spec("torch") is None:
            return _chk("deep", "Load model & read classes", FAIL, "cannot load: PyTorch and/or Ultralytics are not installed", "pip install -r requirements-ai.txt", ["real_analysis"])
        t0 = time.time(); YOLO = importlib.import_module("ultralytics").YOLO; names = dict(YOLO(str(w)).names); secs = time.time() - t0
        roles = {_NAME_TO_ROLE.get(str(n).lower()) for n in names.values()} - {None}
        if "ball" not in roles: return _chk("deep", "Load model & read classes", FAIL, f"model loaded ({secs:.1f}s) but has no ball class. Classes: {sorted(map(str, names.values()))}", "Use a model trained with a 'ball' class.", ["real_analysis"])
        if "player" not in roles: return _chk("deep", "Load model & read classes", FAIL, f"model loaded but has no player/person class. Classes: {sorted(map(str, names.values()))}", "Use a model with player (or person) detections.", ["real_analysis"])
        lim = [] if {"goalkeeper", "referee"} <= roles else ["no goalkeeper/referee classes: everyone is reported as 'player' (a generic COCO model)"]
        return _chk("deep", "Load model & read classes", WARNING if lim else PASS, f"loaded in {secs:.1f}s · classes: {', '.join(sorted(map(str, names.values())))}" + (f" · {lim[0]}" if lim else ""), None, [])
    except Exception as e:
        return _chk("deep", "Load model & read classes", FAIL, f"the model could not be loaded: {e.__class__.__name__}: {e}", "The file may be corrupt or from an incompatible Ultralytics version.", ["real_analysis"])


def _gpu_cpu(ctx):
    pr = ctx["probes"]; out = [_chk("cpu", "CPU", PASS if pr.cpu_count() else WARNING, f"{pr.cpu_count()} logical core(s)" if pr.cpu_count() else "core count unknown", None, [])]
    if pr.find_spec("torch") is None:
        out.append(_chk("gpu", "GPU (CUDA)", WARNING, "PyTorch is not installed, so the GPU cannot be detected. Analysis will use the CPU.", "Install PyTorch (see README) to use an NVIDIA GPU.", ["real_analysis"])); dev = None
    else:
        ok, name, vram, cu, note = pr.cuda_probe()
        if ok: out.append(_chk("gpu", "GPU (CUDA)", PASS, f"{name}" + (f" · {vram} GB" if vram else "") + (f" · CUDA {cu}" if cu else ""), None, [])); dev = "cuda:0"
        else: out.append(_chk("gpu", "GPU (CUDA)", WARNING, f"no usable GPU: the CPU will be used (slower). {note or ''}".strip(), "Optional: install a CUDA build of PyTorch and the NVIDIA driver.", ["real_analysis"])); dev = "cpu"
    pref = (ctx.get("settings") or {}).get("device", "auto")
    if dev == "cpu" and pref == "cuda": out.append(_chk("device_setting", "Device setting", WARNING, "Settings request 'cuda' but no GPU is usable: CPU will be used", "Set the device to 'auto' in Settings.", []))
    else: out.append(_chk("device_setting", "Device setting", PASS, f"'{pref}' → {'cuda:0' if (dev == 'cuda:0' and pref != 'cpu') else 'cpu'}" if dev else f"'{pref}' → cpu (PyTorch missing)", None, []))
    return out


def _video(ctx):
    pr = ctx["probes"]; out = []
    try:
        enc, n, ff, note = pr.video_roundtrip(ctx["tmpdir"])
        out.append(_chk("encode", "Write video (annotated rendering)", PASS if enc else FAIL, "OpenCV wrote an mp4v test file" if enc else (note or "OpenCV cannot write mp4v"), None if enc else "Reinstall opencv-python (pip install --force-reinstall opencv-python).", [] if enc else ["annotated_video"]))
        out.append(_chk("decode", "Read video (analysis)", PASS if n == 6 else FAIL, f"decoded {n}/6 test frames" if enc else "skipped: nothing could be written to read back",
                        None if n == 6 else "Reinstall opencv-python; make sure it is the full build, not a codec-less one.", [] if n == 6 else ["real_analysis"]))
        out.append(_chk("ffmpeg", "OpenCV FFmpeg backend", PASS if ff else WARNING, "FFmpeg backend present" if ff else "OpenCV was built without FFmpeg: some containers (.mkv/.mov) may not open", None if ff else "Use the standard opencv-python wheel.", []))
    except Exception as e:
        out.append(_chk("encode", "Video probe", FAIL, f"the video probe failed: {e.__class__.__name__}: {e}", "Reinstall opencv-python.", ["annotated_video", "real_analysis"]))
    out.append(_chk("formats", "Accepted video files", PASS, f"{', '.join(sorted(config.ALLOWED_EXTENSIONS))} · max upload {config.MAX_UPLOAD_BYTES / 1024**3:.0f} GB", None, []))
    return out


def _storage(ctx):
    pr = ctx["probes"]; data = Path(ctx["data_dir"]); out = []
    dirs = [("input_videos", "Uploaded videos", ["real_analysis"]), ("matches", "Stored analyses", ["existing_analyses", "real_analysis"]), ("output_videos", "Rendered videos", ["annotated_video"]),
            ("reports", "Reports", []), ("logs", "Logs", [])]
    for sub, label, blocks in dirs:
        p = data / sub
        try:
            p.mkdir(parents=True, exist_ok=True); probe = p / ".write_probe"; probe.write_text("x"); probe.unlink()
            out.append(_chk(f"dir_{sub}", f"{label} folder", PASS, f"{p.as_posix()} is writable", None, []))
        except OSError as e:
            out.append(_chk(f"dir_{sub}", f"{label} folder", FAIL if blocks else WARNING, f"{p.as_posix()} is not writable ({e.__class__.__name__})", "Move the project out of protected folders (Program Files, OneDrive-synced / read-only locations) or fix the folder permissions.", blocks))
    try:
        free = pr.disk_free_mb(data if data.exists() else data.parent)
        st = FAIL if free < DISK_FAIL_MB else WARNING if free < DISK_WARN_MB else PASS
        out.append(_chk("disk", "Free disk space", st, f"{free / 1024:.1f} GB free", None if st == PASS else "Free some space: videos and analyses are large.", ["real_analysis"] if st == FAIL else []))
    except OSError as e:
        out.append(_chk("disk", "Free disk space", WARNING, f"could not be measured ({e.__class__.__name__})", None, []))
    return out


# ------------------------------------------------------------------------------------------------------------------ report
def _short(reasons):
    return "blocked by: " + ", ".join(r.split(":")[0].split(" (")[0] for r in reasons[:4]) + "."


def _worst(sts):
    return FAIL if FAIL in sts else WARNING if WARNING in sts else PASS


def run_checks(data_dir=None, *, weights: Optional[str] = None, deep: bool = False, test_detector_active: bool = False, settings: Optional[dict] = None,
               settings_warning: Optional[str] = None, log_file=None, probes: Optional[Probes] = None, requirements: Optional[Path] = None) -> dict:
    """The full report. Never raises."""
    pr = probes or Probes(); data = Path(data_dir or config.DATA_DIR)
    with tempfile.TemporaryDirectory(prefix="mai_prerun_") as tmp:
        ctx = {"probes": pr, "data_dir": data, "weights": weights, "deep": deep, "settings": settings, "settings_warning": settings_warning, "log_file": log_file, "tmpdir": Path(tmp),
               "requirements": parse_requirements(requirements or config.BASE_DIR / "requirements.txt")}
        fns = {"application": _application, "python": _python, "dependencies": _dependencies, "yolo": _yolo, "gpu_cpu": _gpu_cpu, "video": _video, "storage": _storage}
        groups = []
        for gid, title in GROUPS:
            if gid == "readiness": continue
            try: checks = fns[gid](ctx)
            except Exception as e:                                                      # a crashing check must not break the report
                checks = [_chk(f"{gid}_crashed", f"{title} check", FAIL, f"the check itself crashed: {e.__class__.__name__}: {e}", "Please report this with the log file.", ["real_analysis"])]
            groups.append({"id": gid, "title": title, "checks": checks})
    if test_detector_active:                                                            # tests only: a synthetic detector replaces YOLO, and every analysis is labelled SYNTHETIC
        for g in groups:
            if g["id"] in ("yolo", "dependencies"):
                for c in g["checks"]:
                    if c["status"] == FAIL and c["blocks"] == ["real_analysis"]: c["status"] = WARNING; c["detail"] += " (not needed: a TEST-ONLY detector is active)"; c["blocks"] = []
        groups[3]["checks"].append(_chk("test_detector", "TEST-ONLY detector", WARNING, "a synthetic test detector is active: every analysis is flagged SYNTHETIC TEST DATA", None, []))
    allc = [c for g in groups for c in g["checks"]]
    feats = []
    for fid, label in FEATURES.items():
        blockers = [c for c in allc if fid in c["blocks"] and c["status"] == FAIL]; limits = [c for c in allc if fid in c["blocks"] and c["status"] == WARNING]
        if fid == "existing_analyses": limits = []
        feats.append({"id": fid, "label": label, "status": FAIL if blockers else WARNING if limits else PASS,
                      "reasons": [f"{c['label']}: {c['detail']}" for c in (blockers or limits)], "fixes": [c["fix"] for c in (blockers or limits) if c["fix"]]})
    fs = {f["id"]: f for f in feats}
    state = NOT_READY if fs["real_analysis"]["status"] == FAIL else READY_WITH_LIMITS if fs["real_analysis"]["status"] == WARNING or any(f["status"] != PASS for f in feats) else READY
    ui_ok = fs["ui"]["status"] != FAIL
    summary = {READY: "Everything required for real analysis is in place.",
               READY_WITH_LIMITS: "Real analysis can run, with limits (see the warnings).",
               NOT_READY: "The interface opens" + (" and stored analyses can be viewed" if fs["existing_analyses"]["status"] != FAIL else "") + ", but a REAL analysis cannot start yet: " + _short(fs["real_analysis"]["reasons"])}[state]
    groups.append({"id": "readiness", "title": "Analysis Readiness", "checks": [_chk(f"feature_{f['id']}", f["label"], f["status"], "available" if f["status"] == PASS else (_short(f["reasons"]) if f["status"] == FAIL else "limited: " + ", ".join(r.split(":")[0].split(" (")[0] for r in f["reasons"][:3])),
                                                                                 f["fixes"][0] if f["fixes"] else None, []) for f in feats]})
    counts = {s: sum(1 for g in groups for c in g["checks"] if c["status"] == s) for s in (PASS, WARNING, FAIL)}
    return {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"), "app": {"name": config.APP_NAME, "version": config.APP_VERSION}, "deep": bool(deep),
            "overall": {"state": state, "ui_available": ui_ok, "summary": summary}, "counts": counts, "groups": groups, "features": feats, "log_file": Path(log_file).as_posix() if log_file else None}


def format_text(rep: dict) -> str:
    """Console rendering (used by `python app.py --check` and `python -m tools.prerun_check`)."""
    mark = {PASS: "[ PASS ]", WARNING: "[ WARN ]", FAIL: "[ FAIL ]"}; o = rep["overall"]; L = ["=" * 72, f"  {rep['app']['name']} v{rep['app']['version']}  -  PRE-RUN SYSTEM CHECK  ({rep['generated_at']})", "=" * 72]
    for g in rep["groups"]:
        L.append(f"\n{g['title'].upper()}")
        for c in g["checks"]:
            L.append(f"  {mark[c['status']]} {c['label']}: {c['detail']}")
            if c["fix"] and c["status"] != PASS: L.append(f"           fix: {c['fix']}")
    c = rep["counts"]; L += ["", "-" * 72, f"  RESULT: {o['state']}   (PASS {c[PASS]} · WARNING {c[WARNING]} · FAIL {c[FAIL]})", f"  {o['summary']}", "-" * 72]
    return "\n".join(L)
