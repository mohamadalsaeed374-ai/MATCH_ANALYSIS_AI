"""Background job manager: ONE heavy job at a time (analysis or annotated-video rendering) with progress, pause/resume and safe cancel.
Cancelling or failing never corrupts saved data: the runner works in a temporary folder that is atomically committed only on success."""
from __future__ import annotations
import logging, secrets, threading, time
from typing import Callable, Dict, List, Optional

from ..analysis_runner import AnalysisCancelled, AnalysisError, AnalysisOptions, analyze_into_store
from ..detector import ModelMissingError
from ..overlay_renderer import render_annotated_video
from ..video_processor import CancelToken
from .validation import ApiError

log = logging.getLogger("match_analysis_ai")
ACTIVE = ("queued", "running", "paused", "cancelling")


class Job:
    def __init__(self, kind: str, video_id: Optional[str], match_id: Optional[str] = None):
        self.id = secrets.token_hex(6); self.kind = kind; self.video_id = video_id; self.match_id = match_id
        self.state = "queued"; self.stage = "queued"; self.error: Optional[dict] = None; self.token = CancelToken()
        self.created = time.time(); self.started: Optional[float] = None; self.finished: Optional[float] = None
        self.done = 0; self.total: Optional[int] = None; self.frame_index = 0; self.thread: Optional[threading.Thread] = None
        self.synthetic = False; self.warnings: List[str] = []

    def to_dict(self) -> dict:
        el = (self.finished or time.time()) - self.started if self.started else 0.0
        fps = (self.done / el) if el > 0 and self.done else None
        eta = ((self.total - self.done) / fps) if fps and self.total and self.state in ("running", "paused") else None
        pct = None if not self.total else round(min(100.0, 100.0 * self.done / self.total), 1)
        return {"id": self.id, "kind": self.kind, "state": self.state, "stage": self.stage, "video_id": self.video_id, "match_id": self.match_id, "error": self.error,
                "progress": {"frames_done": self.done, "frames_total": self.total, "percent": 100.0 if self.state == "complete" else pct, "frame_index": self.frame_index,
                             "processing_fps": None if fps is None else round(fps, 2), "eta_s": None if eta is None else round(eta, 1), "elapsed_s": round(el, 1)},
                "warnings": self.warnings}


class JobManager:
    def __init__(self, store, videos, detector_factory: Callable[[AnalysisOptions], object]):
        self.store, self.videos, self.detector_factory = store, videos, detector_factory
        self._jobs: Dict[str, Job] = {}; self._lock = threading.RLock()

    # ---- queries ----
    def get(self, job_id) -> Job:
        with self._lock:
            if job_id not in self._jobs: raise ApiError(404, "not_found", "job not found")
            return self._jobs[job_id]

    def list(self) -> List[dict]:
        with self._lock: return [j.to_dict() for j in sorted(self._jobs.values(), key=lambda j: -j.created)]

    def active(self) -> Optional[Job]:
        with self._lock: return next((j for j in self._jobs.values() if j.state in ACTIVE), None)

    def uses_video(self, video_id) -> bool:
        a = self.active(); return bool(a and a.video_id == video_id)

    def _begin(self, job: Job):
        with self._lock:
            if self.active(): raise ApiError(409, "busy", "another job is already running", "wait for it to finish or cancel it")
            self._jobs[job.id] = job
            if len(self._jobs) > 50:
                for k in [k for k, j in sorted(self._jobs.items(), key=lambda kv: kv[1].created) if j.state not in ACTIVE][:10]: del self._jobs[k]

    # ---- starting ----
    def start_analysis(self, video_id: str, options: AnalysisOptions) -> Job:
        try: path = self.videos.path(video_id); meta = self.videos.get(video_id)
        except KeyError: raise ApiError(404, "not_found", "video not found")
        job = Job("analysis", video_id); self._begin(job)
        job.thread = threading.Thread(target=self._run_analysis, args=(job, path, meta["display_name"], options), daemon=True); job.thread.start(); return job

    def start_annotation(self, match_id: str) -> Job:
        meta = self.store.get_meta(match_id); vid = meta.get("video_id")
        try: path = self.videos.path(vid)
        except KeyError: raise ApiError(409, "video_missing", "the original video is no longer available, so the annotated video cannot be rendered")
        job = Job("annotation", vid, match_id); self._begin(job)
        job.thread = threading.Thread(target=self._run_annotation, args=(job, path), daemon=True); job.thread.start(); return job

    # ---- workers ----
    def _fail(self, job, code, message, hint=""):
        with self._lock: job.state, job.stage, job.finished, job.error = "failed", "failed", time.time(), {"code": code, "message": message, **({"hint": hint} if hint else {})}

    def _run_analysis(self, job: Job, path, display_name, options: AnalysisOptions):
        with self._lock: job.state, job.stage, job.started = "running", "loading_model", time.time()
        try:
            detector = self.detector_factory(options)
            job.synthetic = bool(getattr(detector, "is_synthetic", False)); job.warnings = list(getattr(detector, "device_warnings", []) or [])
            if job.token.cancelled: raise AnalysisCancelled()

            def progress(done, total, idx):
                job.stage, job.done, job.total, job.frame_index = "analyzing", done, total, idx
            mid = analyze_into_store(self.store, path, options, detector, job.token, progress, display_name)
            self.store.update_meta(mid, {"video_id": job.video_id})
            with self._lock: job.match_id, job.state, job.stage, job.finished = mid, "complete", "complete", time.time()
        except AnalysisCancelled:
            with self._lock: job.state, job.stage, job.finished = "cancelled", "cancelled", time.time()
        except (AnalysisError, ModelMissingError) as e:
            code = getattr(e, "code", "model_missing"); msg = getattr(e, "message", str(e))
            self._fail(job, code, msg, getattr(e, "hint", "") or ("See README 'Model setup'." if code == "model_missing" else ""))
        except Exception as e:                                                          # never leak a traceback to the client
            log.exception("analysis job failed"); self._fail(job, "analysis_failed", f"analysis failed: {e.__class__.__name__}: {e}")

    def _run_annotation(self, job: Job, path):
        with self._lock: job.state, job.stage, job.started = "running", "rendering", time.time()
        try:
            out = self.store.root / job.match_id / "annotated.mp4"
            def progress(done, total): job.done, job.total = done, total
            render_annotated_video(path, self.store, job.match_id, out, job.token, progress)
            with self._lock: job.state, job.stage, job.finished = "complete", "complete", time.time()
        except RuntimeError as e:
            if job.token.cancelled:
                with self._lock: job.state, job.stage, job.finished = "cancelled", "cancelled", time.time()
            else: self._fail(job, "render_failed", str(e))
        except Exception as e:
            log.exception("annotation job failed"); self._fail(job, "render_failed", f"rendering failed: {e.__class__.__name__}: {e}")

    # ---- control ----
    def cancel(self, job_id) -> Job:
        job = self.get(job_id)
        with self._lock:
            if job.state in ACTIVE: job.state = "cancelling"; job.token.cancel()
        return job

    def pause(self, job_id) -> Job:
        job = self.get(job_id)
        with self._lock:
            if job.state != "running": raise ApiError(409, "bad_state", f"cannot pause a job that is {job.state}")
            job.state = "paused"; job.token.pause()
        return job

    def resume(self, job_id) -> Job:
        job = self.get(job_id)
        with self._lock:
            if job.state != "paused": raise ApiError(409, "bad_state", f"cannot resume a job that is {job.state}")
            job.state = "running"; job.token.resume()
        return job

    def wait(self, job_id, timeout: float = 60.0) -> Job:
        job = self.get(job_id)
        if job.thread: job.thread.join(timeout)
        return job
