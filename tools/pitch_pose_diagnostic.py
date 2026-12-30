"""Offline diagnostic of the pitch-pose model on a real video. It changes nothing in the analysis pipeline.

    python -m tools.pitch_pose_diagnostic VIDEO [--with-detector]

Each sampled frame is judged ON ITS OWN (no propagation, no temporal policy): pitch model -> keypoint mapping ->
homography.calibrate. "calibrated" means the existing gates accepted the fit; it does NOT prove the lines are right.
Open index.html in the output folder and compare the projected lines with the real markings.
"""
from __future__ import annotations

import argparse, collections, csv, html, json, math, re, subprocess, sys, threading, time
from pathlib import Path

import cv2
import numpy as np

import config
from src.calibration_explain import projected_pitch_lines
from src.homography import CALIBRATED, APPROXIMATE, UNCALIBRATED, calibrate
from src.pitch_keypoint_estimator import DEFAULT_DET_CONF, DEFAULT_IMGSZ, PitchKeypointEstimator, PitchModelError
from src.pitch_keypoint_mapping import DEFAULT_MIN_CONFIDENCE, INDEX_TO_LANDMARK, map_model_output
from src.pitch_model import PitchModel
from src.video_processor import VideoError, iter_frames, probe

IMAGE_WIDTH = 1280
MAX_CONSECUTIVE_ERRORS = 5
COLORS = {CALIBRATED: (0, 220, 0), APPROXIMATE: (0, 165, 255), UNCALIBRATED: (0, 0, 255)}


class GpuMonitor:
    """Device-wide GPU memory (all processes, including the CUDA context) sampled from nvidia-smi.

    Device-wide because nvidia-smi reports no per-process memory under Windows WDDM. Close other GPU programs.
    Falls back to torch.cuda.mem_get_info (also device-wide) when nvidia-smi cannot be run."""

    def __init__(self, index: int = 0, interval_s: float = 0.2, run=subprocess.run):
        self.index, self.interval, self._run = index, interval_s, run
        self.baseline = self.peak = self.total = self.name = self.source = None
        self._stop = threading.Event(); self._thread = None; self._lock = threading.Lock()

    def query(self):
        """(used MiB, total MiB, name, source) or None."""
        try:
            r = self._run(["nvidia-smi", f"--id={self.index}", "--query-gpu=memory.used,memory.total,name",
                           "--format=csv,noheader,nounits"], capture_output=True, encoding="utf-8", errors="replace", timeout=10)
            if r.returncode == 0:
                used, total, name = (p.strip() for p in r.stdout.strip().splitlines()[0].split(",", 2))
                return float(used), float(total), name, "nvidia-smi"
        except Exception:
            pass
        torch = sys.modules.get("torch")                         # never import torch just to measure
        try:
            if torch is not None and torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info(self.index)
                return (total - free) / 2**20, total / 2**20, torch.cuda.get_device_name(self.index), "torch.cuda.mem_get_info"
        except Exception:
            pass
        return None

    def sample(self):
        q = self.query()
        if q is None:
            return None
        with self._lock:
            used, self.total, self.name, self.source = q
            self.baseline = used if self.baseline is None else self.baseline
            self.peak = used if self.peak is None else max(self.peak, used)
        return used

    def start(self):
        self.sample()                                            # baseline: before any model is loaded
        def loop():
            while not self._stop.wait(self.interval):
                self.sample()
        self._thread = threading.Thread(target=loop, daemon=True); self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(15)
        self.sample()

    def report(self) -> dict:
        if self.peak is None:
            return {"available": False, "note": "GPU memory could not be read (no nvidia-smi and no CUDA)"}
        r = lambda v: round(v, 1)
        out = {"available": True, "source": self.source, "gpu": self.name, "total_mib": r(self.total),
               "used_before_loading_mib": r(self.baseline), "peak_used_mib": r(self.peak),
               "increase_mib": r(self.peak - self.baseline), "free_at_peak_mib": r(self.total - self.peak),
               "note": "device-wide readings, sampled; very short spikes can be missed"}
        torch = sys.modules.get("torch")
        try:
            if torch is not None and torch.cuda.is_available():
                out["torch_max_allocated_mib"] = r(torch.cuda.max_memory_allocated(self.index) / 2**20)
                out["torch_max_reserved_mib"] = r(torch.cuda.max_memory_reserved(self.index) / 2**20)
        except Exception:
            pass
        return out


def sample_stride(fps: float, frame_count: int, interval_s: float, max_samples: int) -> int:
    stride = max(1, round(interval_s * (fps or 25.0)))
    if frame_count > 0:
        stride = max(stride, math.ceil(frame_count / max_samples))      # spread the samples over the whole video
    return stride


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")[:60] or "video"


def _write_jpeg(path: Path, image):
    if image.shape[1] > IMAGE_WIDTH:
        s = IMAGE_WIDTH / image.shape[1]
        image = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise OSError(f"could not encode {path.name}")
    path.write_bytes(buf.tobytes())                              # cv2.imwrite fails silently on non-ASCII Windows paths


def draw_overlay(frame, keypoints, mapping, result, label: str):
    img = frame.copy()
    t = max(1, round(img.shape[1] / 960))
    status = result.status if result is not None else UNCALIBRATED
    if result is not None:
        for line in projected_pitch_lines(result):
            cv2.polylines(img, [np.round(np.array(line)).astype(np.int32)], False, COLORS[status], t, cv2.LINE_AA)
    if keypoints is not None:
        used = {o["name"] for o in mapping.observations}
        for i, (x, y, c) in enumerate(keypoints):
            if not (np.isfinite([x, y, c]).all() and c >= 0.1 and (x or y)):
                continue
            ok = INDEX_TO_LANDMARK.get(i) in used
            color = (0, 255, 255) if ok else (60, 60, 255)
            p = (int(round(float(x))), int(round(float(y))))
            cv2.circle(img, p, (4 if ok else 3) * t, color, -1 if ok else t, cv2.LINE_AA)
            cv2.putText(img, f"{i} {c:.2f}", (p[0] + 5 * t, p[1] - 4 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * t, color, t, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (img.shape[1], 26 * t), (0, 0, 0), -1)
    cv2.putText(img, label, (8, 18 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * t, COLORS[status], t, cv2.LINE_AA)
    return img


def judge(keypoints, image_shape, pitch):
    """(mapping result or None, calibration result or None) for one frame, with the unchanged project gates."""
    if keypoints is None:
        return None, None
    mapping = map_model_output(keypoints, image_shape)
    return mapping, calibrate(mapping.observations, image_shape, pitch)


def run(video, out_dir, make_estimator, make_detector=None, interval_s: float = 0.5, max_samples: int = 200,
        pitch: PitchModel | None = None, monitor: GpuMonitor | None = None) -> dict:
    if not (math.isfinite(interval_s) and interval_s > 0) or max_samples < 1:
        raise ValueError("interval must be > 0 and max samples >= 1")
    info = probe(video)
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"output folder is not empty: {out}")
    (out / "images").mkdir(parents=True, exist_ok=True)
    pitch = pitch or PitchModel()
    stride = sample_stride(info.fps, info.frame_count, interval_s, max_samples)
    monitor = monitor or GpuMonitor()
    rows, errors, detector_error = [], [], None
    zeroed = preserved = consecutive = 0
    estimator = detector = None
    monitor.start()
    try:
        estimator = make_estimator()
        detector = make_detector() if make_detector else None
        after_load = monitor.sample()
        for idx, frame in iter_frames(video, stride):
            row = {"frame": idx, "time_s": round(idx / info.fps, 2) if info.fps else None}
            keypoints = mapping = result = None
            if detector is not None:
                try:
                    detector.detect(frame)
                except Exception as e:
                    detector_error = f"frame {idx}: {e.__class__.__name__}: {e}"; detector = None
            started = time.perf_counter()
            try:
                keypoints = estimator.estimate(frame); consecutive = 0
            except PitchModelError as e:
                errors.append(f"frame {idx}: {e}"); row["error"] = str(e); consecutive += 1
            row["inference_ms"] = round(1000 * (time.perf_counter() - started), 1)
            monitor.sample()
            if keypoints is not None:
                low = (keypoints[:, 2] > 0) & (keypoints[:, 2] < DEFAULT_MIN_CONFIDENCE)
                at_origin = (keypoints[:, 0] == 0) & (keypoints[:, 1] == 0)
                zeroed += int((low & at_origin).sum()); preserved += int((low & ~at_origin).sum())
                mapping, result = judge(keypoints, frame.shape, pitch)
            row.update(found=keypoints is not None, det_conf=getattr(estimator, "last_det_conf", None),
                       status=result.status if result else UNCALIBRATED,
                       confidence=round(float(result.confidence), 3) if result else 0.0,
                       n_observations=len(mapping.observations) if mapping else 0,
                       n_inliers=result.n_inliers if result else 0,
                       rmse_px=None if not result or result.rmse_px is None else round(result.rmse_px, 2),
                       loo_rmse_m=None if not result or result.loo_rmse_m is None else round(result.loo_rmse_m, 3),
                       spread=round(float(result.spread), 3) if result else 0.0,
                       outliers=list(result.outliers) if result else [],
                       reasons=list(result.reasons) if result else (["model error"] if "error" in row else ["no pitch detected"]),
                       mapping_rejected=dict(collections.Counter(reason for _, reason in mapping.rejected)) if mapping else {})
            n = len(rows)
            row["image"], row["raw"] = f"images/{n:04d}_overlay.jpg", f"images/{n:04d}_raw.jpg"
            label = f"frame {idx}  {row['status'].upper()}  conf {row['confidence']}  points {row['n_observations']}"
            _write_jpeg(out / row["image"], draw_overlay(frame, keypoints, mapping, result, label))
            _write_jpeg(out / row["raw"], frame)
            rows.append(row)
            if consecutive >= MAX_CONSECUTIVE_ERRORS:
                errors.append(f"stopped after {consecutive} consecutive model errors"); break
            if len(rows) >= max_samples:
                break
    finally:
        monitor.stop()
        if estimator is not None:
            estimator.close()
    if not rows:
        raise VideoError("no frames could be decoded from the video")

    counts = collections.Counter(r["status"] for r in rows)
    times = [r["inference_ms"] for r in rows[1:]] or [rows[0]["inference_ms"]]      # the first call includes warm-up
    memory = monitor.report()
    memory["used_after_loading_mib"] = after_load
    memory["detector_loaded_and_run"] = make_detector is not None and detector_error is None
    summary = {
        "video": {"name": Path(video).name, "width": info.width, "height": info.height, "fps": info.fps, "frames": info.frame_count},
        "settings": {"stride": stride, "seconds_between_samples": round(stride / (info.fps or 25.0), 2), "fps_assumed": not info.fps,
                     "det_conf": getattr(estimator, "det_conf", None), "keypoint_conf": DEFAULT_MIN_CONFIDENCE,
                     "imgsz": getattr(estimator, "imgsz", None), "device": getattr(estimator, "device", None),
                     "pitch_m": [pitch.length, pitch.width]},
        "samples": len(rows), "pitch_found": sum(r["found"] for r in rows),
        "status_counts": {s: counts.get(s, 0) for s in (CALIBRATED, APPROXIMATE, UNCALIBRATED)},
        "calibrated_fraction": round(counts.get(CALIBRATED, 0) / len(rows), 4),
        "observation_histogram": dict(sorted(collections.Counter(r["n_observations"] for r in rows).items())),
        "frames_with_outliers": sum(bool(r["outliers"]) for r in rows),
        "top_reasons": collections.Counter(x for r in rows if r["status"] != CALIBRATED for x in r["reasons"]).most_common(8),
        "inference_ms": {"median": round(float(np.median(times)), 1), "p90": round(float(np.percentile(times, 90)), 1)},
        "low_confidence_keypoints": {"moved_to_origin_by_library": zeroed, "coordinates_preserved": preserved},
        "gpu_memory": memory, "errors": errors, "detector_error": detector_error,
        "warnings": list(getattr(estimator, "warnings", [])),
    }
    (out / "report.json").write_text(json.dumps({"summary": summary, "samples": rows}, indent=2, allow_nan=False, default=float), encoding="utf-8")
    fields = ["frame", "time_s", "status", "confidence", "found", "det_conf", "n_observations", "n_inliers", "rmse_px",
              "loo_rmse_m", "spread", "inference_ms", "outliers", "reasons"]
    with open(out / "samples.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fields, extrasaction="ignore"); w.writeheader()
        for r in rows:
            w.writerow({**r, "outliers": "; ".join(r["outliers"]), "reasons": "; ".join(r["reasons"])})
    (out / "index.html").write_text(review_page(summary, rows), encoding="utf-8")
    return summary


def review_page(summary: dict, rows: list) -> str:
    cards = "".join(
        f'<figure data-s="{html.escape(r["status"])}" data-f="{r["frame"]}">'
        f'<img loading="lazy" src="{r["image"]}" data-o="{r["image"]}" data-r="{r["raw"]}" alt="frame {r["frame"]}">'
        f'<figcaption>frame {r["frame"]} &middot; {r["time_s"]} s &middot; <b>{r["status"]}</b> &middot; points {r["n_observations"]}'
        f'<br>{html.escape("; ".join(r["reasons"]))}<br>'
        f'<label><input type="radio" name="m{r["frame"]}" value="match"> lines match</label> '
        f'<label><input type="radio" name="m{r["frame"]}" value="mismatch"> lines do not match</label></figcaption></figure>'
        for r in rows)
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pitch diagnostic</title><style>body{{font-family:sans-serif;margin:16px;background:#111;color:#eee}}
figure{{margin:0 0 24px;max-width:1280px}}img{{width:100%;cursor:pointer}}button{{margin-inline-end:6px}}pre,textarea{{white-space:pre-wrap;width:100%}}</style>
<h1>{html.escape(summary["video"]["name"])}</h1><pre>{html.escape(json.dumps(summary, indent=2, default=float))}</pre>
<p>Click an image to switch between the projected lines and the original frame. Judge the lines AWAY from the yellow points:
near the points they fit by construction. Green = accepted as calibrated, orange = approximate. Marks are not saved: copy the box below before closing.</p>
<p><button data-show="all">all</button><button data-show="calibrated">calibrated</button><button data-show="approximate">approximate</button><button data-show="uncalibrated">uncalibrated</button></p>
<p id="tally"></p><textarea id="marks" rows="4" readonly></textarea>{cards}
<script>
document.addEventListener("click", function (e) {{
  var t = e.target;
  if (t.tagName === "IMG") t.src = t.getAttribute("src") === t.dataset.o ? t.dataset.r : t.dataset.o;
  if (t.dataset.show) document.querySelectorAll("figure").forEach(function (f) {{ f.hidden = t.dataset.show !== "all" && f.dataset.s !== t.dataset.show; }});
}});
document.addEventListener("change", function () {{
  var out = {{match: [], mismatch: []}};
  document.querySelectorAll("input:checked").forEach(function (i) {{ var f = i.closest("figure"); out[i.value].push(f.dataset.f + " (" + f.dataset.s + ")"); }});
  document.getElementById("tally").textContent = "match: " + out.match.length + ", mismatch: " + out.mismatch.length;
  document.getElementById("marks").value = "match: " + out.match.join(", ") + "\\nmismatch: " + out.mismatch.join(", ");
}});
</script></html>"""


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description="Diagnose the pitch-pose model on a video (read-only for the project).")
    ap.add_argument("video")
    ap.add_argument("--out", help="empty or new output folder (default: data/reports/pitch_diagnostic/...)")
    ap.add_argument("--weights", help="pitch model file (default: models/pitch_kpts32_y8s_640_e500_AO.pt)")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    ap.add_argument("--det-conf", type=float, default=DEFAULT_DET_CONF, help="pitch BOX confidence (keypoint threshold is not affected)")
    ap.add_argument("--interval", type=float, default=0.5, help="minimum seconds between samples")
    ap.add_argument("--max-samples", type=int, default=200, help="long videos are sampled evenly up to this many frames")
    ap.add_argument("--with-detector", action="store_true", help="also load and run the player/ball detector (memory check)")
    ap.add_argument("--pitch-length", type=float, default=105.0)
    ap.add_argument("--pitch-width", type=float, default=68.0)
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else config.REPORT_DIR / "pitch_diagnostic" / f"{safe_name(Path(a.video).stem)}_{time.strftime('%Y%m%d_%H%M%S')}"

    def make_detector():
        from src.detector_factory import create_detector
        return create_detector(None, a.device)

    try:
        s = run(a.video, out, lambda: PitchKeypointEstimator(a.weights, a.device, a.imgsz, a.det_conf),
                make_detector if a.with_detector else None, a.interval, a.max_samples,
                PitchModel(a.pitch_length, a.pitch_width))
    except (PitchModelError, VideoError, ValueError, RuntimeError, OSError) as e:
        print(f"ERROR: {e.__class__.__name__}: {e}", file=sys.stderr)
        return 2
    print(json.dumps(s, indent=2, default=float))
    print(f"\nReview the lines: {out / 'index.html'}")
    if s["detector_error"]:
        print(f"WARNING: the detector failed, so the memory figures do NOT cover both models ({s['detector_error']})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
