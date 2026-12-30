"""Video validation, metadata and memory-safe frame streaming."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Iterator, Optional, Tuple
import threading
import cv2
import numpy as np
import config


class VideoError(Exception):
    """Raised for any unreadable / unsupported / corrupt video."""


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float
    size_bytes: int

    def to_dict(self) -> dict:
        return asdict(self)


def validate_extension(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in config.ALLOWED_EXTENSIONS:
        raise VideoError(f"Unsupported format '{ext}'. Allowed: {sorted(config.ALLOWED_EXTENSIONS)}")
    return ext


def probe(path: str | Path) -> VideoInfo:
    p = Path(path)
    if not p.is_file():
        raise VideoError(f"File not found: {p}")
    validate_extension(p.name)
    cap = cv2.VideoCapture(str(p))
    try:
        if not cap.isOpened():
            raise VideoError("Could not open video (corrupt or unsupported codec).")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if w <= 0 or h <= 0:
            raise VideoError("Video reports invalid dimensions.")
        if fps <= 0 or fps > 240:
            fps = 0.0
        dur = (n / fps) if fps and n > 0 else 0.0
        return VideoInfo(str(p), w, h, fps, max(n, 0), dur, p.stat().st_size)
    finally:
        cap.release()


class CancelToken:
    """Thread-safe pause/cancel control for long-running processing."""
    def __init__(self):
        self._cancel = threading.Event()
        self._run = threading.Event()
        self._run.set()

    def cancel(self): self._cancel.set(); self._run.set()
    def pause(self): self._run.clear()
    def resume(self): self._run.set()
    @property
    def cancelled(self) -> bool: return self._cancel.is_set()
    def wait_if_paused(self): self._run.wait()


def iter_frames(path: str | Path, stride: int = 1,
                token: Optional[CancelToken] = None,
                progress: Optional[Callable[[int, int], None]] = None,
                pts_ms: Optional[dict] = None
                ) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield (frame_index, BGR frame) one at a time; never holds more than one frame.

    If `pts_ms` (a dict) is given, `pts_ms["last"]` is set before each yield to the container timestamp (ms) of the
    yielded frame as reported by OpenCV (CAP_PROP_POS_MSEC), or None when it is missing / not finite / negative."""
    if stride < 1:
        raise ValueError("stride must be >= 1")
    info = probe(path)
    cap = cv2.VideoCapture(str(path))
    idx, failures = 0, 0
    try:
        while True:
            if token:
                token.wait_if_paused()
                if token.cancelled:
                    return
            ok, frame = cap.read()
            if not ok:
                if info.frame_count and idx < info.frame_count - 2:
                    failures += 1
                    if failures >= config.MAX_DECODE_FAILURES:
                        raise VideoError(f"Decoding failed repeatedly near frame {idx}.")
                    idx += 1
                    continue
                return
            failures = 0
            if idx % stride == 0:
                if pts_ms is not None:
                    v = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                    pts_ms["last"] = v if (np.isfinite(v) and (v > 0 or idx == 0)) else None
                yield idx, frame
                if progress:
                    progress(idx + 1, info.frame_count)
            idx += 1
    finally:
        cap.release()
