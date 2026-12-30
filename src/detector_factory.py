"""Real-detector availability, device selection and construction.

Nothing here ever returns a synthetic detector: the application can only obtain a detector through this module (real YOLO)
unless test code explicitly injects one into the web app factory. If real detection is unavailable the reason and the exact
installation steps are reported; analysis is refused. No fake detections are produced to fill the gap."""
from __future__ import annotations
import importlib.util
from pathlib import Path
from typing import Callable, Optional

import config
from .detector import ModelMissingError, YoloDetector

INSTALL_HINT = (
    "To enable real detection: (1) pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 "
    "(CPU only: pip install torch torchvision), (2) pip install ultralytics, (3) place a football-specific YOLO model "
    "(classes such as player, goalkeeper, referee, ball) at models/football_yolo.pt. See README 'Model setup'.")


def _cuda_info():
    try:
        import torch                                                    # only imported when installed
        if torch.cuda.is_available():
            return True, torch.cuda.get_device_name(0), None
        return False, None, "PyTorch is installed but CUDA is not available"
    except Exception as e:
        return False, None, f"PyTorch not usable: {e.__class__.__name__}"


def detector_status(weights: Optional[str] = None, find_spec: Callable = importlib.util.find_spec, cuda_probe: Callable = _cuda_info) -> dict:
    """Describes whether REAL detection can run, without loading a model."""
    w = Path(weights) if weights else config.MODEL_DIR / "football_yolo.pt"
    has_torch, has_ultra = find_spec("torch") is not None, find_spec("ultralytics") is not None
    problems = []
    if not has_torch: problems.append("PyTorch is not installed")
    if not has_ultra: problems.append("Ultralytics is not installed")
    if not w.is_file(): problems.append(f"model weights not found at {w.as_posix()}")
    cuda, name, cuda_reason = cuda_probe() if has_torch else (False, None, "PyTorch not installed")
    return {"available": not problems, "reason": "; ".join(problems) or None, "hint": None if not problems else INSTALL_HINT,
            "torch": has_torch, "ultralytics": has_ultra, "weights_path": w.as_posix(), "weights_found": w.is_file(),
            "gpu": {"cuda_available": cuda, "device_name": name, "note": cuda_reason}, "kind": "yolo"}


def resolve_device(preference: str, cuda_available: bool):
    """('cuda:0'|'cpu', warnings). A cuda request without CUDA falls back to CPU with a warning (never silently)."""
    if preference not in ("auto", "cuda", "cpu"):
        raise ValueError(f"device must be auto, cuda or cpu (got {preference!r})")
    if preference == "cpu" or (preference == "auto" and not cuda_available):
        return "cpu", []
    if cuda_available:
        return "cuda:0", []
    return "cpu", ["CUDA was requested but is not available: running on CPU (slower)"]


def create_detector(weights: Optional[str] = None, device: str = "auto", status: Optional[dict] = None, imgsz: Optional[int] = None):
    """Builds the REAL YOLO detector or raises ModelMissingError with the reason and installation steps."""
    st = status or detector_status(weights)
    if not st["available"]:
        raise ModelMissingError(f"Real detection is unavailable: {st['reason']}. {INSTALL_HINT}")
    dev, warnings = resolve_device(device, st["gpu"]["cuda_available"])
    det = YoloDetector(weights, dev) if imgsz is None else YoloDetector(weights, dev, imgsz=imgsz)
    det.device_warnings = warnings
    return det
