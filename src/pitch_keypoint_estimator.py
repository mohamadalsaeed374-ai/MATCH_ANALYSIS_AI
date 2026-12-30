"""Pitch-pose model wrapper: frame -> (32, 3) keypoints of the most confident pitch, or None.

Independent from the player/ball detector. It does not map indices, filter keypoints or compute a homography
(see pitch_keypoint_mapping and homography). NOT connected to the analysis pipeline yet.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Optional

import numpy as np

import config
from .detector_factory import resolve_device
from .pitch_keypoint_mapping import N_KEYPOINTS

DEFAULT_WEIGHTS_NAME = "pitch_kpts32_y8s_640_e500_AO.pt"
DEFAULT_IMGSZ = 640
# Confidence of the PITCH BOX (Ultralytics' default). Unrelated to the per-keypoint threshold of the mapping module.
DEFAULT_DET_CONF = 0.25
CLASS_NAME = "pitch"


class PitchModelError(RuntimeError):
    """The pitch model is missing, unusable, or returned something unexpected."""


def _numpy(value) -> np.ndarray:
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


class PitchKeypointEstimator:
    """Loads the model once; call estimate() per sampled frame and close() when done."""

    def __init__(self, weights: str | Path | None = None, device: str = "auto", imgsz: int = DEFAULT_IMGSZ,
                 det_conf: float = DEFAULT_DET_CONF, yolo_factory: Optional[Callable] = None,
                 cuda_available: Optional[bool] = None):
        if isinstance(det_conf, bool) or not isinstance(det_conf, (int, float)) or not (math.isfinite(det_conf) and 0 < det_conf <= 1):
            raise ValueError("det_conf must be a number in (0, 1]")
        path = Path(weights) if weights else config.MODEL_DIR / DEFAULT_WEIGHTS_NAME
        if not path.is_file():
            raise PitchModelError(f"pitch model not found: {path}")
        if yolo_factory is None:
            try:
                from ultralytics import YOLO
            except ImportError as e:
                raise PitchModelError("Ultralytics/PyTorch not installed") from e
            yolo_factory = YOLO
        self.device, self.warnings = resolve_device(device, _cuda_available() if cuda_available is None else cuda_available)
        self.imgsz, self.det_conf, self.weights_name = int(imgsz), float(det_conf), path.name
        self.last_det_conf: Optional[float] = None
        try:
            self.model = yolo_factory(str(path))
        except Exception as e:
            raise PitchModelError(f"could not load {path.name}: {e.__class__.__name__}: {e}") from e
        self._validate()

    def _validate(self):
        task = getattr(self.model, "task", None)
        if task != "pose":
            raise PitchModelError(f"expected a 'pose' model, got task={task!r}")
        names = getattr(self.model, "names", None) or {}
        values = [str(v).lower() for v in (names.values() if isinstance(names, dict) else names)]
        if CLASS_NAME not in values:
            raise PitchModelError(f"expected a '{CLASS_NAME}' class, got {values[:12]}")
        inner = getattr(self.model, "model", None)
        shape = getattr(inner, "kpt_shape", None) or (getattr(inner, "yaml", None) or {}).get("kpt_shape")
        if shape is not None and list(shape) != [N_KEYPOINTS, 3]:
            raise PitchModelError(f"expected kpt_shape [{N_KEYPOINTS}, 3], got {list(shape)}")
        # When the attribute is absent, the shape of the first output is still checked in estimate().
        self.pitch_class = next(i for i, v in (names.items() if isinstance(names, dict) else enumerate(names))
                                if str(v).lower() == CLASS_NAME)

    def estimate(self, frame) -> Optional[np.ndarray]:
        """(32, 3) float32 array of x, y (pixels of `frame`), confidence; None when no pitch is detected."""
        if self.model is None:
            raise PitchModelError("the estimator is closed")
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
            raise ValueError("frame must be a non-empty HxWx3 image")
        self.last_det_conf = None
        try:
            result = self.model.predict(frame, imgsz=self.imgsz, conf=self.det_conf, device=self.device, verbose=False)[0]
            boxes, keypoints = result.boxes, result.keypoints
            if boxes is None or keypoints is None or keypoints.data is None:
                return None
            conf, cls, data = _numpy(boxes.conf), _numpy(boxes.cls), _numpy(keypoints.data)
        except Exception as e:
            raise PitchModelError(f"pitch inference failed: {e.__class__.__name__}: {e}") from e
        candidates = np.flatnonzero((cls.astype(int) == self.pitch_class) & (conf >= self.det_conf))
        if candidates.size == 0:
            return None
        if data.ndim != 3 or data.shape[0] != len(conf) or data.shape[1:] != (N_KEYPOINTS, 3):
            raise PitchModelError(f"expected keypoints of shape (N, {N_KEYPOINTS}, 3), got {data.shape}")
        best = int(candidates[np.argmax(conf[candidates])])
        self.last_det_conf = float(conf[best])
        return data[best].astype(np.float32, copy=True)

    def close(self):
        """Releases the model and PyTorch's cached GPU memory. Safe to call twice."""
        if self.model is None:
            return
        self.model = None
        if self.device.startswith("cuda"):
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
