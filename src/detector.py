"""YOLO detector wrapper (UNTESTED in the dev sandbox: no weights / no Ultralytics available there).

Expected model: a football-specific YOLO model whose class names include some of
  player, goalkeeper, referee, ball
Place it at models/football_yolo.pt (see README). A generic COCO model only knows 'person' and
'sports ball' and CANNOT separate goalkeepers/referees - in that case everything is reported as
'player' and the role split must come from later analysis, never guessed here."""
from __future__ import annotations
from pathlib import Path
from typing import List
import numpy as np
import config
from .detections import Detection


class ModelMissingError(RuntimeError):
    pass


class WrongModelError(ModelMissingError):
    """The weights file exists and loads, but is not a usable football DETECTION model (e.g. a pose / keypoint model such as a
    pitch-keypoint model, or a model whose classes map to no player). Raised BEFORE any frame is analysed (Stage 4.2-A)."""


_NAME_TO_ROLE = {"player": "player", "players": "player", "goalkeeper": "goalkeeper", "goalie": "goalkeeper",
                 "referee": "referee", "ref": "referee", "ball": "ball", "sports ball": "ball", "person": "player"}


def check_model_suitability(task, names) -> dict:
    """Decides, from the model's declared task and class names only, whether it can serve as THE football detector.
    Returns {"roles": {class_name: role}, "warnings": [...]}; raises WrongModelError otherwise. Pure function (no model needed)."""
    if task not in (None, "detect"):
        raise WrongModelError(
            f"This weights file is a '{task}' model, not an object-detection model. The detector slot needs a football detection "
            f"model (classes such as player, goalkeeper, referee, ball). A pitch-keypoint / pose model cannot be used here.")
    items = list(names.items()) if isinstance(names, dict) else list(enumerate(names or []))
    roles = {str(n): _NAME_TO_ROLE[str(n).lower()] for _, n in items if str(n).lower() in _NAME_TO_ROLE}
    if not any(r in ("player", "goalkeeper") for r in roles.values()):
        shown = ", ".join(str(n) for _, n in items[:12]) or "none"
        raise WrongModelError(f"None of this model's classes ({shown}) is a player or goalkeeper class, so it cannot detect players. "
                              f"Expected class names such as player, goalkeeper, referee, ball.")
    warnings = []
    if "ball" not in roles.values():
        warnings.append("this model has no ball class: ball tracking, possession and passes will be unavailable (a separate ball model is not supported yet)")
    if "referee" not in roles.values():
        warnings.append("this model has no referee class: referees cannot be separated from players")
    return {"roles": roles, "warnings": warnings}


class YoloDetector:
    kind = "yolo"            # provenance: recorded with every analysis
    is_synthetic = False

    def __init__(self, weights: str | Path | None = None, device: str = "auto", imgsz: int = 1280, conf: float = 0.1):
        weights = Path(weights) if weights else config.MODEL_DIR / "football_yolo.pt"
        if not weights.is_file():
            raise ModelMissingError(
                f"Model file not found: {weights}\nSee README 'Model setup' for download/installation instructions.")
        try:
            from ultralytics import YOLO
            import torch
        except ImportError as e:
            raise ModelMissingError("Ultralytics/PyTorch not installed. See README 'Installation'.") from e
        self.device = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.model = YOLO(str(weights)); self.imgsz, self.conf = imgsz, conf
        self.names = self.model.names
        self.weights_name = weights.name                                    # provenance: recorded with every analysis
        suit = check_model_suitability(getattr(self.model, "task", None), self.names)      # fail early, never mid-analysis
        self.class_roles, self.model_warnings = suit["roles"], suit["warnings"]

    def detect(self, frame) -> List[Detection]:
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        out = []
        for b, s, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            role = _NAME_TO_ROLE.get(str(self.names[int(c)]).lower())
            if role:
                out.append(Detection(b, float(s), role))
        return out
