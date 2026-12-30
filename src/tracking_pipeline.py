"""Per-frame tracking orchestration. Roles are tracked by separate, independent trackers."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence
import numpy as np
from . import detections as D
from .appearance import extract_feature
from .ball_tracker import BallTracker, BallState
from .camera_motion import CameraMotionEstimator, CameraMotion
from .scene_cut import SceneCutDetector
from .team_assigner import TeamAssigner
from .player_tracker import TrackerConfig, TrackOutput, create_person_tracker


@dataclass
class FrameTracks:
    frame_idx: int
    players: List[TrackOutput]
    goalkeepers: List[TrackOutput]
    referees: List[TrackOutput]
    ball: BallState
    camera_reliable: bool
    n_raw_detections: int
    n_after_cleaning: int
    scene_cut: bool = False
    camera_motion: Optional[CameraMotion] = None      # consumed by PitchCalibrator; not serialised

    def to_dict(self):
        return {"frame": self.frame_idx, "players": [t.to_dict() for t in self.players],
                "goalkeepers": [t.to_dict() for t in self.goalkeepers],
                "referees": [t.to_dict() for t in self.referees], "ball": self.ball.to_dict(),
                "camera_reliable": self.camera_reliable,
                "n_raw_detections": self.n_raw_detections, "n_after_cleaning": self.n_after_cleaning,
                "scene_cut": self.scene_cut}


class TrackingPipeline:
    ROLE_ATTR = {"player": "players", "goalkeeper": "goalkeepers", "referee": "referees"}

    def __init__(self, frame_width: int, fps: float = 25.0, backend: str = "auto",
                 cfg: Optional[TrackerConfig] = None, use_camera_motion: bool = True, use_appearance: bool = True,
                 detect_scene_cuts: bool = True, team_assigner: Optional[TeamAssigner] = None):
        cfg = cfg or TrackerConfig(max_lost=max(10, int(round(1.2 * (fps or 25)))))
        self.trackers = {r: create_person_tracker(r, backend, cfg, fps or 25.0) for r in D.PERSON_ROLES}
        self.ball = BallTracker(frame_width)
        self.cam = CameraMotionEstimator() if use_camera_motion else None
        self.use_appearance = use_appearance
        self.cut_detector = SceneCutDetector() if detect_scene_cuts else None
        self.team_assigner = team_assigner
        self.backend = self.trackers["player"].backend

    def process(self, frame, raw: Sequence[D.Detection], frame_idx: int) -> FrameTracks:
        cut = bool(self.cut_detector.update(frame)) if self.cut_detector else False
        if cut:                                   # identity across a camera cut is not preserved or claimed
            for trk in self.trackers.values():
                trk.reset()
            self.ball.reset()
            if self.cam:
                self.cam.reset()
        dets = D.clean(raw, frame.shape)
        people = [d for d in dets if d.role in D.PERSON_ROLES]
        cm = self.cam.estimate(frame, [d.box for d in people]) if self.cam else None
        if self.use_appearance:
            for d in people:
                if d.feature is None:
                    d.feature = extract_feature(frame, d.box)
        out: Dict[str, List[TrackOutput]] = {}
        for role, trk in self.trackers.items():
            out[self.ROLE_ATTR[role]] = trk.update(dets, frame_idx, cm, frame)
        ball = self.ball.update(dets, cm)
        if self.team_assigner is not None:        # only outfield players vote; GK/referees are never fed
            for t in out["players"]:
                self.team_assigner.add_observation(t.track_id, frame, t.box, t.score, t.ambiguous)
        return FrameTracks(frame_idx, out["players"], out["goalkeepers"], out["referees"], ball,
                           bool(cm.reliable) if cm else False, len(raw), len(dets), cut, cm)
