"""Detection data model + filtering (confidence, NMS, duplicate/implausible removal).
Roles are kept strictly separate: player / goalkeeper / referee / ball."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Sequence
import numpy as np

PERSON_ROLES = ("player", "goalkeeper", "referee")
ALL_ROLES = PERSON_ROLES + ("ball",)


@dataclass
class Detection:
    box: np.ndarray                      # xyxy, float
    score: float
    role: str                            # one of ALL_ROLES
    feature: Optional[np.ndarray] = None  # unit-L2 sqrt-histogram, optional
    overlapped: bool = False             # heavily overlapped by another detection

    def __post_init__(self):
        self.box = np.asarray(self.box, dtype=np.float64).reshape(4)
        if self.role not in ALL_ROLES:
            raise ValueError(f"unknown role {self.role!r}")

    @property
    def center(self): return np.array([(self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2])
    @property
    def height(self): return float(self.box[3] - self.box[1])


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float).reshape(-1, 4); b = np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2]); rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    aa = (a[:, 2] - a[:, 0]).clip(0) * (a[:, 3] - a[:, 1]).clip(0)
    ab = (b[:, 2] - b[:, 0]).clip(0) * (b[:, 3] - b[:, 1]).clip(0)
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def nms(dets: Sequence[Detection], iou_thr: float = 0.6) -> List[Detection]:
    """Greedy NMS within one role."""
    order = sorted(dets, key=lambda d: -d.score)
    keep: List[Detection] = []
    for d in order:
        if all(iou_matrix(d.box, k.box)[0, 0] < iou_thr for k in keep):
            keep.append(d)
    return keep


def _close_duplicate(a: Detection, b: Detection) -> bool:
    """Second-tier duplicate test for 0.50 <= IoU < 0.70. Every geometric gate must pass; IoA alone never decides."""
    iou = iou_matrix(a.box, b.box)[0, 0]
    if not 0.50 <= iou < 0.70:
        return False
    (aw, ah), (bw, bh) = a.box[2:] - a.box[:2], b.box[2:] - b.box[:2]
    sa, sb = aw * ah, bw * bh
    ioa = iou * (sa + sb) / (1 + iou) / min(sa, sb)                # intersection over the smaller box
    return bool(ioa >= 0.80 and min(sa, sb) / max(sa, sb) >= 0.60
                and abs(a.center[0] - b.center[0]) <= 0.18 * min(aw, bw)
                and abs(a.box[3] - b.box[3]) <= 0.10 * min(ah, bh))       # feet


def dedupe_cross_role(dets: Sequence[Detection], iou_thr: float = 0.7) -> List[Detection]:
    """The same physical person must not be reported as e.g. player AND referee.
    IoU >= iou_thr: highest score wins. 0.50 <= IoU < 0.70 with matching geometry: a player box is dropped only when a
    goalkeeper/referee box scores at least as high; otherwise both are kept. Ball is exempt (it is not a person)."""
    people = sorted([d for d in dets if d.role in PERSON_ROLES], key=lambda d: -d.score)
    keep: List[Detection] = []
    for d in people:
        if all(iou_matrix(d.box, k.box)[0, 0] < iou_thr for k in keep):
            keep.append(d)
    specialists = [k for k in keep if k.role != "player"]
    keep = [d for d in keep if not (d.role == "player" and any(
        k.score >= d.score and _close_duplicate(d, k) for k in specialists))]
    return keep + [d for d in dets if d.role == "ball"]


def drop_implausible(dets: Sequence[Detection], frame_shape, min_h: float = 8, max_h_frac: float = 0.95,
                     min_aspect: float = 0.15, max_aspect: float = 1.2) -> List[Detection]:
    """Remove degenerate person boxes (too small/huge, impossible width/height ratio)."""
    H, W = frame_shape[:2]
    out = []
    for d in dets:
        if d.role == "ball":
            out.append(d); continue
        w, h = d.box[2] - d.box[0], d.box[3] - d.box[1]
        if h < min_h or w <= 0 or h > max_h_frac * H:
            continue
        if not (min_aspect <= w / h <= max_aspect):
            continue
        out.append(d)
    return out


def mark_overlaps(dets: Sequence[Detection], thr: float = 0.25) -> None:
    """Flag person detections that overlap another person (appearance is unreliable there)."""
    people = [d for d in dets if d.role in PERSON_ROLES]
    if len(people) < 2:
        return
    m = iou_matrix(np.array([d.box for d in people]), np.array([d.box for d in people]))
    np.fill_diagonal(m, 0)
    for d, row in zip(people, m):
        d.overlapped = bool(row.max() > thr)


def clean(dets: Sequence[Detection], frame_shape, conf_floor: float = 0.1, nms_iou: float = 0.75) -> List[Detection]:
    dets = [d for d in dets if d.score >= conf_floor]
    out: List[Detection] = []
    for role in ALL_ROLES:
        out += nms([d for d in dets if d.role == role], nms_iou)
    out = dedupe_cross_role(out)
    out = drop_implausible(out, frame_shape)
    mark_overlaps(out)
    return out
