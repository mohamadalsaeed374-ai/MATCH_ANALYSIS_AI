"""Pitch-pose keypoint index -> PitchModel landmark name, with per-index reliability filtering.

The numbers in VALIDATION are copied from per_index.csv (317 validation images, pixel errors at 640).
This module only converts and filters; it does not compute a homography.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Iterable, List, Optional, Tuple

import numpy as np

N_KEYPOINTS = 32

# Model index -> PitchModel landmark name. 30 and 31 (centre-circle left/right ends) have no PitchModel entry.
# PitchModel's CENTER has no model index.
INDEX_TO_LANDMARK = dict(enumerate((
    "L_CORNER_TOP", "L_PA_GL_TOP", "L_GA_GL_TOP", "L_GA_GL_BOT", "L_PA_GL_BOT", "L_CORNER_BOT",
    "L_GA_IN_TOP", "L_GA_IN_BOT", "L_PEN_SPOT", "L_PA_IN_TOP", "L_PARC_TOP", "L_PARC_BOT", "L_PA_IN_BOT",
    "HALF_TOP", "CC_TOP", "CC_BOT", "HALF_BOT",
    "R_PA_IN_TOP", "R_PARC_TOP", "R_PARC_BOT", "R_PA_IN_BOT", "R_PEN_SPOT", "R_GA_IN_TOP", "R_GA_IN_BOT",
    "R_CORNER_TOP", "R_PA_GL_TOP", "R_GA_GL_TOP", "R_GA_GL_BOT", "R_PA_GL_BOT", "R_CORNER_BOT",
)))

# index: (n_conf_near_gt, precision, identity_rate, coverage, median_err_px, p90_err_px); None = empty in CSV
VALIDATION = {
    0: (148, 1.0, 1.0, 0.9193, 3.5255, 6.9058), 1: (128, 1.0, 1.0, 0.8767, 3.0983, 5.1945),
    2: (116, 1.0, 1.0, 0.8855, 2.1259, 4.1768), 3: (94, 0.9895, 1.0, 0.8559, 2.3614, 4.5707),
    4: (46, 1.0, 1.0, 0.6301, 4.0532, 7.8696), 5: (0, None, None, 0.0, None, None),
    6: (122, 1.0, 1.0, 0.8414, 2.4627, 3.8513), 7: (109, 1.0, 1.0, 0.9316, 2.4545, 4.8574),
    8: (125, 1.0, 1.0, 0.8562, 2.3752, 5.1642), 9: (174, 0.9886, 1.0, 0.9462, 2.7831, 6.6409),
    10: (157, 1.0, 1.0, 0.9181, 2.5536, 5.3708), 11: (131, 1.0, 1.0, 0.8792, 2.9042, 5.8158),
    12: (109, 0.9909, 1.0, 0.8943, 4.1654, 6.9431), 13: (273, 0.968, 0.9963, 0.986, 5.326, 9.8424),
    14: (282, 0.9894, 0.9965, 0.9895, 3.377, 7.3209), 15: (284, 0.9895, 0.9965, 0.9862, 3.9457, 9.0972),
    16: (156, 0.775, 0.9936, 0.8547, 10.7307, 20.4272), 17: (172, 0.9884, 0.9942, 0.9202, 3.1796, 7.8603),
    18: (155, 0.9935, 0.9935, 0.9118, 3.0796, 6.107), 19: (124, 0.984, 0.9919, 0.9124, 3.055, 7.0838),
    20: (92, 0.9479, 0.9891, 0.9231, 5.2411, 12.2594), 21: (122, 1.0, 1.0, 0.9385, 2.5642, 4.9073),
    22: (122, 0.9918, 0.9918, 0.9313, 3.1938, 5.6921), 23: (90, 1.0, 1.0, 0.9278, 2.9584, 6.2539),
    24: (140, 0.9653, 0.9929, 0.9231, 5.4741, 10.9469), 25: (122, 1.0, 0.9918, 0.8963, 3.5487, 7.5426),
    26: (102, 1.0, 0.9902, 0.8487, 2.2283, 6.2522), 27: (65, 1.0, 1.0, 0.8333, 2.8821, 7.2729),
    28: (39, 0.975, 1.0, 0.8333, 4.1465, 7.5534), 29: (0, None, None, 0.0, None, None),
    30: (249, 0.992, 1.0, 0.958, 3.6017, 8.0173), 31: (234, 0.9832, 1.0, 0.9297, 3.7877, 7.8759),
}

# Per-index acceptance rules. Values follow gates.csv (O4: >=20 and identity >=0.90; U2: precision; U4: p90).
MIN_EVIDENCE = 20
MIN_PRECISION = 0.90
MIN_IDENTITY = 0.90
MAX_P90_PX = 15.0

HARD_EXCLUDED = frozenset({5, 29, 30, 31})   # never usable
OPTIONAL_INDICES = frozenset({16})           # weak: only on explicit request

# PROVISIONAL: the CSV files do not record the evaluation confidence threshold.
DEFAULT_MIN_CONFIDENCE = 0.5
COLLAPSE_PX = 1.0                            # two different landmarks closer than this are not believable


def reliability_failures(index: int) -> List[str]:
    """Reasons why the validation statistics of this index fail the rules (empty list = passes)."""
    n, precision, identity, _, _, p90 = VALIDATION[_check_index(index)]
    out = []
    if not n >= MIN_EVIDENCE:
        out.append(f"evidence {n} < {MIN_EVIDENCE}")
    for label, value, ok in (("precision", precision, lambda v: v >= MIN_PRECISION),
                             ("identity", identity, lambda v: v >= MIN_IDENTITY),
                             ("p90_px", p90, lambda v: v <= MAX_P90_PX)):
        if value is None or not math.isfinite(value):
            out.append(f"{label} unavailable")
        elif not ok(value):
            out.append(f"{label} {value} fails the limit")
    return out


def _check_index(index) -> int:
    """Only true integers (int / numpy integer) in 0..31. 1.5, 2.0, "2" and True are rejected."""
    if isinstance(index, (bool, np.bool_)) or not isinstance(index, Integral):
        raise ValueError(f"keypoint index must be an integer, got {index!r}")
    if not 0 <= int(index) < N_KEYPOINTS:
        raise ValueError(f"keypoint index out of range 0..{N_KEYPOINTS - 1}: {index}")
    return int(index)


DEFAULT_INDICES = frozenset(i for i in range(N_KEYPOINTS)
                            if i not in HARD_EXCLUDED and i not in OPTIONAL_INDICES and not reliability_failures(i))


def landmark_name(index) -> str:
    """PitchModel name for a model index. Raises ValueError for invalid or unmapped indices.
    A name does NOT imply the index is reliable; see DEFAULT_INDICES."""
    i = _check_index(index)
    if i not in INDEX_TO_LANDMARK:
        raise ValueError(f"keypoint index {i} has no PitchModel landmark")
    return INDEX_TO_LANDMARK[i]


@dataclass
class MappingResult:
    observations: List[dict] = field(default_factory=list)            # {name, x, y, confidence}
    rejected: List[Tuple[object, str]] = field(default_factory=list)  # (index as received, reason)


def _finite(value) -> Optional[float]:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        return None
    try:
        v = float(value)
    except (OverflowError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _image_size(image_shape) -> Tuple[float, float]:
    try:
        h, w = _finite(image_shape[0]), _finite(image_shape[1])
    except (TypeError, IndexError, KeyError):
        h = w = None
    if h is None or w is None or h <= 0 or w <= 0:
        raise ValueError(f"image_shape must start with a positive height and width, got {image_shape!r}")
    return h, w


def map_keypoints(records: Iterable, image_shape, min_confidence: float = DEFAULT_MIN_CONFIDENCE,
                  include_optional: Iterable = ()) -> MappingResult:
    """records: iterable of (index, x, y, confidence), pixels of the frame described by image_shape.
    Bad records are reported in `rejected`; bad arguments raise ValueError."""
    height, width = _image_size(image_shape)
    threshold = _finite(min_confidence)
    if threshold is None or not 0.0 < threshold <= 1.0:
        raise ValueError("min_confidence must be a finite number in (0, 1]")
    optional = {_check_index(i) for i in include_optional}
    if not optional <= OPTIONAL_INDICES:
        raise ValueError(f"only {sorted(OPTIONAL_INDICES)} can be enabled, got {sorted(optional)}")
    allowed = DEFAULT_INDICES | optional

    result, parsed, seen = MappingResult(), [], {}
    for record in records:
        try:
            index, x, y, conf = record
        except (TypeError, ValueError):
            result.rejected.append((None, "malformed record"))
            continue
        try:
            i = _check_index(index)
        except ValueError:
            result.rejected.append((index, "invalid index"))
            continue
        seen[i] = seen.get(i, 0) + 1
        parsed.append((i, x, y, conf))

    valid = []
    for i, x, y, conf in parsed:
        fx, fy, fc = _finite(x), _finite(y), _finite(conf)
        if seen[i] > 1:
            reason = "duplicate index"
        elif i not in allowed:
            reason = "excluded index"
        elif fx is None or fy is None or fc is None:
            reason = "non-numeric or non-finite value"
        elif not 0.0 <= fc <= 1.0:
            reason = "confidence outside 0..1"
        elif fc < threshold:
            reason = "low confidence"
        elif fx == 0.0 and fy == 0.0:
            reason = "(0, 0) placeholder"
        elif not (0.0 <= fx <= width and 0.0 <= fy <= height):
            reason = "outside the image"
        else:
            valid.append((i, fx, fy, fc))
            continue
        result.rejected.append((i, reason))

    collapsed = set()
    for a, (i, x, y, _) in enumerate(valid):
        for j, u, v, _ in valid[a + 1:]:
            if math.hypot(x - u, y - v) < COLLAPSE_PX:
                collapsed.update((i, j))
    for i, x, y, c in valid:
        if i in collapsed:
            result.rejected.append((i, "coincides with another landmark"))
        else:
            result.observations.append({"name": INDEX_TO_LANDMARK[i], "x": x, "y": y, "confidence": c})
    return result


def map_model_output(keypoints, image_shape, **kwargs) -> MappingResult:
    """One pitch instance as an array of shape (32, 3): x, y, confidence; the row number is the model index."""
    try:
        array = np.asarray(keypoints)
    except ValueError as e:
        raise ValueError("keypoints must be a regular (32, 3) numeric array") from e
    if array.shape != (N_KEYPOINTS, 3) or array.dtype.kind not in "iuf":
        raise ValueError(f"keypoints must be a numeric array of shape ({N_KEYPOINTS}, 3), got {array.shape} {array.dtype}")
    return map_keypoints(((i, *row) for i, row in enumerate(array)), image_shape, **kwargs)
