"""Football pitch geometry and the named landmark catalogue used for calibration.
Coordinates: metres, origin at the top-left corner of a top-down view, x along the length (0..L), y across the width (0..W).
Laws-of-the-game constants (penalty area, goal area, spot, circle) are fixed; length/width vary between stadiums.
Default 105 x 68 m is an ASSUMPTION unless the user supplies the real dimensions: every metric distance scales with it."""
from __future__ import annotations
from dataclasses import dataclass
from math import acos, degrees, sqrt
from typing import Dict, List, Tuple

PEN_DEPTH, PEN_HALF_W = 16.5, 20.16
GOAL_DEPTH, GOAL_HALF_W = 5.5, 9.16
SPOT_DIST, CIRCLE_R = 11.0, 9.15


@dataclass(frozen=True)
class PitchModel:
    length: float = 105.0
    width: float = 68.0
    dimensions_assumed: bool = True

    def __post_init__(self):
        if not (90 <= self.length <= 120 and 45 <= self.width <= 90):
            raise ValueError("pitch dimensions outside the plausible range (length 90-120 m, width 45-90 m)")

    def landmarks(self) -> Dict[str, Tuple[float, float]]:
        L, W = self.length, self.width; cy = W / 2
        lm = {"HALF_TOP": (L / 2, 0.0), "HALF_BOT": (L / 2, W), "CENTER": (L / 2, cy),
              "CC_TOP": (L / 2, cy - CIRCLE_R), "CC_BOT": (L / 2, cy + CIRCLE_R)}
        arc = sqrt(CIRCLE_R ** 2 - (PEN_DEPTH - SPOT_DIST) ** 2)
        for side in ("L", "R"):
            sx = (lambda d: d) if side == "L" else (lambda d: L - d)
            lm[f"{side}_CORNER_TOP"] = (sx(0), 0.0); lm[f"{side}_CORNER_BOT"] = (sx(0), W)
            lm[f"{side}_PA_GL_TOP"] = (sx(0), cy - PEN_HALF_W); lm[f"{side}_PA_IN_TOP"] = (sx(PEN_DEPTH), cy - PEN_HALF_W)
            lm[f"{side}_PA_IN_BOT"] = (sx(PEN_DEPTH), cy + PEN_HALF_W); lm[f"{side}_PA_GL_BOT"] = (sx(0), cy + PEN_HALF_W)
            lm[f"{side}_GA_GL_TOP"] = (sx(0), cy - GOAL_HALF_W); lm[f"{side}_GA_IN_TOP"] = (sx(GOAL_DEPTH), cy - GOAL_HALF_W)
            lm[f"{side}_GA_IN_BOT"] = (sx(GOAL_DEPTH), cy + GOAL_HALF_W); lm[f"{side}_GA_GL_BOT"] = (sx(0), cy + GOAL_HALF_W)
            lm[f"{side}_PEN_SPOT"] = (sx(SPOT_DIST), cy)
            lm[f"{side}_PARC_TOP"] = (sx(PEN_DEPTH), cy - arc); lm[f"{side}_PARC_BOT"] = (sx(PEN_DEPTH), cy + arc)
        return lm

    def drawing(self):
        """Primitives for rendering: segments [(x1,y1,x2,y2)], circles [(cx,cy,r)], arcs [(cx,cy,r,a0,a1)] (degrees)."""
        L, W = self.length, self.width; cy = W / 2
        seg = [(0, 0, L, 0), (L, 0, L, W), (L, W, 0, W), (0, W, 0, 0), (L / 2, 0, L / 2, W)]
        for side in ("L", "R"):
            sx = (lambda d: d) if side == "L" else (lambda d: L - d)
            for depth, hw in ((PEN_DEPTH, PEN_HALF_W), (GOAL_DEPTH, GOAL_HALF_W)):
                seg += [(sx(0), cy - hw, sx(depth), cy - hw), (sx(depth), cy - hw, sx(depth), cy + hw), (sx(depth), cy + hw, sx(0), cy + hw)]
        circles = [(L / 2, cy, CIRCLE_R), (L / 2, cy, 0.4), (SPOT_DIST, cy, 0.3), (L - SPOT_DIST, cy, 0.3)]
        half = degrees(acos((PEN_DEPTH - SPOT_DIST) / CIRCLE_R))
        arcs = [(SPOT_DIST, cy, CIRCLE_R, -half, half), (L - SPOT_DIST, cy, CIRCLE_R, 180 - half, 180 + half)]
        return seg, circles, arcs
