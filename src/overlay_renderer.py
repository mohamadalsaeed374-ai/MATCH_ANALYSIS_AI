"""Draws the tracking overlay onto frames (thin corner brackets, small ID badges, team colours) and renders an annotated MP4.
NOTE: OpenCV writes the 'mp4v' codec, which browsers cannot play: the annotated MP4 is a DOWNLOAD. The dashboard plays the original
video and draws the same overlay on a canvas in sync."""
from __future__ import annotations
import os
from pathlib import Path
from typing import Callable, Optional
import cv2

from .video_processor import CancelToken, iter_frames, probe

TEAM_BGR = {"TEAM_1": (70, 35, 150), "TEAM_2": (240, 240, 240), "UNKNOWN": (165, 165, 165)}
GK_BGR, REF_BGR, BALL_BGR, OUTLINE = (90, 200, 100), (255, 220, 40), (60, 220, 255), (20, 20, 20)


def _color(p):
    return REF_BGR if p["role"] == "referee" else GK_BGR if p["role"] == "goalkeeper" else TEAM_BGR.get(p["team"], TEAM_BGR["UNKNOWN"])


def bracket_thickness(frame_width: int) -> int:
    """cv2 `thickness` argument for the coloured bracket arms: never below 2 (colour survives video compression), growing with resolution.
    NOTE: this is OpenCV's parameter, not the pixel width: see bracket_width_px."""
    return max(2, round(frame_width / 960))


def bracket_width_px(frame_width: int) -> int:
    """Pixel width OpenCV actually renders for that thickness with LINE_8 (1->1, 2->3, 3->5, 4->5, 5->7, 6->7)."""
    t = bracket_thickness(frame_width); return 1 if t == 1 else 2 * -(-t // 2) + 1


def draw_overlay(frame, rec: dict, show_ids=True, show_ball=True, show_referees=True):
    for p in rec["people"]:
        if p["role"] == "referee" and not show_referees: continue
        x1, y1, x2, y2 = (int(round(v)) for v in p["box"]); c = _color(p); L = max(4, int(0.22 * min(x2 - x1, y2 - y1)))
        # Brackets are axis-aligned, so anti-aliasing buys nothing and costs colour fidelity (a 1 px AA line was smeared over 3 rows and blended with the
        # dark under-stroke: burgundy rendered ~8% too dark, the white team came out light grey), so LINE_8 puts the EXACT colour on the pixels.
        # The coloured arm is drawn with cv2 thickness >= 2, which OpenCV renders 3 px wide (thickness 1,2,3,4,5,6 -> 1,3,5,5,7,7 px). Measured through
        # the mp4v encode used for the annotated video, 4:2:0 chroma subsampling washes a 1 px saturated line out (colour off by 24-38 levels, green
        # reading as grey) while the 3 px line survives almost exactly (off by 0-2).
        tc = bracket_thickness(frame.shape[1])
        for col, th in ((OUTLINE, tc + 2), (c, tc)):                 # dark under-stroke keeps brackets readable on bright and dark footage
            for (ax, ay, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
                cv2.line(frame, (ax, ay), (ax + dx * L, ay), col, th, cv2.LINE_8); cv2.line(frame, (ax, ay), (ax, ay + dy * L), col, th, cv2.LINE_8)
        if show_ids:
            t = f"{p['id']}" + ("?" if p["ambiguous"] else ""); (tw, th_), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            bx, by = x1, max(0, y1 - th_ - 6); cv2.rectangle(frame, (bx, by), (bx + tw + 6, by + th_ + 4), OUTLINE, -1)
            cv2.rectangle(frame, (bx, by), (bx + tw + 6, by + th_ + 4), c, 1); cv2.putText(frame, t, (bx + 3, by + th_ + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    b = rec.get("ball")
    if show_ball and b:
        c = (int(b["xy"][0]), int(b["xy"][1])); cv2.circle(frame, c, 6, OUTLINE, 2, cv2.LINE_AA); cv2.circle(frame, c, 5, BALL_BGR, -1 if b["status"] == "detected" else 1, cv2.LINE_AA)
    return frame


def render_annotated_video(video_path, store, match_id: str, out_path, token: Optional[CancelToken] = None,
                           progress: Optional[Callable[[int, Optional[int]], None]] = None) -> Path:
    info = probe(video_path); meta = store.get_meta(match_id); stride = meta["stride"]; out_path = Path(out_path); tmp = out_path.with_suffix(".part.mp4")
    wr = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), info.fps or meta["video"].get("fps_used") or 25.0, (info.width, info.height))
    if not wr.isOpened(): raise RuntimeError("could not open the video writer")
    recs, ri, nxt, cur = [], 0, 0, None
    try:
        for idx, frame in iter_frames(video_path, 1, token):
            while True:
                if ri >= len(recs):
                    recs = store.read_frames(match_id, nxt, None, 1, limit=400); ri = 0
                    if not recs: break
                    nxt = recs[-1]["f"] + 1
                if recs[ri]["f"] <= idx: cur = recs[ri]; ri += 1
                else: break
            if cur is not None and idx - cur["f"] < stride: draw_overlay(frame, cur)      # never hold a stale overlay beyond one stride
            wr.write(frame)
            if progress: progress(idx + 1, info.frame_count or None)
    finally:
        wr.release()
    if token is not None and token.cancelled:
        tmp.unlink(missing_ok=True); raise RuntimeError("cancelled")
    os.replace(tmp, out_path); return out_path
