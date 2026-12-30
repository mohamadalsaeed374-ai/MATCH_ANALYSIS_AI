"""Uploaded-video registry. Files are stored as <random-id>.<ext>; the user's name is kept only as display text in a sidecar JSON."""
from __future__ import annotations
import json, os, re, secrets, shutil, time
from pathlib import Path
from typing import List, Optional
import cv2
import config
from ..video_processor import probe, validate_extension, VideoError, VideoInfo

ID_RE = re.compile(r"^[0-9a-f]{16}$")
PLAYABLE_CODECS = {"avc1", "h264", "vp80", "vp90", "vp08", "vp09", "av01"}
MIMES = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime", ".webm": "video/webm", ".mkv": "video/x-matroska", ".avi": "video/x-msvideo"}


def codec_of(path) -> str:
    cap = cv2.VideoCapture(str(path))
    try:
        f = int(cap.get(cv2.CAP_PROP_FOURCC)); return "".join(chr((f >> 8 * i) & 0xFF) for i in range(4)).strip("\x00 ").lower() if f else ""
    finally: cap.release()


class VideoRegistry:
    def __init__(self, root):
        self.root = Path(root); self.root.mkdir(parents=True, exist_ok=True)
        for p in self.root.glob(".upload-*"): p.unlink(missing_ok=True)

    def new_part(self):
        vid = secrets.token_hex(8); return vid, self.root / f".upload-{vid}.part"

    def commit(self, vid: str, part: Path, ext: str, display_name: str) -> dict:
        final = self.root / f"{vid}{ext}"; os.replace(part, final)
        try:
            info = probe(final)
        except VideoError:
            final.unlink(missing_ok=True); raise
        codec = codec_of(final)
        meta = {"id": vid, "display_name": display_name, "ext": ext, "size_bytes": final.stat().st_size, "uploaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "width": info.width, "height": info.height, "fps": info.fps, "fps_known": info.fps > 0, "frame_count": info.frame_count, "duration_s": round(info.duration_s, 3),
                "codec": codec, "browser_playable_hint": ext in (".mp4", ".m4v", ".mov", ".webm") and codec in PLAYABLE_CODECS}
        (self.root / f"{vid}.json").write_text(json.dumps(meta), encoding="utf-8"); return meta

    def _check(self, vid) -> str:
        if not isinstance(vid, str) or not ID_RE.match(vid): raise KeyError(vid)
        return vid

    def get(self, vid) -> dict:
        self._check(vid); p = self.root / f"{vid}.json"
        if not p.is_file(): raise KeyError(vid)
        return json.loads(p.read_text(encoding="utf-8"))

    def path(self, vid) -> Path:
        m = self.get(vid); p = self.root / f"{vid}{m['ext']}"
        if not p.is_file(): raise KeyError(vid)
        return p

    def list(self) -> List[dict]:
        out = []
        for p in sorted(self.root.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
            if ID_RE.match(p.stem):
                try: out.append(json.loads(p.read_text(encoding="utf-8")))
                except Exception: pass
        return out

    def delete(self, vid):
        m = self.get(vid); (self.root / f"{vid}{m['ext']}").unlink(missing_ok=True); (self.root / f"{vid}.json").unlink(missing_ok=True)
