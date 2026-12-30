"""Log files for MATCH ANALYSIS AI.  Errors go to <data dir>/logs/app.log (rotating, 3 x 1 MB) AND the console.
Idempotent: calling it again (e.g. a second app instance in a test) replaces our file handler instead of stacking handlers."""
from __future__ import annotations
import logging, logging.handlers
from pathlib import Path
from typing import Optional

LOGGER_NAME = "match_analysis_ai"
_TAG = "_mai_handler"
FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def setup_logging(log_dir: Path, level: int = logging.INFO, console: bool = True) -> Optional[Path]:
    """Returns the log file path, or None if the folder is not writable (the application must keep running without a log file)."""
    log = logging.getLogger(LOGGER_NAME); log.setLevel(level); log.propagate = False
    for h in list(log.handlers):
        if getattr(h, _TAG, False): log.removeHandler(h); h.close()
    path = None
    try:
        log_dir = Path(log_dir); log_dir.mkdir(parents=True, exist_ok=True); path = log_dir / "app.log"
        fh = logging.handlers.RotatingFileHandler(path, maxBytes=1_000_000, backupCount=3, encoding="utf-8"); fh.setFormatter(logging.Formatter(FORMAT)); setattr(fh, _TAG, True); log.addHandler(fh)
    except OSError as e:
        path = None; print(f"[warning] log file could not be opened ({e.__class__.__name__}: {e}); logging to the console only")
    if console:
        ch = logging.StreamHandler(); ch.setFormatter(logging.Formatter("%(levelname)s: %(message)s")); ch.setLevel(logging.WARNING); setattr(ch, _TAG, True); log.addHandler(ch)
    return path


def recent_problems(log_file: Optional[Path], limit: int = 5, tail_bytes: int = 200_000) -> list:
    """The last `limit` WARNING / ERROR / CRITICAL lines of the log file (empty if none or unreadable)."""
    try:
        if not log_file or not Path(log_file).is_file(): return []
        with open(log_file, "rb") as f:
            f.seek(0, 2); size = f.tell(); f.seek(max(0, size - tail_bytes)); text = f.read().decode("utf-8", "replace")
        lines = [l.strip() for l in text.splitlines() if " ERROR " in l or " WARNING " in l or " CRITICAL" in l]
        return lines[-limit:]
    except OSError:
        return []
