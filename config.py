"""Central configuration for MATCH ANALYSIS AI.
Developed & Owned by Mohammed Alsaeed. Copyright (c) 2026 Mohammed Alsaeed. All Rights Reserved."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
INPUT_DIR = DATA_DIR / "input_videos"
OUTPUT_DIR = DATA_DIR / "output_videos"
MATCH_DIR = DATA_DIR / "matches"
REPORT_DIR = DATA_DIR / "reports"
MODEL_DIR = BASE_DIR / "models"

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
MAX_UPLOAD_BYTES = 8 * 1024**3
MAX_DECODE_FAILURES = 30

APP_NAME = "MATCH ANALYSIS AI"
OWNER_NOTICE = "Developed & Owned by Mohammed Alsaeed"
COPYRIGHT = "Copyright © 2026 Mohammed Alsaeed. All Rights Reserved."
SUPERVISOR_NOTICE = "Supervised by Eng. Hasan Hajjar"          # supervisor role only: the sole owner and developer is Mohammed Alsaeed
IDENTITY_LINES = (APP_NAME, OWNER_NOTICE, SUPERVISOR_NOTICE, COPYRIGHT)
APP_VERSION = "0.6.0"
MAX_JSON_BYTES = 2 * 1024 * 1024

def ensure_dirs():
    for d in (INPUT_DIR, OUTPUT_DIR, MATCH_DIR, REPORT_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
