"""Command-line pre-run check:   python -m tools.prerun_check [--json] [--deep] [--data-dir DIR] [--weights PATH]
Exit code: 0 = READY or READY_WITH_LIMITS, 1 = NOT_READY (a real analysis cannot start; the interface still opens)."""
import argparse, json, sys

import config
from src.prerun_check import NOT_READY, format_text, run_checks


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="MATCH ANALYSIS AI - pre-run system check")
    ap.add_argument("--json", action="store_true", help="machine-readable output"); ap.add_argument("--deep", action="store_true", help="also load the YOLO model and read its classes (slow)")
    ap.add_argument("--data-dir", default=None); ap.add_argument("--weights", default=None, help="check a specific weights file instead of models/football_yolo.pt")
    a = ap.parse_args(argv); config.ensure_dirs()
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(errors="replace")   # a redirected Windows stdout uses the ANSI code page
    rep = run_checks(a.data_dir or config.DATA_DIR, weights=a.weights, deep=a.deep)
    print(json.dumps(rep, indent=2) if a.json else format_text(rep))
    return 1 if rep["overall"]["state"] == NOT_READY else 0


if __name__ == "__main__":
    sys.exit(main())
