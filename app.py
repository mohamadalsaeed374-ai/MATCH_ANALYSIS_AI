"""MATCH ANALYSIS AI - local launcher.   python app.py [--port 5000] [--no-browser]

Developed & Owned by Mohammed Alsaeed | Supervised by Eng. Hasan Hajjar
Copyright © 2026 Mohammed Alsaeed. All Rights Reserved.

The server binds to 127.0.0.1 ONLY (there is deliberately no option to expose it on the network): all processing stays on this computer."""
import argparse, sys, threading, webbrowser

import config
from src.logging_setup import setup_logging
from src.prerun_check import NOT_READY, format_text, run_checks
from src.web.app import create_app


def main():
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(errors="replace")   # a redirected Windows stdout uses the ANSI code page
    ap = argparse.ArgumentParser(description=config.APP_NAME); ap.add_argument("--port", type=int, default=5000); ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--data-dir", default=None, help="folder for uploads, analyses and settings (default: ./data)")
    ap.add_argument("--check", action="store_true", help="run the pre-run system check, print it and exit (exit code 1 if real analysis cannot run)")
    ap.add_argument("--deep", action="store_true", help="with --check: also load the YOLO model (slow)")
    a = ap.parse_args(); config.ensure_dirs(); data = a.data_dir or config.DATA_DIR
    if a.check:
        rep = run_checks(data, deep=a.deep, log_file=None); print(format_text(rep)); sys.exit(1 if rep["overall"]["state"] == NOT_READY else 0)
    log_file = setup_logging(__import__("pathlib").Path(data) / "logs"); app = create_app(a.data_dir); url = f"http://127.0.0.1:{a.port}/"
    print("=" * 66); [print("  " + l) for l in config.IDENTITY_LINES]; print("=" * 66)
    try:                                                               # the launcher must never die because of the check itself
        rep = run_checks(data, log_file=log_file); c = rep["counts"]
        print(f"  System check   : {rep['overall']['state']}   (PASS {c['PASS']} · WARNING {c['WARNING']} · FAIL {c['FAIL']})"); print("                   " + rep["overall"]["summary"])
        print("                   Details: open 'System Readiness' in the dashboard, or run  python app.py --check")
    except Exception as e:
        print(f"  System check   : could not run ({e.__class__.__name__}: {e})")
    print(f"  Log file       : {log_file or 'unavailable (console only)'}"); print(f"\n  Open {url}   (Ctrl+C to stop)\n")
    if not a.no_browser: threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=a.port, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
