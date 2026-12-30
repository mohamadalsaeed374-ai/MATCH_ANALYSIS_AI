"""Helpers for real-browser tests (Playwright + Chromium). The app runs on a real local HTTP server (127.0.0.1 only).
Any analysis used by these tests is SYNTHETIC TEST DATA (test-only detector injected into the app factory)."""
import threading
from werkzeug.serving import make_server


class LiveServer:
    def __init__(self, app):
        self.srv = make_server("127.0.0.1", 0, app, threaded=True); self.port = self.srv.server_port
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)

    @property
    def url(self): return f"http://127.0.0.1:{self.port}"

    def __enter__(self): self.thread.start(); return self
    def __exit__(self, *a): self.srv.shutdown(); self.thread.join(timeout=5)


def launch_chromium(p):
    """Launch Playwright Chromium, falling back to an installed system Chromium when the default build is unavailable."""
    try:
        return p.chromium.launch()
    except Exception:
        import shutil
        exe = shutil.which("chromium") or shutil.which("chromium-browser") or shutil.which("google-chrome")
        if not exe:
            raise
        return p.chromium.launch(executable_path=exe, args=["--no-sandbox"])


def browser_unavailable_reason():
    """None when Chromium can be launched through Playwright, else a human-readable reason (tests then skip honestly)."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return "playwright is not installed"
    try:
        with sync_playwright() as p:
            b = launch_chromium(p); b.close()
    except Exception as e:
        return f"Chromium could not be launched: {str(e).splitlines()[0][:120]}"
    return None


class PageWatcher:
    """Collects everything that would show up in the browser console as a problem."""
    def __init__(self, page, origin, allow_status=()):
        self.console_errors, self.page_errors, self.failed, self.bad_status = [], [], [], []
        self.allow = set(allow_status); self.origin = origin
        page.on("console", lambda m: self.console_errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: self.page_errors.append(str(e)))
        page.on("requestfailed", lambda r: self.failed.append(f"{r.method} {r.url} {r.failure}"))
        page.on("response", lambda r: self.bad_status.append(f"{r.status} {r.url}") if r.url.startswith(origin) and r.status >= 400 and r.status not in self.allow else None)

    def problems(self):
        return {"console_errors": self.console_errors, "page_errors": self.page_errors, "failed_requests": self.failed, "http_errors": self.bad_status}
