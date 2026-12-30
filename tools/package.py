"""Build a clean, validated release ZIP:  python -m tools.package [output.zip]
Excludes caches / virtual envs / zips; refuses to build if any path contains suspicious characters
(e.g. literal brace-expansion directories) or required files are missing."""
import re, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXCLUDE_DIRS = {"__pycache__", ".venv", "venv", ".git", ".pytest_cache", ".mypy_cache", "node_modules"}
EXCLUDE_SUFFIX = {".pyc", ".pyo", ".zip", ".part"}
# User weights, uploads, analyses, settings and logs never belong in a source-release ZIP.
EXCLUDE_CONTENT_DIRS = {"models", "data"}
BAD_CHARS = re.compile(r'[{}\[\],*?"<>|:;]')
REQUIRED = ["README.md", "DEVLOG.md", "requirements.txt", "config.py", "src/__init__.py", "tests/__init__.py",
            "src/video_processor.py", "src/player_tracker.py", "src/team_assigner.py"]
REQUIRED_DIRS = ["src", "tests", "templates", "static/css", "static/js", "static/assets", "models",
                 "data/input_videos", "data/output_videos", "data/matches", "data/reports"]


def collect(root=ROOT):
    root = Path(root)
    files = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if not rel.parts or rel.parts[0] in EXCLUDE_CONTENT_DIRS:
            continue
        if any(part in EXCLUDE_DIRS for part in rel.parts) or p.suffix in EXCLUDE_SUFFIX:
            continue
        if BAD_CHARS.search(str(rel)):
            raise SystemExit(f"REFUSING to package: malformed path {rel!s}")
        if p.is_file():
            files.append(rel)
    return files


def build(out: Path):
    files = collect(); names = {str(f).replace("\\", "/") for f in files}
    missing = [r for r in REQUIRED if r not in names]
    missing += [d for d in REQUIRED_DIRS if not (ROOT / d).is_dir()]
    if missing:
        raise SystemExit(f"Missing required items: {missing}")
    if out.exists():
        out.unlink()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for d in REQUIRED_DIRS:
            z.writestr(f"{ROOT.name}/{d}/", b"")          # empty directories only; never ship models or user data
        for f in files:
            z.write(ROOT / f, f"{ROOT.name}/{str(f).replace(chr(92), '/')}")
    with zipfile.ZipFile(out) as z:                            # verify what was actually written
        bad = [n for n in z.namelist() if BAD_CHARS.search(n)]
        if bad or z.testzip() is not None:
            raise SystemExit(f"Archive verification failed: {bad}")
        print(f"OK: {out.name}  {len(z.namelist())} files")


if __name__ == "__main__":
    build(Path(sys.argv[1] if len(sys.argv) > 1 else ROOT.parent / f"{ROOT.name}.zip"))
