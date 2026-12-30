import re, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP = {"__pycache__", ".venv", "venv", ".git", ".pytest_cache"}
BAD = re.compile(r'[{}\[\],*?"<>|;]')


class TestProjectStructure(unittest.TestCase):
    def test_no_malformed_paths(self):
        bad = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*")
               if not any(s in SKIP for s in p.relative_to(ROOT).parts) and BAD.search(p.name)]
        self.assertEqual(bad, [], f"malformed (e.g. literal brace-expansion) paths: {bad}")

    def test_expected_folders_exist(self):
        for d in ["src", "tests", "templates", "static/css", "static/js", "static/assets", "models",
                  "data/input_videos", "data/output_videos", "data/matches", "data/reports"]:
            self.assertTrue((ROOT / d).is_dir(), d)

    def test_release_collector_never_packages_models_or_user_data(self):
        from tools.package import collect
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); (root / "src").mkdir(); (root / "src" / "app.py").write_text("x")
            for folder, name in (("models", "football_yolo.pt"), ("data/input_videos", "private.mp4"), ("data/matches", "meta.json"), ("data/logs", "app.log")):
                p = root / folder / name; p.parent.mkdir(parents=True, exist_ok=True); p.write_text("private")
            rels = {p.as_posix() for p in collect(root)}   # collect() returns paths relative to root
            self.assertIn("src/app.py", rels)
            self.assertFalse(any(r.startswith(("models/", "data/")) for r in rels), rels)

    def test_ownership_notice_in_config_and_readme(self):
        import config
        self.assertIn("Mohammed Alsaeed", config.OWNER_NOTICE); self.assertIn("2026", config.COPYRIGHT)
        self.assertIn("Developed & Owned by Mohammed Alsaeed", (ROOT / "README.md").read_text(encoding="utf-8"))

if __name__ == "__main__": unittest.main()
