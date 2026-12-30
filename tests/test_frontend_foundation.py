"""Static + unit verification of the frontend foundation (no browser needed; Node.js is used where available)."""
import glob, json, os, re, shutil, subprocess, unittest
from html.parser import HTMLParser
from pathlib import Path

import config
from src.metric_types import KINDS as PY_KINDS
from src.overlay_renderer import TEAM_BGR, GK_BGR, REF_BGR, BALL_BGR, OUTLINE

ROOT = Path(config.BASE_DIR); JS = ROOT / "static/js"; NODE = shutil.which("node")
INDEX = (ROOT / "templates/index.html").read_text(encoding="utf-8")
JS_FILES = sorted(p for p in JS.rglob("*.js")); CSS_FILES = sorted((ROOT / "static/css").glob("*.css"))
rgb_hex = lambda bgr: "#%02x%02x%02x" % (bgr[2], bgr[1], bgr[0])


def node_json(code):
    r = subprocess.run([NODE, "--input-type=module", "-e", code], capture_output=True, encoding="utf-8", cwd=ROOT, timeout=60)
    assert r.returncode == 0, r.stderr; return json.loads(r.stdout)


class Nav(HTMLParser):
    def __init__(self): super().__init__(); self.items, self.text, self._a, self._label = [], [], None, False; self.in_identity = False; self.identity = []; self._id_depth = 0
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "a" and "nav-item" in (a.get("class") or ""): self._a = {**a, "label": ""}
        if tag == "span" and "nav-label" in (a.get("class") or "") and self._a is not None: self._label = True
        if tag == "section" and a.get("class") == "identity": self.in_identity = True
    def handle_endtag(self, tag):
        if tag == "a" and self._a is not None: self.items.append(self._a); self._a = None
        if tag == "span": self._label = False
        if tag == "section": self.in_identity = False
    def handle_data(self, d):
        if self._label and self._a is not None: self._a["label"] += d
        if self.in_identity and d.strip(): self.identity.append(d.strip())


class TestStructure(unittest.TestCase):
    def test_expected_files_exist(self):
        for f in ["templates/index.html", "static/assets/logo.svg", "static/css/tokens.css", "static/css/layout.css", "static/css/components.css", "static/css/views.css", "static/js/package.json", "static/js/main.js",
                  *[f"static/js/core/{n}.js" for n in "routes dom icons kinds colors format api store router charts".split()], *[f"static/js/components/{n}.js" for n in "states metric toast panel banners".split()],
                  *[f"static/js/views/{n}.js" for n in "overview about notice video tactical heatmaps possession passing players reports settings".split()], "docs/FRONTEND.md", "tests/js/format.test.mjs"]:
            self.assertTrue((ROOT / f).is_file(), f"missing {f}")

    def test_every_asset_linked_by_index_exists_and_scripts_are_modules(self):
        for a in re.findall(r'(?:href|src)="(/static/[^"]+)"', INDEX): self.assertTrue((ROOT / a.lstrip("/")).is_file(), a)
        self.assertEqual(re.findall(r'<script[^>]*>', INDEX), ['<script type="module" src="/static/js/main.js">'])

    def test_imports_resolve_and_every_route_module_exists(self):
        for f in JS_FILES:
            for m in re.finditer(r"from\s*['\"](\.{1,2}/[^'\"]+)['\"]", f.read_text(encoding="utf-8")): self.assertTrue(os.path.isfile(os.path.normpath(f.parent / m.group(1))), f"{f.name}: {m.group(1)}")
        for m in re.finditer(r"module: '([^']+)'", (JS / "core/routes.js").read_text(encoding="utf-8")): self.assertTrue((JS / m.group(1)).is_file(), m.group(1))

    @unittest.skipUnless(NODE, "node is not installed")
    def test_every_js_file_parses(self):
        for f in JS_FILES:
            r = subprocess.run([NODE, "--check", str(f)], capture_output=True, text=True); self.assertEqual(r.returncode, 0, f"{f}: {r.stderr[:300]}")

    def test_css_balanced_and_every_variable_is_defined(self):
        tokens = (ROOT / "static/css/tokens.css").read_text(encoding="utf-8"); defined = set(re.findall(r"(--[a-z0-9-]+)\s*:", tokens)); used = set()
        for f in CSS_FILES:
            t = re.sub(r"/\*.*?\*/", "", f.read_text(encoding="utf-8"), flags=re.S); self.assertEqual(t.count("{"), t.count("}"), f.name); used |= set(re.findall(r"var\((--[a-z0-9-]+)", t))
            defined |= set(re.findall(r"(--[a-z0-9-]+)\s*:", t))
        self.assertEqual(sorted(used - defined), [], "CSS uses undefined design tokens")

    def test_no_missing_requested_design_tokens(self):
        t = (ROOT / "static/css/tokens.css").read_text(encoding="utf-8")
        for v in ("--bg-0", "--blue", "--cyan", "--purple", "--k-measured", "--k-estimated", "--k-low", "--k-unavailable", "--team1", "--team2", "--gk", "--ref", "--ball", "--grad-accent", "--sidebar-w"): self.assertIn(v + ":", t)


class TestIdentityAndNavigation(unittest.TestCase):
    def test_exact_official_identity_in_the_sidebar_html(self):
        p = Nav(); p.feed(INDEX)
        self.assertEqual(p.identity, ["MATCH ANALYSIS AI", "Developed & Owned by Mohammed Alsaeed", "Supervised by Eng. Hasan Hajjar", "Copyright © 2026 Mohammed Alsaeed. All Rights Reserved."])
        self.assertEqual(config.IDENTITY_LINES, tuple(p.identity)); self.assertIn("<title>MATCH ANALYSIS AI</title>", INDEX)

    def test_supervisor_is_never_described_as_owner_or_partner(self):
        bad = re.compile(r"co-?owner|co-?developer|co-?founder|partner|joint(ly)? (owned|developed)", re.I)
        for f in [ROOT / "templates/index.html", *JS_FILES, ROOT / "README.md"]:
            self.assertIsNone(bad.search(f.read_text(encoding="utf-8")), f.name)
        about = (JS / "views/about.js").read_text(encoding="utf-8")
        for s in ("Developed & Owned by Mohammed Alsaeed", "Supervised by Eng. Hasan Hajjar", "Copyright © 2026 Mohammed Alsaeed. All Rights Reserved.", "Project Supervisor", "Project Owner & Developer"): self.assertIn(s, about)

    @unittest.skipUnless(NODE, "node is not installed")
    def test_sidebar_lists_exactly_the_routes_in_order_with_accessible_names(self):
        routes = node_json(f"import {{ROUTES}} from '{(JS / 'core/routes.js').as_uri()}'; console.log(JSON.stringify(ROUTES.map(r => [r.id, r.title, r.icon])));"); p = Nav(); p.feed(INDEX)
        self.assertEqual(len(p.items), 13); self.assertEqual([i["data-route"] for i in p.items], [r[0] for r in routes])
        for item, (rid, title, ic) in zip(p.items, routes):
            self.assertEqual(item["href"], f"#/{rid}"); self.assertEqual(item["label"], title); self.assertEqual(item.get("aria-label"), title); self.assertEqual(item.get("title"), title)

    @unittest.skipUnless(NODE, "node is not installed")
    def test_every_icon_used_in_the_html_exists(self):
        icons = set(node_json(f"import {{ICONS}} from '{(JS / 'core/icons.js').as_uri()}'; console.log(JSON.stringify(Object.keys(ICONS)));"))
        self.assertEqual(sorted(set(re.findall(r'data-icon="([a-z]+)"', INDEX)) - icons), [])

    def test_sections_only_cite_endpoints_that_exist_in_the_verified_api_reference(self):
        """Every endpoint a section says it will use must match a route in docs/API.md. Exact match; `*` is a wildcard for one path segment's characters;
        a trailing ellipsis means 'this route and its sub-routes'."""
        doc = (ROOT / "docs/API.md").read_text(encoding="utf-8"); rules = [re.sub(r"<[^>]+>", "<>", r) for _, r in re.findall(r"^\| (GET|POST|PUT|DELETE) \| `([^`]+)` \|", doc, re.M)]
        self.assertGreater(len(rules), 30); cited = [m[1] for m in re.findall(r"'((?:GET|POST|PUT|DELETE)[A-Z/]*\s+(/api/[^' ]+?))(?: \([^)]*\))?'", (JS / "core/routes.js").read_text(encoding="utf-8"))]
        self.assertGreater(len(cited), 15)
        for path in cited:
            norm = re.sub(r"<[^>]+>", "<>", path)
            if norm.endswith("\u2026"): ok = any(r.startswith(norm[:-1]) for r in rules)
            elif "*" in norm: rx = re.compile("^" + re.escape(norm).replace(r"\*", "[^/]*") + "$"); matches = [r for r in rules if rx.match(r)]; ok = len(matches) >= 2      # a glob must stand for several real routes
            else: ok = norm in rules
            self.assertTrue(ok, f"a section cites an endpoint that is not in docs/API.md: {path}")
        self.assertIn("/api/matches/<id>/export/*.csv", cited)                                                                  # the glob case is really exercised

    def test_the_endpoint_matcher_rejects_made_up_routes(self):
        rules = ["/api/matches/<>/stats", "/api/matches/<>/export/players.csv", "/api/matches/<>/export/passes.csv"]
        norm = lambda p: re.sub(r"<[^>]+>", "<>", p)
        self.assertNotIn(norm("/api/matches/<id>/telepathy"), rules); rx = re.compile("^" + re.escape(norm("/api/matches/<id>/export/*.csv")).replace(r"\*", "[^/]*") + "$")
        self.assertEqual(len([r for r in rules if rx.match(r)]), 2); self.assertFalse(re.compile("^" + re.escape("/api/matches/<>/nope/*.csv").replace(r"\*", "[^/]*") + "$").match(rules[1]))


class TestSecurityAndOffline(unittest.TestCase):
    def test_no_external_resources_anywhere(self):
        for f in [ROOT / "templates/index.html", *CSS_FILES, *JS_FILES, ROOT / "static/assets/logo.svg"]:
            t = f.read_text(encoding="utf-8"); urls = [u for u in re.findall(r"(?:https?:)?//[A-Za-z0-9.-]+\.[a-z]{2,}[^\s'\")]*", t) if "w3.org/2000/svg" not in u and "w3.org/1999/xlink" not in u]
            self.assertEqual(urls, [], f"{f.name} references an external URL (the application must work offline): {urls}")
            self.assertNotRegex(t, r"@import\s+url\(\s*['\"]?https?:"); self.assertNotIn("fonts.googleapis", t)

    def test_no_inline_script_handlers_or_javascript_urls(self):
        self.assertNotRegex(INDEX, r"<script(?![^>]*\bsrc=)"); self.assertNotRegex(INDEX, r"\son[a-z]+\s*="); self.assertNotIn("javascript:", INDEX.lower()); self.assertNotIn("<style", INDEX.lower())

    SINKS = ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function", "setTimeout('", 'setTimeout("', "srcdoc")

    @staticmethod
    def code_only(text):
        """JavaScript with comments removed (a comment that mentions a sink is not a sink). `://` inside strings/URLs is preserved."""
        text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        return re.sub(r"(^|[\s;{}(,])//[^\n]*", r"\1", text)

    def test_no_unsafe_dom_sinks_in_any_script(self):
        for f in JS_FILES:
            t = self.code_only(f.read_text(encoding="utf-8"))
            for sink in self.SINKS: self.assertNotIn(sink, t, f"{f.name} uses {sink}: data must only reach the DOM as text nodes")

    def test_the_sink_scanner_still_catches_real_use_and_ignores_comments(self):
        bad = ["el.innerHTML = data;", "x.outerHTML='<b>'", "el.insertAdjacentHTML('beforeend', s)", "document.write(s)", "eval(code)", "new Function('return 1')", "setTimeout('alert(1)', 1)", "f.srcdoc = h"]
        for snippet in bad: self.assertTrue(any(k in self.code_only(snippet) for k in self.SINKS), snippet)
        for ok in ["// never use innerHTML here", "/* innerHTML is forbidden */ const a = 1;", "const u = 'http://www.w3.org/2000/svg'; // eval( would be bad", "  // document.write"]:
            self.assertFalse(any(k in self.code_only(ok) for k in self.SINKS), ok)
        self.assertIn("http://www.w3.org/2000/svg", self.code_only("const u = 'http://www.w3.org/2000/svg';"))                # URLs are not mistaken for comments

    def test_server_serves_the_dashboard_with_security_headers_and_correct_types(self):
        import tempfile; from src.web.app import create_app
        c = create_app(tempfile.mkdtemp()).test_client(); r = c.get("/")
        self.assertEqual((r.status_code, r.mimetype), (200, "text/html")); self.assertIn("Developed &amp; Owned by Mohammed Alsaeed", r.get_data(as_text=True))
        self.assertIn("script-src 'self'", r.headers["Content-Security-Policy"]); self.assertEqual(r.headers["Cache-Control"], "no-cache")
        for url, mime in (("/static/js/main.js", "text/javascript"), ("/static/css/views.css", "text/css"), ("/static/assets/logo.svg", "image/svg+xml")):
            g = c.get(url); self.assertEqual((g.status_code, g.mimetype), (200, mime), url); self.assertEqual(g.headers["Cache-Control"], "no-cache")
        for f in JS_FILES: self.assertEqual(c.get("/static/js/" + f.relative_to(JS).as_posix()).status_code, 200, f.name)
        self.assertEqual(c.get("/static/js/../../config.py").status_code, 404)


class TestParityWithTheBackend(unittest.TestCase):
    def colors_js(self): return dict(re.findall(r"(\w+):\s*'(#[0-9a-f]{6})'", (JS / "core/colors.js").read_text(encoding="utf-8")))

    def test_overlay_colours_are_identical_to_the_python_renderer(self):
        js = self.colors_js(); py = {"TEAM_1": TEAM_BGR["TEAM_1"], "TEAM_2": TEAM_BGR["TEAM_2"], "UNKNOWN": TEAM_BGR["UNKNOWN"], "GOALKEEPER": GK_BGR, "REFEREE": REF_BGR, "BALL": BALL_BGR, "OUTLINE": OUTLINE}
        self.assertEqual(js, {k: rgb_hex(v) for k, v in py.items()})
        css = (ROOT / "static/css/tokens.css").read_text(encoding="utf-8")
        for var, key in (("--team1", "TEAM_1"), ("--team2", "TEAM_2"), ("--team-unknown", "UNKNOWN"), ("--gk", "GOALKEEPER"), ("--ref", "REFEREE"), ("--ball", "BALL"), ("--outline", "OUTLINE")):
            self.assertRegex(css, rf"{var}:\s*{js[key]}")

    def test_metric_kind_vocabulary_matches_the_backend(self):
        t = (JS / "core/kinds.js").read_text(encoding="utf-8"); self.assertEqual(re.search(r"KINDS = \[([^\]]+)\]", t).group(1).replace("'", "").replace(" ", "").split(","), list(PY_KINDS))
        css = (ROOT / "static/css/components.css").read_text(encoding="utf-8")
        for k in PY_KINDS: self.assertIn(f".badge.{k}", css)

    def test_the_em_dash_is_the_only_unavailable_marker_and_no_zero_fallbacks_exist(self):
        t = (JS / "core/format.js").read_text(encoding="utf-8"); self.assertIn("export const DASH = '\u2014'", t)
        for f in (JS / "core/format.js", JS / "components/metric.js"):                       # the metric rendering path must never default a missing value to 0
            self.assertIsNone(re.search(r"(\|\||\?\?)\s*0(?![.\d])", self.code_only_text(f)), f"{f.name} defaults to 0")

    @staticmethod
    def code_only_text(path): return TestSecurityAndOffline.code_only(path.read_text(encoding="utf-8"))


@unittest.skipUnless(NODE, "node is not installed")
class TestNodeUnitTests(unittest.TestCase):
    def test_javascript_unit_tests_pass(self):
        files = sorted(Path(p).relative_to(ROOT).as_posix() for p in glob.glob(str(ROOT / "tests/js/*.test.mjs"))); self.assertGreaterEqual(len(files), 5)
        r = subprocess.run([NODE, "--test", "--test-reporter=tap", *files], capture_output=True, encoding="utf-8", cwd=ROOT, timeout=180)
        n = {k: int(v) for k, v in re.findall(r"^# (tests|pass|fail|skipped) (\d+)", r.stdout, re.M)}; self.assertEqual(r.returncode, 0, r.stdout[-2500:])
        self.assertEqual(n["fail"], 0); self.assertEqual(n["skipped"], 0); self.assertGreaterEqual(n["pass"], 40)

    def test_every_view_exports_a_mount_function_and_every_module_imports_without_a_dom(self):
        out = node_json(f"""const r = {{}}; for (const p of ['views/overview','views/about','views/notice','views/video','views/tactical','views/heatmaps','views/possession','views/passing','views/players','views/reports','views/settings','components/states','components/metric','components/toast','components/panel','components/banners','core/router','core/store','core/api','core/charts']) {{
          const m = await import('{JS.as_uri()}/' + p + '.js'); r[p] = Object.keys(m).sort(); if (p.startsWith('views/')) r[p + ':mount'] = typeof m.default.mount; }} console.log(JSON.stringify(r));""")
        for v in ("overview", "about", "notice", "video", "tactical", "heatmaps", "possession", "passing", "players", "reports", "settings"): self.assertEqual(out[f"views/{v}:mount"], "function")
        self.assertIn("kindBadge", out["components/metric"]); self.assertIn("errorState", out["components/states"]); self.assertIn("createRouter", out["core/router"])

if __name__ == "__main__": unittest.main()
