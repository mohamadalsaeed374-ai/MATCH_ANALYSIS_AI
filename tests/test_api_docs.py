"""Keeps docs/API.md and docs/INTEGRATION.md honest: every route is exercised with a real request, every documented error case is really
produced, and every response field the front end relies on exists. SYNTHETIC test analysis only (test-only detector)."""
import re, tempfile, unittest
from pathlib import Path
import config
from tests.api_contract import CONTRACT, resolve
from tools.generate_api_docs import build_report, write_docs

ROOT = Path(config.BASE_DIR)


class TestApiDocumentationIsVerified(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rep = build_report(); cls.tmp = Path(tempfile.mkdtemp()); cls.api = cls.tmp / "API.md"; cls.integ = cls.tmp / "INTEGRATION.md"; write_docs(cls.rep, cls.api, cls.integ)

    def test_every_route_in_the_live_url_map_is_exercised(self):
        self.assertEqual(len(self.rep["required"]), 43); self.assertEqual(self.rep["missing_routes"], [])
        bad = [r for r in self.rep["rows"] if not r["ok"]]; self.assertEqual(bad, [], bad)

    def test_every_documented_error_case_is_really_produced(self):
        bad = [e for e in self.rep["errors"] if not e["ok"]]; self.assertEqual(bad, [], bad); self.assertGreaterEqual(len(self.rep["errors"]), 20)
        for needed in ("host that is not loopback", "mutating call without the client header", "cross-origin mutating call", "file over the size limit", "corrupt video", "a second analysis while one is running"):
            self.assertIn(needed, [e["label"] for e in self.rep["errors"]])
        self.assertTrue(all(e["body"].get("error", {}).get("message") for e in self.rep["errors"]), "every error must carry a message")

    def test_job_lifecycle_states_in_verification(self):
        self.assertEqual((self.rep["cancelled_state"], self.rep["analysis_state"], self.rep["annotation_state"]), ("cancelled", "complete", "complete"))

    def test_every_frontend_contract_field_exists_in_real_responses(self):
        missing = [(c["request"], c["missing"]) for c in self.rep["contract"] if c["missing"]]; self.assertEqual(missing, [], missing)
        self.assertTrue(all(c["status"] == 200 for c in self.rep["contract"])); self.assertGreaterEqual(sum(c["checked"] for c in self.rep["contract"]), 250)

    def test_contract_covers_every_integration_point_of_the_dashboard(self):
        self.assertEqual(set(CONTRACT), {"playback", "overlay", "tactical", "calibration", "analytics", "jobs", "system", "exports"})
        text = " ".join(" ".join(notes) for _, (t, notes, reqs) in CONTRACT.items())
        for must in ("Range", "fps_used", "stride", "approximate", "em dash", "X-Original-Size".replace("X-Original-Size", "X-Frame-Original-Size"), "SYNTHETIC", "409", "attack"): self.assertIn(must, text, must)

    def test_a_missing_field_would_be_detected(self):
        with self.assertRaises(KeyError): resolve({"a": {}}, "a.b")
        with self.assertRaises(IndexError): resolve({"a": []}, "a[0]")

    def test_committed_docs_list_exactly_the_live_routes(self):
        for name, fresh in (("API.md", self.api), ("INTEGRATION.md", self.integ)):
            self.assertTrue((ROOT / "docs" / name).is_file(), f"docs/{name} is missing: run python -m tools.generate_api_docs")
        rows = lambda p: set(re.findall(r"^\| (GET|POST|PUT|DELETE) \| `([^`]+)` \|", Path(p).read_text(encoding="utf-8"), re.M))
        self.assertEqual(rows(ROOT / "docs/API.md"), rows(self.api)); self.assertEqual(len(rows(self.api)), 43)
        self.assertEqual({(m, r) for m, r in self.rep["required"]}, rows(self.api))
        self.assertNotIn("NOT EXERCISED", (ROOT / "docs/API.md").read_text(encoding="utf-8")); self.assertNotIn("UNEXPECTED", (ROOT / "docs/API.md").read_text(encoding="utf-8"))
        self.assertIn("none", (ROOT / "docs/INTEGRATION.md").read_text(encoding="utf-8"))

    def test_docs_state_that_data_is_synthetic_and_unverified_with_real_models(self):
        t = (ROOT / "docs/API.md").read_text(encoding="utf-8"); self.assertIn("SYNTHETIC", t); self.assertIn("Nothing here was verified with a real YOLO model", t)

if __name__ == "__main__": unittest.main()
