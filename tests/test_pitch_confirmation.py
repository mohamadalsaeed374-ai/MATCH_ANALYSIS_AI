"""Global "pitch size confirmed" versus the value stored in a manual calibration profile."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.web.app import create_app
from tests.test_manual_calibration_api import Client, landmarks, synth_factory


class PitchConfirmation(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, self.dir, True)
        app = create_app(self.dir, detector_factory=synth_factory())
        self.c, self.mai = Client(app), app.extensions["mai"]
        self.vid = self.c.upload().get_json()["id"]
        self.path = self.dir / "manual_calibrations" / f"{self.vid}.json"

    # helpers
    def settings(self, confirmed=True, length=105.0, width=68.0):
        r = self.c.put("/api/settings", json={"pitch_length": length, "pitch_width": width, "pitch_dimensions_confirmed": confirmed})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))

    def body(self, **kw):
        return {"pitch_length": 105.0, "pitch_width": 68.0, "stride": 1, "anchors": [{"frame": 0, "landmarks": landmarks()}], **kw}

    def put(self, **kw):
        return self.c.put(f"/api/videos/{self.vid}/calibration", json=self.body(**kw))

    def legacy(self, confirmed=False):
        """A profile exactly as the previous version wrote it (no explicit-choice field)."""
        self.settings(False); self.assertEqual(self.put(pitch_dimensions_confirmed=confirmed).status_code, 200)
        self.assertNotIn("pitch_confirmation_explicit", json.loads(self.path.read_text()))
        return self.path.read_bytes()

    def profile(self):
        return self.c.get(f"/api/videos/{self.vid}/calibration").get_json()

    def options(self, request=None):
        """The AnalysisOptions that POST /api/analyze would run with (no video is analysed)."""
        class Job:
            def to_dict(self):
                return {}
        with mock.patch.object(self.mai.jobs, "start_analysis", return_value=Job()) as start:
            r = self.c.post("/api/analyze", json={"video_id": self.vid, "options": request or {}})
        self.assertEqual(r.status_code, 202, r.get_data(as_text=True))
        return start.call_args[0][1]

    # tests
    def test_confirmed_global_setting_reaches_analysis_for_the_same_size_without_rewriting_the_file(self):
        before = self.legacy(); self.settings(True)
        self.assertIs(self.profile()["pitch_dimensions_confirmed"], True)
        o = self.options()
        self.assertIs(o.pitch_dimensions_confirmed, True)
        self.assertEqual([a["frame"] for a in o.anchors], [0])
        self.assertEqual(o.anchors[0]["landmarks"], json.loads(before)["anchors"][0]["landmarks"])
        self.assertEqual(self.path.read_bytes(), before)

    def test_confirmation_is_not_applied_to_a_different_size(self):
        self.legacy()
        for length, width in ((100.0, 68.0), (105.0, 70.0)):
            self.settings(True, length, width)
            o = self.options()
            self.assertIs(o.pitch_dimensions_confirmed, False)
            self.assertEqual((o.pitch_length, o.pitch_width), (105.0, 68.0))

    def test_unconfirmed_setting_changes_nothing_and_legacy_true_stays_true(self):
        self.legacy(False); self.settings(False)
        self.assertIs(self.options().pitch_dimensions_confirmed, False)
        self.legacy(True); self.settings(False)
        self.assertIs(self.options().pitch_dimensions_confirmed, True)

    def test_explicit_untick_is_respected_and_survives_an_older_client(self):
        self.settings(True)
        r = self.put(pitch_dimensions_confirmed=False, pitch_confirmation_explicit=True)
        self.assertEqual(r.status_code, 200); self.assertIs(r.get_json()["pitch_dimensions_confirmed"], False)
        self.assertIs(self.options().pitch_dimensions_confirmed, False)
        self.assertEqual(self.put(pitch_dimensions_confirmed=False).status_code, 200)       # client without the field
        self.assertIs(self.options().pitch_dimensions_confirmed, False)
        self.assertEqual(self.put().status_code, 200)                                       # ...or without either field
        self.assertIs(self.options().pitch_dimensions_confirmed, False)

    def test_explicit_analysis_option_wins(self):
        self.legacy(); self.settings(True)
        self.assertIs(self.options({"pitch_dimensions_confirmed": False}).pitch_dimensions_confirmed, False)
        self.settings(False)
        self.assertIs(self.options({"pitch_dimensions_confirmed": True}).pitch_dimensions_confirmed, True)

    def test_save_without_the_value_does_not_confirm_another_size(self):
        self.settings(True, 100.0, 64.0)
        self.assertIs(self.put().get_json()["pitch_dimensions_confirmed"], False)

    def test_request_with_another_size_does_not_inherit_a_confirmation(self):
        self.settings(True)                                                   # no saved profile: 105x68 confirmed
        o = self.options({"pitch_length": 100.0})
        self.assertEqual((o.pitch_length, o.pitch_dimensions_confirmed), (100.0, False))
        self.assertIs(self.options({"pitch_width": 70.0}).pitch_dimensions_confirmed, False)
        self.assertIs(self.options({"pitch_length": 105.0}).pitch_dimensions_confirmed, True)
        self.assertIs(self.options({"pitch_length": 100.0, "pitch_dimensions_confirmed": True}).pitch_dimensions_confirmed, True)
        self.legacy(True); self.settings(False)                               # saved profile confirmed for 105x68
        self.assertIs(self.options().pitch_dimensions_confirmed, True)
        self.assertIs(self.options({"pitch_length": 100.0}).pitch_dimensions_confirmed, False)
        self.settings(True, 100.0, 68.0)                                      # the requested size is the confirmed one
        self.assertIs(self.options({"pitch_length": 100.0}).pitch_dimensions_confirmed, True)

    def test_explicit_untick_survives_later_settings_changes_even_without_anchors(self):
        self.settings(True)
        self.assertEqual(self.put(pitch_dimensions_confirmed=False, pitch_confirmation_explicit=True).status_code, 200)
        for change in ((False,), (True, 100.0, 64.0), (True,)):
            self.settings(*change)
            self.assertIs(self.profile()["pitch_dimensions_confirmed"], False)
            self.assertIs(self.options().pitch_dimensions_confirmed, False)
        self.assertEqual(self.put(anchors=[], pitch_dimensions_confirmed=False, pitch_confirmation_explicit=True).status_code, 200)
        before = self.path.read_bytes(); self.settings(True)
        self.assertIs(self.options().pitch_dimensions_confirmed, False)
        self.assertIs(self.options({"anchors": [{"frame": 0, "landmarks": landmarks()}]}).pitch_dimensions_confirmed, False)
        self.assertIs(self.options({"pitch_dimensions_confirmed": True}).pitch_dimensions_confirmed, True)
        self.assertEqual(self.path.read_bytes(), before)

    def test_explicit_field_must_be_boolean_and_rejection_keeps_the_file(self):
        before = self.legacy()
        self.assertEqual(self.put(pitch_confirmation_explicit="yes").status_code, 400)
        self.assertEqual(self.path.read_bytes(), before)

    def test_real_job_no_longer_reports_an_assumed_pitch(self):
        self.legacy(); self.settings(True)
        r = self.c.post("/api/analyze", json={"video_id": self.vid, "options": {}})
        job = self.mai.jobs.wait(r.get_json()["id"], 120)
        self.assertEqual(job.state, "complete", job.to_dict())
        meta = self.c.get(f"/api/matches/{job.match_id}").get_json()["meta"]
        self.assertIs(meta["options"]["pitch_dimensions_confirmed"], True)
        self.assertFalse([w for w in meta["warnings"] if "pitch size assumed" in w])


if __name__ == "__main__":
    unittest.main()
