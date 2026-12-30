"""Manual calibration persistence, coordinate contract, stride safety and analysis integration.
Uses a TEST-ONLY detector where analysis is run; results are marked SYNTHETIC TEST DATA by the application."""
from __future__ import annotations
import json, shutil, tempfile, unittest
from pathlib import Path

from src.web.app import create_app
from tests.test_pipeline_integration import Rig, landmarks
from tests.test_web_api import Client, synth_factory


class TestManualCalibrationWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rig = Rig(1)

    @classmethod
    def tearDownClass(cls):
        cls.rig.close()

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.app = create_app(self.dir, detector_factory=synth_factory())
        self.c = Client(self.app)
        self.mai = self.app.extensions["mai"]
        self.vid = self.c.upload().get_json()["id"]

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def good_profile(self, frame=0):
        return {
            "pitch_length": 105.0,
            "pitch_width": 68.0,
            "pitch_dimensions_confirmed": True,
            "stride": 1,
            "anchors": [{"frame": frame, "landmarks": landmarks()}],
        }

    def put_profile(self, payload):
        return self.c.put(f"/api/videos/{self.vid}/calibration", json=payload)

    def run_job(self, options):
        r = self.c.post("/api/analyze", json={"video_id": self.vid, "options": options})
        self.assertEqual(r.status_code, 202, r.get_data(as_text=True))
        job = self.mai.jobs.wait(r.get_json()["id"], 120)
        self.assertEqual(job.state, "complete", job.to_dict())
        return job.match_id

    def test_saved_profile_roundtrips_reloads_and_is_used_by_default_analysis(self):
        before = self.c.get(f"/api/videos/{self.vid}/calibration")
        self.assertEqual(before.status_code, 200, before.get_data(as_text=True))
        self.assertEqual(before.get_json()["anchors"], [])
        self.assertEqual(before.get_json()["coordinate_space"], "original_video")

        r = self.put_profile(self.good_profile())
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        saved = r.get_json()
        self.assertEqual(len(saved["anchors"]), 1)
        self.assertEqual(saved["checks"][0]["status"], "calibrated")
        self.assertTrue(saved["checks"][0]["allows_metric"])

        # Survives an application restart over the same data directory.
        self.new_app = create_app(self.dir, detector_factory=synth_factory())
        c2 = Client(self.new_app)
        again = c2.get(f"/api/videos/{self.vid}/calibration")
        self.assertEqual(again.status_code, 200)
        self.assertEqual(again.get_json()["anchors"], saved["anchors"])
        self.assertEqual(again.get_json()["pitch_dimensions_confirmed"], True)

        # Omitting options.anchors uses the saved calibration for this video.
        r = self.c.post("/api/analyze", json={"video_id": self.vid, "options": {}})
        self.assertEqual(r.status_code, 202)
        job = self.mai.jobs.wait(r.get_json()["id"], 120)
        self.assertEqual(job.state, "complete", job.to_dict())
        meta = self.c.get(f"/api/matches/{job.match_id}").get_json()["meta"]
        self.assertEqual(len(meta["calibration_log"]), 1)
        self.assertTrue(meta["calibration_log"][0]["adopted"])
        st = self.c.get(f"/api/matches/{job.match_id}/stats").get_json()
        self.assertEqual(st["calibration"]["calibrated_fraction"], 1.0)

        # Explicit empty anchors opts out; a failed job never overwrites the saved profile.
        r = self.c.post("/api/analyze", json={"video_id": self.vid, "options": {"anchors": []}})
        job2 = self.mai.jobs.wait(r.get_json()["id"], 120)
        meta2 = self.c.get(f"/api/matches/{job2.match_id}").get_json()["meta"]
        self.assertEqual(meta2["calibration_log"], [])
        still = self.c.get(f"/api/videos/{self.vid}/calibration").get_json()
        self.assertEqual(still["anchors"], saved["anchors"])

    def test_invalid_save_is_rejected_atomically_and_keeps_previous_profile(self):
        self.assertEqual(self.put_profile(self.good_profile()).status_code, 200)
        good_bytes = (self.dir / "manual_calibrations" / f"{self.vid}.json").read_bytes()

        bad_cases = []
        p = self.good_profile(); p["anchors"][0]["landmarks"] = p["anchors"][0]["landmarks"][:3]; bad_cases.append(p)
        p = self.good_profile(); p["anchors"].append({"frame": 0, "landmarks": landmarks()}); bad_cases.append(p)
        p = self.good_profile(); p["anchors"][0]["landmarks"][0]["x"] = 99999; bad_cases.append(p)
        p = self.good_profile(); p["anchors"][0]["frame"] = 99999; bad_cases.append(p)
        p = self.good_profile(); p["pitch_length"] = 40; bad_cases.append(p)
        p = self.good_profile(); p["anchors"][0]["landmarks"] = [dict(l, name="NOT_A_LANDMARK") for l in p["anchors"][0]["landmarks"]]; bad_cases.append(p)

        for payload in bad_cases:
            r = self.put_profile(payload)
            self.assertEqual(r.status_code, 400, (payload, r.status_code, r.get_data(as_text=True)))
            self.assertTrue(r.get_json()["error"]["message"])
        self.assertEqual((self.dir / "manual_calibrations" / f"{self.vid}.json").read_bytes(), good_bytes)

        # Clearing saved anchors explicitly is supported and persists an empty profile.
        clear = self.put_profile({**self.good_profile(), "anchors": []})
        self.assertEqual(clear.status_code, 200, clear.get_data(as_text=True))
        self.assertEqual(clear.get_json()["anchors"], [])

    def test_anchor_off_stride_grid_is_skipped_visibly_not_applied_to_another_frame(self):
        mid = self.run_job({"stride": 2, "anchors": [{"frame": 31, "landmarks": landmarks()}]})
        meta = self.c.get(f"/api/matches/{mid}").get_json()["meta"]
        self.assertEqual(len(meta["calibration_log"]), 1)
        entry = meta["calibration_log"][0]
        self.assertEqual(entry["requested_frame"], 31)
        self.assertFalse(entry["adopted"])
        self.assertIsNone(entry["applied_frame"])
        self.assertIn("stride", entry["skip_reason"])
        st = self.c.get(f"/api/matches/{mid}/stats").get_json()
        self.assertEqual(st["calibration"]["calibrated_fraction"], 0.0)

    def test_aligned_stride_anchor_applies_on_exact_frame(self):
        mid = self.run_job({"stride": 2, "anchors": [{"frame": 30, "landmarks": landmarks()}]})
        meta = self.c.get(f"/api/matches/{mid}").get_json()["meta"]
        self.assertEqual(meta["calibration_log"][0]["applied_frame"], 30)
        self.assertTrue(meta["calibration_log"][0]["adopted"])

    def test_pitch_landmarks_query_dimensions_and_validation(self):
        ok = self.c.get("/api/pitch/landmarks?pitch_length=110&pitch_width=70")
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.get_json()["pitch_m"], [110.0, 70.0])
        for q in ("pitch_length=abc", "pitch_length=20", "pitch_width=nan", "pitch_width=200"):
            self.assertEqual(self.c.get(f"/api/pitch/landmarks?{q}").status_code, 400)

    def test_bad_options_container_and_deleting_video_clean_state(self):
        for opts in ("bad", [1], 5):
            r = self.c.post("/api/analyze", json={"video_id": self.vid, "options": opts})
            self.assertEqual((r.status_code, r.get_json()["error"]["code"]), (400, "bad_options"))
        self.assertEqual(self.put_profile(self.good_profile()).status_code, 200)
        self.assertEqual(self.c.delete(f"/api/videos/{self.vid}").status_code, 200)
        self.assertFalse((self.dir / "manual_calibrations" / f"{self.vid}.json").exists())

    def test_all_players_and_individual_player_heatmaps_work_over_api(self):
        mid = self.run_job({"anchors": [{"frame": 0, "landmarks": landmarks()}], "pitch_dimensions_confirmed": True})
        all_hm = self.c.get(f"/api/matches/{mid}/heatmap?scope=all")
        self.assertEqual(all_hm.status_code, 200, all_hm.get_data(as_text=True))
        self.assertTrue(all_hm.get_json()["available"])
        players = self.c.get(f"/api/matches/{mid}/stats").get_json()["players"]
        pid = next(k.split(":", 1)[1] for k, p in players.items() if p["role"] == "player")
        one = self.c.get(f"/api/matches/{mid}/heatmap?scope=player&role=player&id={pid}")
        self.assertEqual(one.status_code, 200, one.get_data(as_text=True))
        self.assertTrue(one.get_json()["available"])
        self.assertEqual(self.c.get(f"/api/matches/{mid}/heatmap?scope=bogus").status_code, 400)


if __name__ == "__main__":
    unittest.main()
