"""Stage 4.2-B (F1): public track IDs of the Ultralytics adapter are never reused after a tracker reset (camera cut).

The fake trackers below imitate what `reset()` does in Ultralytics: the INTERNAL ID counter restarts. No real Ultralytics,
PyTorch or weights are used, except in the last test, which runs only where real Ultralytics is installed."""
import sys, types, unittest
from unittest import mock

import cv2
import numpy as np

from src.detections import Detection
from src.player_tracker import create_person_tracker
from src.tracking_pipeline import TrackingPipeline


class _Restarting:
    """Internal IDs follow detection order and start at 1 again after reset()."""
    def __init__(self, args): self.reset()
    def reset(self): self.ids, self.next = {}, 1

    def update(self, res, frame=None):
        rows = []
        for box, conf in zip(res.xyxy, res.conf):
            key = int(round(box[0] / 100))                      # a detection keeps its internal ID while it stays in place
            if key not in self.ids: self.ids[key] = self.next; self.next += 1
            rows.append([*box, self.ids[key], conf, 0, 0])
        return np.array(rows, float) if rows else np.zeros((0, 8))


class _Continuing(_Restarting):
    """A library version whose reset() does NOT restart the counter: public IDs must still be unique and stable."""
    def __init__(self, args): self.next = 1; self.ids = {}
    def reset(self): self.ids = {}


def fake_ultralytics(cls):
    mods = {n: types.ModuleType(n) for n in ("ultralytics", "ultralytics.trackers", "ultralytics.trackers.byte_tracker", "ultralytics.trackers.bot_sort")}
    mods["ultralytics.trackers.byte_tracker"].BYTETracker = cls
    mods["ultralytics.trackers.bot_sort"].BOTSORT = cls
    return mock.patch.dict(sys.modules, mods)


def det(x, role="player"):
    return Detection([x, 200, x + 34, 290], 0.9, role)


def textured(seed, colour):
    rng = np.random.default_rng(seed)
    noise = cv2.GaussianBlur(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8), (0, 0), 3)
    return (noise * 0.4 + np.array(colour) * 0.6).astype(np.uint8)


class AdapterPublicIds(unittest.TestCase):
    def run_cycle(self, cls, kind="botsort"):
        with fake_ultralytics(cls):
            t = create_person_tracker("player", f"ultralytics-{kind}")
            first = [o.track_id for o in t.update([det(100), det(300)], 0)]
            again = [o.track_id for o in t.update([det(100), det(300)], 1)]
            seen = [set(first)]
            for cut in range(3):                                # several cuts in a row
                t.reset()
                seen.append({o.track_id for o in t.update([det(100), det(300)], 2 + cut)})
        return first, again, seen

    def test_ids_are_stable_within_a_shot_and_never_reused_across_resets(self):
        for cls in (_Restarting, _Continuing):
            for kind in ("botsort", "bytetrack"):
                with self.subTest(tracker=cls.__name__, kind=kind):
                    first, again, seen = self.run_cycle(cls, kind)
                    self.assertEqual(first, [1, 2]); self.assertEqual(again, first)
                    self.assertEqual(sum(map(len, seen)), len(set().union(*seen)), seen)

    def test_pipeline_with_a_real_scene_cut_never_repeats_an_id(self):
        with fake_ultralytics(_Restarting):
            pl = TrackingPipeline(640, 25, backend="ultralytics-botsort", use_camera_motion=False, use_appearance=False)
            a, b = textured(1, (50, 130, 60)), textured(7, (150, 120, 110))
            before, after, cuts = set(), set(), []
            for f in range(12):
                ft = pl.process(a if f < 6 else b, [det(100), det(300, "referee"), det(500, "goalkeeper")], f)
                if ft.scene_cut: cuts.append(f)
                keys = {(o.role, o.track_id) for o in ft.players + ft.referees + ft.goalkeepers}
                (before if f < 6 else after).update(keys)
        self.assertEqual(cuts, [6])
        self.assertEqual(len(before), 3); self.assertEqual(len(after), 3)
        self.assertEqual(before & after, set())


class RealUltralytics(unittest.TestCase):
    def test_real_botsort_does_not_reuse_ids_after_reset(self):
        try:
            import ultralytics.trackers.bot_sort  # noqa
        except Exception:
            self.skipTest("real ultralytics not installed")
        frame = textured(3, (60, 120, 70))
        t = create_person_tracker("player", "ultralytics-botsort", fps=25.0)
        def run():
            ids = set()
            for f in range(8): ids |= {o.track_id for o in t.update([det(100), det(400)], f, None, frame)}
            return ids
        before = run(); t.reset(); after = run()
        self.assertEqual((len(before), len(after)), (2, 2)); self.assertEqual(before & after, set())


if __name__ == "__main__":
    unittest.main()
