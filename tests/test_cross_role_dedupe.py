"""Cross-role duplicate removal. All boxes are SYNTHETIC: passing here is not evidence about real footage."""
import unittest
import numpy as np
from src.detections import Detection, iou_matrix, dedupe_cross_role, clean, nms

SHAPE = (720, 1280)
BASE = (0, 0, 100, 200)


def det(box, score, role="player"):
    return Detection(box, score, role)


def metrics(a, b):
    """(IoU, IoA over the smaller box) of two xyxy boxes."""
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    sa, sb = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    return iw * ih / (sa + sb - iw * ih), iw * ih / min(sa, sb)


def roles(dets):
    return sorted(d.role for d in dets)


class Base(unittest.TestCase):
    def pair(self, box, player=0.5, other=0.8, role="referee", base=BASE):
        return roles(dedupe_cross_role([det(base, player), det(box, other, role)]))

    def assertRemoved(self, box, **kw):
        self.assertEqual(self.pair(box, **kw), [kw.get("role", "referee")])

    def assertBothKept(self, box, **kw):
        self.assertEqual(self.pair(box, **kw), sorted(["player", kw.get("role", "referee")]))


class TestNewRule(Base):
    MID = (17.8, 0, 117.8, 200)                  # IoU 0.698, IoA 0.822

    def test_referee_and_goalkeeper(self):
        self.assertTrue(0.5 <= metrics(BASE, self.MID)[0] < 0.7)
        for role in ("referee", "goalkeeper"):
            self.assertRemoved(self.MID, role=role)

    def test_higher_player_keeps_both(self):
        for role in ("referee", "goalkeeper"):
            self.assertBothKept(self.MID, player=0.81, other=0.8, role=role)

    def test_tie_and_low_confidence_specialist(self):
        self.assertRemoved(self.MID, player=0.8, other=0.8)
        self.assertRemoved(self.MID, player=0.2, other=0.3)

    def test_input_order_is_irrelevant(self):
        d = [det(self.MID, 0.8, "referee"), det(BASE, 0.5)]
        self.assertEqual(roles(dedupe_cross_role(d)), ["referee"])
        self.assertEqual(roles(dedupe_cross_role(d[::-1])), ["referee"])

    def test_referee_goalkeeper_pair_not_touched(self):
        d = [det(BASE, 0.5, "goalkeeper"), det(self.MID, 0.8, "referee")]
        self.assertEqual(roles(dedupe_cross_role(d)), ["goalkeeper", "referee"])


class TestBoundaries(Base):
    """Each pair sits just on one side of exactly one gate."""

    def test_iou_lower_gate(self):
        self.assertRemoved((22, -40, 78, 200))           # IoU 0.5036
        self.assertBothKept((22.5, -40, 77.5, 200))      # IoU 0.495, IoA 0.833

    def test_ioa_gate(self):
        self.assertRemoved((15, 4, 115, 204))            # IoA 0.833
        self.assertBothKept((15, 16, 115, 216))          # IoA 0.782

    def test_center_gate(self):
        self.assertRemoved((17.8, 0, 117.8, 200))        # 0.178 of width
        self.assertBothKept((18.5, 0, 118.5, 200))       # 0.185, IoA still 0.815

    def test_feet_gate(self):
        self.assertRemoved((0, 58, 100, 188))            # bottom gap 0.092
        self.assertBothKept((0, 54, 100, 184))           # 0.123, same IoU 0.65 and IoA 1.0

    def test_area_ratio_gate(self):
        self.assertRemoved((0, 78, 100, 200))            # ratio 0.61
        self.assertBothKept((0, 90, 100, 200))           # ratio 0.55, IoA 1.0


class TestAdjacentPlayers(Base):
    def test_side_by_side_same_depth(self):
        for dx in (20, 25, 33, 60):
            self.assertBothKept((dx, 0, dx + 100, 200), player=0.5, other=0.9)

    def test_player_behind_referee(self):
        self.assertBothKept((10, 0, 90, 160), player=0.5, other=0.9)

    def test_diagonal_overlap(self):
        self.assertBothKept((14, 22, 114, 222), player=0.5, other=0.9)

    def test_two_players_are_left_to_same_role_nms(self):
        d = [det(BASE, 0.9), det((17.8, 0, 117.8, 200), 0.5)]
        self.assertEqual(len(dedupe_cross_role(d)), 2)


class TestHighIoUUnchanged(Base):
    BOX = (2, 0, 102, 200)

    def test_highest_score_wins_and_tie_goes_to_first(self):
        self.assertEqual(self.pair(self.BOX, player=0.9, other=0.55), ["player"])
        self.assertEqual(self.pair(self.BOX, player=0.55, other=0.9), ["referee"])
        self.assertEqual(self.pair(self.BOX, player=0.8, other=0.8), ["player"])

    def test_matches_previous_behaviour_above_threshold(self):
        """Random clusters: only player boxes may disappear relative to the old IoU-only rule."""
        def old(dets):
            keep = []
            for d in sorted(dets, key=lambda d: -d.score):
                if all(iou_matrix(d.box, k.box)[0, 0] < 0.7 for k in keep):
                    keep.append(d)
            return keep
        rng = np.random.default_rng(0)
        for _ in range(500):
            dets = []
            for _ in range(5):
                x, y = rng.uniform(0, 40, 2); w, h = rng.uniform(70, 110), rng.uniform(140, 220)
                dets.append(det((x, y, x + w, y + h), float(rng.uniform(.1, 1)),
                                str(rng.choice(["player", "goalkeeper", "referee"]))))
            before, after = old(dets), dedupe_cross_role(dets)
            before_ids, after_ids = {id(d) for d in before}, {id(d) for d in after}
            self.assertTrue(after_ids <= before_ids)
            self.assertTrue(all(d.role == "player" for d in before if id(d) not in after_ids))


class TestThreeDetections(Base):
    def test_two_specialists_and_one_player(self):
        d = [det(BASE, 0.5), det((17.8, 0, 117.8, 200), 0.9, "referee"), det((-17.8, 0, 82.2, 200), 0.8, "goalkeeper")]
        self.assertEqual(roles(dedupe_cross_role(d)), ["goalkeeper", "referee"])

    def test_suppressed_specialist_cannot_remove_a_player(self):
        top = det(BASE, 0.9)
        ref = det((2, 0, 102, 200), 0.8, "referee")          # removed by the high-IoU rule
        other = det((19.8, 0, 119.8, 200), 0.6)              # second-tier match of ref only
        self.assertEqual([id(d) for d in dedupe_cross_role([top, ref, other])], [id(top), id(other)])


class TestUnaffected(Base):
    def test_ball(self):
        ball = det((0, 0, 100, 200), 0.3, "ball")
        out = dedupe_cross_role([det(BASE, 0.5), det((17.8, 0, 117.8, 200), 0.8, "referee"), ball])
        self.assertTrue(any(d is ball for d in out)); self.assertEqual(roles(out), ["ball", "referee"])

    def test_same_role_nms(self):
        d = [det(BASE, 0.9), det((17.8, 0, 117.8, 200), 0.8)]
        self.assertEqual(len(nms(d, 0.75)), 2)
        self.assertEqual(len(clean(d, SHAPE)), 2)

    def test_clean_end_to_end(self):
        out = clean([det((100, 100, 140, 200), 0.5), det((106.7, 100, 146.7, 200), 0.8, "referee")], SHAPE)
        self.assertEqual(roles(out), ["referee"]); self.assertFalse(out[0].overlapped)

    def test_degenerate_box(self):
        self.assertEqual(len(dedupe_cross_role([det((5, 5, 5, 5), 0.5), det(BASE, 0.8, "referee")])), 2)


class TestReportedMetrics(Base):
    """Synthetic pairs reproducing reported IoU/IoA values; the real coordinates are not known."""

    def test_807_same_metrics_two_geometries(self):
        """Same IoU/IoA, different outcome: the reported numbers alone do not decide frame 807."""
        taller, wider = (16.8, -20.4, 116.8, 200), (16.8, 0, 127.0, 200)
        for box in (taller, wider):
            iou, ioa = metrics(BASE, box)
            self.assertAlmostEqual(iou, 0.655, places=3); self.assertAlmostEqual(ioa, 0.832, places=3)
        self.assertRemoved(taller, player=0.5, other=0.55)          # centres 0.168 apart
        self.assertBothKept(wider, player=0.5, other=0.55)          # centres 0.219 apart

    def test_2397_goalkeeper_low_ioa_is_kept(self):
        box = (27.6, 0, 134.3, 200)
        self.assertLess(metrics(BASE, box)[1], 0.80)
        self.assertBothKept(box, player=0.5, other=0.9, role="goalkeeper")


if __name__ == "__main__":
    unittest.main()
