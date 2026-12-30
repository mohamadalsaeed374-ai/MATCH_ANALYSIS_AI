import json, unittest
import numpy as np
from tests.match_sim import *
from tests.match_sim import _off
from src.possession_analyzer import PossessionAnalyzer, PossessionConfig, CONTESTED
from src.pass_analyzer import PassAnalyzer
from src.metric_types import ESTIMATED, LOW_CONFIDENCE, UNAVAILABLE

P = {1: (40, 34), 2: (53, 30), 3: (53, 44), 11: (70, 50), 12: (75, 20), 13: (62, 22)}      # T1: 1,2,3   T2: 11,12,13


def analyse(sim, **kw):
    poss = PossessionAnalyzer().analyze(sim.an, sim.team_of)
    return poss, PassAnalyzer().detect(poss, sim.an, kw.get("attack"))


def a_to_b(players=P, a=1, b=2, hold_n=25, fly_n=12):
    pa, pb = players[a], players[b]
    return hold(hold_n, players, a) + fly(fly_n, players, _off(pa, (0.6, 0)), _off(pb, (-0.6, 0))) + hold(hold_n, players, b, off=(-0.6, 0))


class TestPossession(unittest.TestCase):
    def test_sustained_control_but_few_sequences_is_low_confidence(self):
        s = Sim().play(a_to_b()); poss, _ = analyse(s)
        self.assertEqual(len(poss.events), 2); self.assertEqual(len(poss.sequences), 1)
        seq = poss.sequences[0]; self.assertEqual(seq.team, TEAM_1); self.assertEqual(sorted(seq.player_ids), [1, 2])
        sm = poss.summary(); self.assertEqual(sm["possession_share"]["value"][TEAM_1], 1.0)
        self.assertEqual(sm["possession_share"]["kind"], LOW_CONFIDENCE); self.assertIn("sequence", sm["possession_share"]["reason"])

    def test_alternating_match_gives_estimate_and_unassigned_time(self):
        fr = []
        for _ in range(3):
            fr += a_to_b()                                                        # T1 passes 1 -> 2
            fr += fly(20, P, (52.4, 30), (69.4, 50)) + hold(25, P, 11, off=(-0.6, 0)) + \
                  fly(14, P, (69.4, 50), (61.4, 22)) + hold(25, P, 13, off=(-0.6, 0)) + \
                  fly(25, P, (61.4, 22), (40.6, 34))                              # T2 passes 11 -> 13, then ball back to T1
        s = Sim().play(fr); poss, _ = analyse(s); sm = poss.summary()
        self.assertGreaterEqual(len(poss.sequences), 4)
        self.assertEqual(sm["possession_share"]["kind"], ESTIMATED)
        sh = sm["possession_share"]["value"]; self.assertAlmostEqual(sh[TEAM_1] + sh[TEAM_2], 1.0, places=3)
        self.assertGreater(sm["unassigned_fraction"], 0.0)                         # flight/transition time is NOT given to anyone
        self.assertAlmostEqual(sm["assigned_fraction"] + sm["unassigned_fraction"], 1.0, places=3)

    def test_nearest_player_flyby_is_not_possession(self):
        """A ground ball rolling past a player at ~12 m/s stays inside the control radius for ~12 frames (longer than the
        minimum duration) yet nobody controls it: the ball is not moving WITH the player."""
        fr = fly(40, P, (30, 34), (50, 34)); poss, _ = analyse(Sim().play([dict(players=P, ball=f["ball"]) for f in fr]))
        self.assertEqual(poss.events, []); self.assertEqual(poss.sequences, [])
        self.assertEqual(poss.summary()["possession_share"]["kind"], UNAVAILABLE)

    def test_dribbling_player_with_ball_is_possession(self):
        fr = []
        for i in range(60):
            x = 40 + 0.16 * i                                                    # ~4 m/s run, ball at his feet
            fr.append(dict(players={1: (x, 34), 11: (70, 50)}, ball=(x + 0.6, 34)))
        poss, _ = analyse(Sim().play(fr)); self.assertEqual(len(poss.sequences), 1); self.assertEqual(poss.sequences[0].team, TEAM_1)

    def test_ball_stopped_at_player_after_arriving_is_possession(self):
        fr = fly(20, P, (30, 34), (39.4, 34)) + hold(30, P, 1, off=(-0.6, 0)); poss, _ = analyse(Sim().play(fr))
        self.assertEqual(len(poss.sequences), 1)

    def test_ball_far_from_everyone(self):
        poss, _ = analyse(Sim().play(loose(60, P, (20, 10)))); self.assertEqual(poss.sequences, [])

    def test_contested_ball_is_not_assigned(self):
        pl = {1: (40, 34), 11: (42.2, 34)}; poss, _ = analyse(Sim().play(loose(40, pl, (41.1, 34))))
        kinds = [v[0] for v in poss.states.values()]
        self.assertGreaterEqual(kinds.count(CONTESTED), len(kinds) - 2); self.assertNotIn(TEAM_1, kinds); self.assertNotIn(TEAM_2, kinds)
        self.assertEqual(poss.sequences, [])

    def test_rival_within_radius_but_clearly_farther_is_not_contest(self):
        pl = {1: (40, 34), 11: (42.3, 34)}; poss, _ = analyse(Sim().play(loose(40, pl, (40.3, 34))))
        self.assertEqual(len(poss.sequences), 1); self.assertEqual(poss.sequences[0].team, TEAM_1)

    def test_unknown_team_player_blocks_assignment(self):
        pl = {100: (40, 34)}; poss, _ = analyse(Sim().play(loose(40, pl, (40.5, 34)))); self.assertEqual(poss.sequences, [])
        pl = {1: (40.0, 34), 100: (40.2, 34)}; poss, _ = analyse(Sim().play(loose(40, pl, (40.1, 34)))); self.assertEqual(poss.sequences, [])

    def test_goalkeeper_has_no_team(self):
        s = Sim().play([dict(players={}, gks={50: (8, 34)}, ball=(8.5, 34)) for _ in range(40)])
        self.assertEqual(analyse(s)[0].sequences, [])

    def test_referee_is_ignored_neither_supports_nor_blocks(self):
        s = Sim().play([dict(players={1: (40, 34)}, refs={90: (40.3, 34.2)}, ball=(40.6, 34)) for _ in range(40)])
        self.assertEqual(analyse(s)[0].sequences[0].team, TEAM_1)
        s = Sim().play([dict(players={1: (60, 34)}, refs={90: (40.3, 34.2)}, ball=(40.6, 34)) for _ in range(40)])
        self.assertEqual(analyse(s)[0].sequences, [])

    def test_predicted_ball_is_not_evidence(self):
        s = Sim().play([dict(players=P, ball=(40.6, 34), ball_status="predicted") for _ in range(40)]); self.assertEqual(analyse(s)[0].sequences, [])

    def test_requires_calibrated_pitch(self):
        for cal in (FOUR, NOCAL):
            poss, ps = analyse(Sim().play([dict(f, cal=cal) for f in a_to_b()]))
            self.assertEqual((poss.events, poss.sequences, ps.passes), ([], [], []))
            self.assertIn("no usable ball evidence", poss.notes[0]); self.assertEqual(poss.summary()["possession_share"]["kind"], UNAVAILABLE)

    def test_camera_cut_stops_bridging(self):
        fr = hold(25, P, 1) + [dict(players=P, ball=None, cut=True)] + hold(25, P, 2, off=(-0.6, 0))
        poss, _ = analyse(Sim().play(fr)); self.assertEqual(len(poss.sequences), 2)

    def test_long_gap_is_not_bridged(self):
        poss, _ = analyse(Sim().play(hold(25, P, 1) + unseen(80, P) + hold(25, P, 2, off=(-0.6, 0)))); self.assertEqual(len(poss.sequences), 2)

    def test_short_unseen_gap_same_team_is_bridged_and_flagged(self):
        poss, _ = analyse(Sim().play(hold(25, P, 1) + unseen(20, P) + hold(25, P, 2, off=(-0.6, 0))))
        self.assertEqual(len(poss.sequences), 1); self.assertGreaterEqual(poss.sequences[0].bridged_frames, 15)

    def test_opposing_control_between_prevents_merge(self):
        fr = hold(25, P, 1) + loose(30, P, (70.6, 50)) + hold(25, P, 1)
        poss, _ = analyse(Sim().play(fr)); self.assertEqual([s.team for s in poss.sequences], [TEAM_1, TEAM_2, TEAM_1])

    def test_airborne_style_ball_jump_is_dropped(self):
        fr = hold(30, P, 1); fr[12] = dict(fr[12], ball=(70, 50))                 # one frame teleports 30 m
        poss, _ = analyse(Sim().play(fr)); self.assertGreaterEqual(poss.dropped_implausible_ball_frames, 1)
        self.assertEqual(len(poss.sequences), 1)

    def test_unknown_fps_uses_frame_thresholds_hides_durations_and_caps_confidence(self):
        s = Sim(fps=None).play(hold(40, P, 1)); poss = PossessionAnalyzer().analyze(s.an, s.team_of)
        self.assertEqual(len(poss.sequences), 1); self.assertTrue(poss.thresholds["frame_based_fallback"])
        self.assertIsNone(poss.to_dict()["sequences"][0]["duration_s"]); self.assertTrue(any("frame rate unknown" in n for n in poss.notes))
        self.assertEqual(poss.summary()["possession_share"]["kind"], LOW_CONFIDENCE)
        self.assertIn("flybys", poss.summary()["possession_share"]["reason"])

    def test_json_safe(self):
        poss, _ = analyse(Sim().play(a_to_b())); json.dumps(poss.to_dict(), allow_nan=False)


class TestPasses(unittest.TestCase):
    def test_clean_pass_detected(self):
        poss, ps = analyse(Sim().play(a_to_b())); self.assertEqual(len(ps.passes), 1)
        p = ps.passes[0]; self.assertEqual((p.team, p.from_id, p.to_id), (TEAM_1, 1, 2)); self.assertEqual(p.kind, ESTIMATED)
        self.assertAlmostEqual(p.length_m, np.hypot(12.8, 4), delta=1.0); self.assertGreaterEqual(p.ball_coverage, 0.9)
        self.assertIsNone(p.direction); self.assertIsNone(p.forward_m)
        self.assertEqual(ps.direction_summary(TEAM_1)["kind"], UNAVAILABLE)

    def test_pass_completion_is_never_reported(self):
        _, ps = analyse(Sim().play(a_to_b())); d = ps.to_dict()
        self.assertEqual(d["pass_completion"]["kind"], UNAVAILABLE); self.assertIsNone(d["pass_completion"]["value"])

    def test_ball_unseen_in_flight_is_low_confidence_or_rejected(self):
        fr = hold(25, P, 1) + unseen(20, P) + hold(25, P, 2, off=(-0.6, 0)); _, ps = analyse(Sim().play(fr))
        self.assertEqual(len(ps.passes), 1); self.assertEqual(ps.passes[0].kind, LOW_CONFIDENCE); self.assertIn("ball_barely_seen_in_flight", ps.passes[0].flags)
        fr = hold(25, P, 1) + unseen(45, P) + hold(25, P, 2, off=(-0.6, 0)); _, ps = analyse(Sim().play(fr))
        self.assertEqual(ps.passes, []); self.assertGreaterEqual(ps.rejected.get("ball_not_seen_in_flight", 0) + ps.rejected.get("gap_too_long", 0), 1)

    def test_interception_is_a_possession_change_not_a_pass(self):
        fr = hold(25, P, 1) + fly(12, P, (40.6, 34), (69.4, 50)) + hold(25, P, 11, off=(-0.6, 0)); poss, ps = analyse(Sim().play(fr))
        self.assertEqual(ps.passes, []); self.assertEqual(ps.possession_changes, 1)

    def test_same_player_is_not_a_pass(self):
        _, ps = analyse(Sim().play(hold(25, P, 1) + unseen(10, P) + hold(25, P, 1))); self.assertEqual(ps.passes, [])

    def test_too_short_transfer_rejected(self):
        pl = {1: (40, 34), 2: (42.5, 34)}
        _, ps = analyse(Sim().play(hold(25, pl, 1, off=(0.4, 0)) + hold(25, pl, 2, off=(-0.4, 0)))); self.assertEqual(ps.passes, [])

    def test_opponent_evidence_between_rejects_pass(self):
        pl = {**P, 11: (51.5, 34)}                                             # opponent stays put next to the ball's path
        fr = hold(25, pl, 1) + fly(5, pl, (40.6, 34), (50, 34)) + loose(8, pl, (50.6, 34)) + fly(5, pl, (50.6, 34), (52.4, 30)) + hold(25, pl, 2, off=(-0.6, 0))
        _, ps = analyse(Sim().play(fr)); self.assertEqual(ps.passes, []); self.assertGreaterEqual(ps.rejected.get("contested_or_other_evidence_between", 0), 1)

    def test_pass_near_another_player_is_kept_but_low_confidence(self):
        """The ball rolls past teammate 3 and an opponent. A touch cannot be excluded, so the pass is flagged, not asserted."""
        pl = {1: (40, 34), 2: (60, 34), 3: (50, 34.5), 11: (55, 35.5)}
        fr = hold(25, pl, 1) + fly(22, pl, (40.6, 34), (59.4, 34)) + hold(25, pl, 2, off=(-0.6, 0)); s = Sim().play(fr); _, ps = analyse(s)
        p = [q for q in ps.passes if (q.from_id, q.to_id) == (1, 2)]
        self.assertEqual(len(p), 1); self.assertEqual(p[0].kind, LOW_CONFIDENCE)
        self.assertIn("ball_passed_near_teammate", p[0].flags); self.assertIn("ball_passed_near_opponent_or_unknown", p[0].flags)
        self.assertEqual(ps.network(s.an, TEAM_1)["kind"], UNAVAILABLE)                       # excluded from the network by default

    def test_camera_cut_between_rejects(self):
        fr = hold(25, P, 1) + fly(5, P, (40.6, 34), (46, 32)) + [dict(players=P, ball=None, cut=True)] + fly(5, P, (46, 32), (52.4, 30)) + hold(25, P, 2, off=(-0.6, 0))
        _, ps = analyse(Sim().play(fr)); self.assertEqual(ps.passes, [])

    def test_implausible_ball_speed_rejected(self):
        far = {1: (40, 34), 2: (70, 34)}; _, ps = analyse(Sim().play(hold(25, far, 1) + hold(25, far, 2, off=(-0.6, 0))))
        self.assertEqual(ps.passes, [])

    def test_direction_and_progression_need_attack_direction(self):
        pl = {1: (40, 34), 2: (53, 30), 3: (53, 44)}
        fr = hold(25, pl, 1) + fly(12, pl, (40.6, 34), (52.4, 30)) + hold(25, pl, 2, off=(-0.6, 0)) \
            + fly(12, pl, (53.6, 30), (52.4, 44)) + hold(25, pl, 3, off=(-0.6, 0)) + fly(14, pl, (52.4, 44), (40.6, 34)) + hold(25, pl, 1, off=(0.6, 0))
        s = Sim().play(fr); poss = PossessionAnalyzer().analyze(s.an, s.team_of)
        no = PassAnalyzer().detect(poss, s.an); self.assertEqual(len(no.passes), 3); self.assertTrue(all(p.direction is None and p.progressive is None for p in no.passes))
        fwd = PassAnalyzer().detect(poss, s.an, {TEAM_1: +1}); by = {(p.from_id, p.to_id): p for p in fwd.passes}
        self.assertEqual(by[(1, 2)].direction, "forward"); self.assertTrue(by[(1, 2)].progressive)
        self.assertEqual(by[(2, 3)].direction, "lateral"); self.assertFalse(by[(2, 3)].progressive)
        self.assertEqual(by[(3, 1)].direction, "backward"); self.assertFalse(by[(3, 1)].progressive)
        rev = {(p.from_id, p.to_id): p for p in PassAnalyzer().detect(poss, s.an, {TEAM_1: -1}).passes}
        self.assertEqual(rev[(1, 2)].direction, "backward"); self.assertEqual(rev[(3, 1)].direction, "forward")
        d = fwd.direction_summary(TEAM_1); self.assertEqual(d["kind"], ESTIMATED); self.assertEqual(d["value"]["passes"], 3)

    def test_network_counts_and_exclusion_of_low_confidence(self):
        pl = {1: (40, 34), 2: (53, 30), 3: (53, 44)}; fr = []
        for _ in range(3): fr += a_to_b(pl, 1, 2, 20, 10) + fly(10, pl, (53.6, 30), (52.4, 30.1))[:0]
        s = Sim().play(fr + hold(20, pl, 2, off=(-0.6, 0)) + fly(10, pl, (52.4, 30), (52.4, 44)) + hold(20, pl, 3, off=(-0.6, 0)))
        poss = PossessionAnalyzer().analyze(s.an, s.team_of); ps = PassAnalyzer().detect(poss, s.an)
        net = ps.network(s.an, TEAM_1); self.assertEqual(net["kind"], ESTIMATED)
        edges = {(e["from"], e["to"]): e["count"] for e in net["value"]["edges"]}; self.assertGreaterEqual(edges[(1, 2)], 1)
        node1 = [n for n in net["value"]["nodes"] if n["id"] == 1][0]; self.assertLess(np.linalg.norm(np.array(node1["avg_xy"]) - [40, 34]), 1.0)
        self.assertEqual(ps.network(s.an, TEAM_2)["kind"], UNAVAILABLE)

    def test_uncertain_identity_lowers_pass_to_low_confidence(self):
        s = Sim(); [s.step(**dict(f, idconf={1: 0.3})) for f in a_to_b()]
        _, ps = analyse(s); self.assertEqual(len(ps.passes), 1); self.assertEqual(ps.passes[0].kind, LOW_CONFIDENCE); self.assertIn("identity_uncertain", ps.passes[0].flags)

    def test_no_passes_fabricated_from_random_play(self):
        for seed in range(6):
            rng = np.random.default_rng(seed); fr = []
            for _ in range(300):
                pos = {i: (float(rng.uniform(25, 75)), float(rng.uniform(15, 55))) for i in (1, 2, 3, 11, 12, 13)}
                fr.append(dict(players=pos, ball=(float(rng.uniform(25, 75)), float(rng.uniform(15, 55)))))
            poss, ps = analyse(Sim(seed=seed).play(fr))
            self.assertEqual(ps.passes, [], f"seed {seed}"); self.assertEqual(poss.sequences, [], f"seed {seed}")

    def test_json_safe(self):
        s = Sim().play(a_to_b()); poss = PossessionAnalyzer().analyze(s.an, s.team_of); ps = PassAnalyzer().detect(poss, s.an, {TEAM_1: 1})
        json.dumps(ps.to_dict(), allow_nan=False); json.dumps(ps.network(s.an, TEAM_1), allow_nan=False); json.dumps(ps.direction_summary(TEAM_1), allow_nan=False)

if __name__ == "__main__": unittest.main()
