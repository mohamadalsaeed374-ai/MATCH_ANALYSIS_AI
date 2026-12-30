"""Guard tests for any TeamAssigner fix. Run from the project root: python -m pytest test_team_guards.py -p no:cacheprovider"""
import numpy as np
from src.team_assigner import TeamAssigner, TEAM_1, TEAM_2, UNKNOWN

BOX = (10, 10, 50, 110)
RED, WHITE, YELLOW, MID, GRASS = (40, 20, 110), (235, 235, 235), (0, 230, 230), (138, 128, 172), (40, 140, 40)


def frame(bgr):
    return np.full((130, 70, 3), bgr, np.uint8)


def build(tracks, n=10):
    a = TeamAssigner()
    for t, colour in tracks.items():
        for _ in range(n):
            a.add_observation(t, frame(colour), BOX)
    a.fit()
    return a


TEAMS = {**{t: RED for t in range(1, 7)}, **{t: WHITE for t in range(7, 13)}}


def test_thresholds_unchanged():
    a = TeamAssigner()
    assert (a.min_separation, a.min_sep_ratio, a.confidence_threshold, a.min_samples) == (18.0, 2.0, 0.7, 6)


def test_two_teams():
    a = build(TEAMS)
    assert [a.team_of(t).label for t in TEAMS] == [TEAM_1] * 6 + [TEAM_2] * 6


def test_uncertain_stays_unknown():
    a = build({**TEAMS, 20: MID, 21: YELLOW})
    assert a.team_of(20).label == UNKNOWN and a.team_of(21).label == UNKNOWN


def test_grass_only_gives_no_evidence():
    assert not TeamAssigner().add_observation(1, frame(GRASS), BOX)


def test_same_colour_is_not_split():
    a = build({t: WHITE for t in range(1, 9)})
    assert a.model is None


def test_ambiguous_and_low_score_ignored():
    a = TeamAssigner()
    assert not a.add_observation(1, frame(RED), BOX, ambiguous=True)
    assert not a.add_observation(1, frame(RED), BOX, score=0.3)
