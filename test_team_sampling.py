import numpy as np
import pytest

from src.team_assigner import TEAM_1, TEAM_2, UNKNOWN, TeamAssigner, torso_sample

GRASS, RED, WHITE = (40, 160, 40), (40, 20, 110), (235, 235, 235)
BOX = (0, 0, 100, 200)                      # torso crop: x 20..80, y 30..110


def frame(color, keep=1.0):
    """Grass image whose torso crop holds `keep` of its width in jersey colour."""
    f = np.full((200, 100, 3), GRASS, np.uint8)
    f[30:110, 20:20 + int(round(60 * keep))] = color
    return f


def feed(a, tid, color, n, keep=1.0):
    img = frame(color, keep)
    for _ in range(n):
        a.add_observation(tid, img, BOX)


def test_quality_gate():
    a = TeamAssigner()
    assert not a.add_observation(1, frame(RED, 0.5), BOX)
    assert a.add_observation(1, frame(RED, 0.6), BOX)       # boundary is accepted
    assert len(a.samples[1]) == 1


def test_torso_sample_default_is_unchanged():
    assert torso_sample(frame(RED, 0.3), BOX) is not None


def test_ambiguous_and_low_score_still_rejected():
    a = TeamAssigner()
    assert not a.add_observation(1, frame(RED), BOX, ambiguous=True)
    assert not a.add_observation(1, frame(RED), BOX, score=0.4)


@pytest.mark.parametrize("n", [1, 80, 81, 160, 161, 1000, 20000])
def test_cap_and_even_coverage(n):
    a = TeamAssigner()
    for i in range(n):
        a._store(1, i)
    kept = a.samples[1]
    assert min(n, 40) <= len(kept) <= 80
    assert kept[0] == 0
    step = a._step[1]
    assert kept == list(range(0, n, step))                  # evenly spaced, reaches the end


def test_rejected_frames_do_not_consume_slots():
    a = TeamAssigner()
    feed(a, 1, RED, 500, keep=0.3)
    assert len(a.samples[1]) == 0
    feed(a, 1, RED, 10)
    assert len(a.samples[1]) == 10


def test_clear_teams_are_labelled():
    a = TeamAssigner()
    for t in range(1, 5):
        feed(a, t, RED, 20)
    for t in range(5, 9):
        feed(a, t, WHITE, 20)
    assert a.fit() is not None
    assert {a.team_of(t).label for t in range(1, 5)} == {TEAM_1}
    assert {a.team_of(t).label for t in range(5, 9)} == {TEAM_2}


def test_id_switch_history_stays_unknown():
    a = TeamAssigner()
    for t in range(1, 5):
        feed(a, t, RED, 20)
    for t in range(5, 9):
        feed(a, t, WHITE, 20)
    feed(a, 9, RED, 300)
    feed(a, 9, WHITE, 300)                                  # last 80 frames alone would say "white"
    a.fit()
    assert a.team_of(9).label == UNKNOWN


def test_thresholds_not_lowered():
    a = TeamAssigner()
    assert (a.min_samples, a.min_sep_ratio, a.confidence_threshold, a.max_samples) == (6, 2.0, 0.7, 80)


def test_too_small_cap_rejected():
    with pytest.raises(ValueError):
        TeamAssigner(max_samples=11)
