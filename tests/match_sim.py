"""Scripted synthetic play fed through the REAL TacticalAnalyzer with a calibrated pinhole camera (not real footage)."""
from types import SimpleNamespace
import numpy as np
from tests.cam_sim import make_H, observe, pitch_to_img
from tests.test_homography import HW, SHAPE, obs_from
from src.homography import calibrate
from src.tactical_analyzer import TacticalAnalyzer
from src.tracking_pipeline import FrameTracks
from src.player_tracker import TrackOutput
from src.ball_tracker import BallState
from src.team_assigner import TEAM_1, TEAM_2, UNKNOWN

CAL = calibrate(observe(HW, sigma=1, seed=1), SHAPE)
FOUR = calibrate(obs_from(HW, ["L_PA_IN_TOP", "L_PA_IN_BOT", "R_PA_IN_TOP", "R_PA_IN_BOT"]), SHAPE)
NOCAL = calibrate(None, SHAPE)
DEFAULT_TEAMS = {**{i: TEAM_1 for i in range(1, 11)}, **{i: TEAM_2 for i in range(11, 21)}}


class TeamsMap:
    def __init__(self, m): self.m = m
    def team_of(self, tid): return SimpleNamespace(label=self.m.get(tid, UNKNOWN))


def px(p): return pitch_to_img(HW, p)


def box(p, h=60.0):
    u, v = px(p); return np.array([u - 15, v - h, u + 15, v])


class Sim:
    def __init__(self, fps=25.0, sigma=0.7, seed=0, teams=None):
        self.teams = DEFAULT_TEAMS if teams is None else teams
        self.an = TacticalAnalyzer(SHAPE, fps, TeamsMap(self.teams)); self.f = 0
        self.rng = np.random.default_rng(seed); self.sigma = sigma

    def team_of(self, tid): return self.teams.get(tid, UNKNOWN)

    def _noisy(self, p): return np.array(px(p)) + self.rng.normal(0, self.sigma, 2)

    def step(self, players=None, ball=None, gks=None, refs=None, cal=None, cut=False, ball_status="detected", idconf=None):
        mk = lambda tid, role, p: TrackOutput(tid, role, (lambda b, n: b + np.array([n[0], n[1], n[0], n[1]]))(box(p), self.rng.normal(0, self.sigma, 2)),
                                              0.9, (idconf or {}).get(tid, 0.9), False, False, 5, 5)
        pl = [mk(i, "player", p) for i, p in (players or {}).items()]
        gk = [mk(i, "goalkeeper", p) for i, p in (gks or {}).items()]
        rf = [mk(i, "referee", p) for i, p in (refs or {}).items()]
        if ball is None:
            bs = BallState("lost", None, None, 0)
        else:
            bs = BallState(ball_status, self._noisy(ball), 0.8 if ball_status == "detected" else None, 0 if ball_status == "detected" else 2)
        ft = FrameTracks(self.f, pl, gk, rf, bs, True, 0, 0, cut)
        self.an.process(ft, CAL if cal is None else cal); self.f += 1

    def play(self, frames):
        for fr in frames: self.step(**fr)
        return self


def _off(p, o): return (p[0] + o[0], p[1] + o[1])


def hold(n, players, holder, off=(0.6, 0.0), **kw):
    return [dict(players=players, ball=_off(players[holder], off), **kw) for _ in range(n)]


def fly(n, players, a, b, **kw):
    return [dict(players=players, ball=(a[0] + (b[0] - a[0]) * (i + 1) / (n + 1), a[1] + (b[1] - a[1]) * (i + 1) / (n + 1)), **kw) for i in range(n)]


def unseen(n, players, **kw):
    return [dict(players=players, ball=None, **kw) for _ in range(n)]


def loose(n, players, at, **kw):
    return [dict(players=players, ball=at, **kw) for _ in range(n)]
