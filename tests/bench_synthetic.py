"""Synthetic stress benchmark (NOT a real-match accuracy measure). Run: python -m tests.bench_synthetic"""
import numpy as np
from tests.sim import run, box_at, feat
from src.player_tracker import ByteTrackLike

def scene(seed, n_players=22, n=300, W=1280, H=720):
    rng = np.random.default_rng(seed)
    pos = rng.uniform([100, 250], [W - 100, H - 100], (n_players, 2)); vel = rng.normal(0, 2.0, (n_players, 2))
    frames = []
    lo, hi = np.array([50., 200.]), np.array([W - 50., H - 50.])
    for _ in range(n):
        vel += rng.normal(0, 0.3, vel.shape); vel = vel.clip(-5, 5)
        d = pos[:, None] - pos[None]; dist = np.linalg.norm(d, axis=-1) + 1e-6
        rep = (d / dist[..., None] * (dist < 25)[..., None] * 1.5).sum(1)      # players never coincide exactly
        pos = pos + vel + rep
        for k in range(2):                                                      # reflect at borders (no pile-ups)
            below, above = pos[:, k] < lo[k], pos[:, k] > hi[k]
            pos[below, k] = 2 * lo[k] - pos[below, k]; pos[above, k] = 2 * hi[k] - pos[above, k]
            vel[below | above, k] *= -1
        frames.append({i: box_at(pos[i, 0], pos[i, 1], h=90 + (pos[i, 1] - 200) * 0.15, w=35) for i in range(n_players)})
    return frames, rng

def bench(seeds=range(5)):
    rows = []
    for use_app in (True, False):
        sw_tot = ids_tot = 0
        for s in seeds:
            frames, rng = scene(s)
            team = rng.integers(0, 2, 22)
            feats = {i: feat(int(team[i]) * 4 + (i % 3), rng, noise=0.04) for i in range(22)} if use_app else None
            miss = lambda f, g, r=np.random.default_rng(s + 100): r.random() < 0.10
            _, sw, ids = run(frames, features=feats, miss=miss, dup_prob=0.2, seed=s)
            sw_tot += sw; ids_tot += sum(len(v) for v in ids.values())
        rows.append((use_app, sw_tot, ids_tot, 22 * len(list(seeds))))
    return rows

if __name__ == "__main__":
    for app, sw, ids, gt in bench():
        print(f"appearance={app!s:5}  ID switches={sw:4d}  IDs per GT player (avg)={ids/gt:.2f}")
