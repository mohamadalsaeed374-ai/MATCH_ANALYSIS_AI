"""Synthetic scenario generator + ID-switch evaluator. Success here is NOT evidence of real-match accuracy."""
import numpy as np
from src.detections import Detection, iou_matrix

def box_at(cx, cy, h=100, w=40):
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], float)

def feat(color_idx, rng, noise=0.02, dim=96):
    v = np.zeros(dim); v[color_idx * 12:(color_idx * 12) + 6] = 1.0
    v = v + rng.normal(0, noise, dim).clip(-0.05, 0.05); v = np.abs(v)
    return v / np.linalg.norm(v)

def run(gt_frames, features=None, miss=None, jitter=1.0, seed=0, dup_prob=0.0, tracker=None, role="player",
        cam_shifts=None, score=0.9):
    """gt_frames: list (per frame) of {gt_id: box}. miss: fn(frame, gt_id)->bool (True = detector misses).
    Returns (per-frame outputs, list of ID switches, gt->ids history)."""
    from src.player_tracker import ByteTrackLike
    rng = np.random.default_rng(seed)
    tracker = tracker or ByteTrackLike(role)
    last = {}; switches = 0; ids_seen = {}; outs = []
    for f, gt in enumerate(gt_frames):
        dets = []
        for g, b in gt.items():
            if miss and miss(f, g):
                continue
            nb = b + rng.normal(0, jitter, 4)
            ft = None if features is None else features[g]
            dets.append(Detection(nb, score, role, feature=ft))
            if rng.random() < dup_prob:
                dets.append(Detection(nb + rng.normal(0, 1.5, 4), score * 0.9, role, feature=ft))
        from src.detections import nms
        from src.detections import mark_overlaps
        dets = nms(dets, 0.75); mark_overlaps(dets)      # mirrors clean() in the real pipeline
        cm = None if cam_shifts is None else cam_shifts[f]
        out = tracker.update(dets, f, cm)
        outs.append(out)
        if not out: continue
        ob = np.array([o.box for o in out]); gids = list(gt.keys())
        m = iou_matrix(np.array([gt[g] for g in gids]), ob)
        from scipy.optimize import linear_sum_assignment
        gtb = np.array([gt[g] for g in gids]); gg = iou_matrix(gtb, gtb); np.fill_diagonal(gg, 0)
        indistinct = set(np.where(gg.max(1) > 0.8)[0])         # GT boxes that are visually inseparable: not scored
        r, c = linear_sum_assignment(-m)                      # strict one-to-one GT <-> output matching
        for gi, j in zip(r, c):
            if m[gi, j] > 0.5 and gi not in indistinct:
                g = gids[gi]; tid = out[j].track_id
                ids_seen.setdefault(g, set()).add(tid)
                if g in last and last[g] != tid: switches += 1
                last[g] = tid
    return outs, switches, ids_seen

def linear(p0, p1, n):
    return [np.array(p0) + (np.array(p1) - np.array(p0)) * t / (n - 1) for t in range(n)]
