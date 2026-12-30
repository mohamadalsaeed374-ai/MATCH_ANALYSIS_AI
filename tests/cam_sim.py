"""Pinhole-camera simulator for calibration tests (synthetic ground truth; NOT real footage)."""
import numpy as np
from src.pitch_model import PitchModel
from src.homography import apply_h, Landmark


def make_H(cam_pos=(52.5, -40.0, 22.0), look_at=(52.5, 30.0, 0.0), f=1500.0, size=(1280, 720)):
    # Pitch frame is x right / y down seen from above, so "up" is the NEGATIVE z axis (z pointing into the ground).
    # cam_pos[2] is the camera height above the pitch in metres (positive).
    pos = np.array([cam_pos[0], cam_pos[1], -abs(cam_pos[2])], float)
    fwd = np.array(look_at, float) - pos; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, -1.0]); right /= np.linalg.norm(right); down = np.cross(fwd, right)
    R = np.stack([right, down, fwd]); K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])
    t = -R @ pos
    H = K @ np.column_stack([R[:, 0], R[:, 1], t])
    return H / H[2, 2]


def visible_landmarks(H, size=(1280, 720), pitch=None, margin=5):
    pitch = pitch or PitchModel(); out = {}
    for k, p in pitch.landmarks().items():
        xy, w = apply_h(H, [p]); u, v = xy[0]
        if w[0] > 0 and margin <= u <= size[0] - margin and margin <= v <= size[1] - margin:
            out[k] = (float(u), float(v))
    return out


def observe(H, names=None, size=(1280, 720), sigma=0.0, seed=0, pitch=None):
    rng = np.random.default_rng(seed); vis = visible_landmarks(H, size, pitch)
    names = list(vis) if names is None else [n for n in names if n in vis]
    return [Landmark(n, vis[n][0] + rng.normal(0, sigma), vis[n][1] + rng.normal(0, sigma)) for n in names]


def pitch_to_img(H, p):
    return apply_h(H, [p])[0][0]
