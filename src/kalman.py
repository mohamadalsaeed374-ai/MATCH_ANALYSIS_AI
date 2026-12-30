"""Constant-velocity Kalman filter over (x, y, aspect, height) as in DeepSORT/ByteTrack."""
import numpy as np

_WP, _WV = 1.0 / 20, 1.0 / 160


def xyxy_to_xyah(b):
    b = np.asarray(b, float)
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w / max(h, 1e-6), h])


def xyah_to_xyxy(m):
    x, y, a, h = m[:4]; w = a * h
    return np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])


class KalmanBoxFilter:
    def __init__(self):
        self.F = np.eye(8); self.F[:4, 4:] = np.eye(4)
        self.H = np.eye(4, 8)

    def initiate(self, m):
        mean = np.r_[m, np.zeros(4)]
        h = m[3]
        std = [2*_WP*h, 2*_WP*h, 1e-2, 2*_WP*h, 10*_WV*h, 10*_WV*h, 1e-5, 10*_WV*h]
        return mean, np.diag(np.square(std))

    def predict(self, mean, cov):
        h = mean[3]
        q = np.diag(np.square([_WP*h, _WP*h, 1e-2, _WP*h, _WV*h, _WV*h, 1e-5, _WV*h]))
        return self.F @ mean, self.F @ cov @ self.F.T + q

    def update(self, mean, cov, m):
        h = mean[3]
        r = np.diag(np.square([_WP*h, _WP*h, 1e-1, _WP*h]))
        s = self.H @ cov @ self.H.T + r
        k = np.linalg.solve(s, self.H @ cov.T).T          # Kalman gain
        mean = mean + k @ (m - self.H @ mean)
        cov = cov - k @ s @ k.T
        return mean, cov
