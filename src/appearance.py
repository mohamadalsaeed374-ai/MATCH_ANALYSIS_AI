"""Cheap appearance descriptor for re-identification: HSV histogram of the upper-body (torso) crop.
Stored as sqrt(L1-normalised histogram) so that dot product == Bhattacharyya coefficient."""
import cv2
import numpy as np


def torso_crop(frame, box):
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    tx1, tx2 = int(max(0, x1 + 0.2 * w)), int(min(W, x1 + 0.8 * w))
    ty1, ty2 = int(max(0, y1 + 0.15 * h)), int(min(H, y1 + 0.55 * h))
    if tx2 - tx1 < 2 or ty2 - ty1 < 2:
        return None
    return frame[ty1:ty2, tx1:tx2]


def extract_feature(frame, box):
    crop = torso_crop(frame, box)
    if crop is None:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Exclude likely grass pixels (green hue, saturated) so background doesn't dominate.
    h, s, v = cv2.split(hsv)
    grass = (h > 30) & (h < 90) & (s > 60)
    mask = (~grass).astype(np.uint8) * 255
    if mask.sum() < 30 * 255:
        return None                                    # too few non-grass pixels: no feature, not a guess
    hist = cv2.calcHist([hsv], [0, 1, 2], mask, [12, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    t = hist.sum()
    return None if t <= 0 else np.sqrt(hist / t)


def appearance_distance(f1, f2):
    """Hellinger distance in [0, 1]; 0 = identical."""
    return float(np.sqrt(np.clip(1.0 - float(np.dot(f1, f2)), 0, 1)))
