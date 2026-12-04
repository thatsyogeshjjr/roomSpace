"""Alpha compositing (spec §9.4, FR-08) and image-space colour/exposure matching (spec §10).

Matching is deliberately restrained: perceptual consistency, not relighting. Statistics are taken in
OpenCV's 8-bit Lab space on downscaled images and smoothed over time so the grade does not flicker.
"""
import cv2
import numpy as np

STATS_WIDTH = 160
GAIN_LIMITS = (0.75, 1.3)


def composite(fg, bg, alpha):
    """C = alpha * F + (1 - alpha) * B for 8-bit BGR frames and a float alpha in [0, 1]."""
    a = alpha[..., None].astype(np.float32)
    return (fg.astype(np.float32) * a + bg.astype(np.float32) * (1 - a) + 0.5).astype(np.uint8)


def _stats(lab, weight):
    w = weight.ravel()
    if w.sum() < 1:
        return None
    px = lab.reshape(-1, 3).astype(np.float32)[w > 0]
    L, a, b = px[:, 0], px[:, 1], px[:, 2]
    unclipped = L < 250  # ignore blown highlights (spec §10 step 2)
    if unclipped.sum() > 10:
        L, a, b = L[unclipped], a[unclipped], b[unclipped]
    chroma = np.hypot(a - 128, b - 128)
    return np.array([L.mean(), L.std() + 1e-3, a.mean(), b.mean(), chroma.mean() + 1e-3, np.percentile(L, 2)])


class ColourMatcher:
    """Grades the foreground toward the rendered background: white balance, exposure, contrast,
    saturation and black level, each moved `strength` of the way and clamped."""

    def __init__(self, strength=0.5, smoothing=0.85):
        self.strength, self.smoothing = strength, smoothing
        self._fg = self._bg = None

    def _smooth(self, prev, new):
        if new is None:
            return prev
        return new if prev is None else self.smoothing * prev + (1 - self.smoothing) * new

    def __call__(self, fg, alpha, bg):
        s = self.strength
        if s <= 0:
            return fg
        scale = STATS_WIDTH / fg.shape[1]
        small = lambda im: cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        fg_lab = cv2.cvtColor(small(fg), cv2.COLOR_BGR2LAB)
        bg_lab = cv2.cvtColor(cv2.resize(bg, fg_lab.shape[1::-1], interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB)
        a_small = cv2.resize(alpha, fg_lab.shape[1::-1], interpolation=cv2.INTER_AREA)
        self._fg = self._smooth(self._fg, _stats(fg_lab, a_small > 0.5))
        self._bg = self._smooth(self._bg, _stats(bg_lab, np.ones_like(a_small)))
        if self._fg is None or self._bg is None:
            return fg
        fL, fS, fa, fb, fC, fK = self._fg
        bL, bS, ba, bb, bC, bK = self._bg
        lab = cv2.cvtColor(fg, cv2.COLOR_BGR2LAB).astype(np.float32)
        L = lab[..., 0]
        contrast = np.clip((bS / fS) ** s, *GAIN_LIMITS)
        exposure = s * np.clip(bL - fL, -40, 40)
        L = (L - fL) * contrast + fL + exposure
        # black level: move the graded foreground's 2nd percentile toward the background's, shadows only
        graded_black = (fK - fL) * contrast + fL + exposure
        L += s * np.clip(bK - graded_black, -20, 20) * (1 - L / 255).clip(0, 1) ** 2
        sat = np.clip((bC / fC) ** s, 0.85, 1.15)
        lab[..., 1] = (lab[..., 1] - 128) * sat + 128 + 0.5 * s * np.clip(ba - fa, -12, 12)
        lab[..., 2] = (lab[..., 2] - 128) * sat + 128 + 0.5 * s * np.clip(bb - fb, -12, 12)
        lab[..., 0] = L
        return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
