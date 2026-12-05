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
    a = alpha.astype(np.float32)
    return cv2.blendLinear(fg, bg, a, 1.0 - a)


def _down(img, f):
    return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)


def _up(img, like):
    return cv2.resize(img, like.shape[1::-1], interpolation=cv2.INTER_LINEAR)


def decontaminate(fg, alpha, solid=0.95, sigma=6, scale=0.25):
    """Replace colours in the matte's soft edge with foreground colour spread outward from the solid
    interior (normalised convolution). Edge pixels of the camera frame are part real room; without
    this the original background shows as a halo around the person (spec §9.2 edge decontamination)."""
    a_s = _down(alpha, scale)
    inside = (a_s >= solid).astype(np.float32)
    den = cv2.GaussianBlur(inside, (0, 0), sigma)
    num = cv2.GaussianBlur(_down(fg, scale).astype(np.float32) * inside[..., None], (0, 0), sigma)
    est = _up(np.clip(num / np.maximum(den, 1e-4)[..., None], 0, 255).astype(np.uint8), fg)
    edge = _up(((den > 1e-3) & (a_s < solid)).astype(np.uint8), alpha) & (alpha > 0.002) & (alpha < solid)
    out = fg.copy()
    cv2.copyTo(est, edge.astype(np.uint8), out)
    return out


def light_wrap(img, alpha, bg, amount=0.35, sigma=12):
    """Let blurred room light spill over the person's edge, as a real lens/scene would."""
    if amount <= 0:
        return img
    f = 0.25
    a_s = _down(alpha, f)
    soft_bg = _up(cv2.GaussianBlur(_down(bg, f), (0, 0), sigma * f), bg)
    band = np.clip((a_s - cv2.GaussianBlur(a_s, (0, 0), sigma * f)) * 2.5, 0, 1) * amount  # just inside the edge
    band = _up(band, alpha)
    return cv2.blendLinear(img, soft_bg, 1 - band, band)


def sharpness(gray):
    return cv2.Laplacian(gray, cv2.CV_32F).var()


def match_sharpness(fg, alpha, bg, max_sigma=1.5):
    """Soften the foreground when it is crisper than the rendered room (phone camera vs upsampled
    panorama), so both layers look shot through one lens."""
    f = 320 / fg.shape[1]
    g_f = cv2.cvtColor(_down(fg, f), cv2.COLOR_BGR2GRAY)
    g_b = cv2.cvtColor(_down(bg, f), cv2.COLOR_BGR2GRAY)
    m = _down(alpha, f) > 0.9
    if m.sum() < 50:
        return fg
    lap_f = cv2.Laplacian(g_f, cv2.CV_32F)[m].var()
    ratio = lap_f / max(sharpness(g_b), 1e-3)
    sigma = float(np.clip(0.7 * np.log2(max(ratio, 1.0)), 0, max_sigma))
    return cv2.GaussianBlur(fg, (0, 0), sigma) if sigma > 0.25 else fg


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
        # every adjustment is a 1-D function of one Lab channel, so it is applied as a 256-entry LUT
        v = np.arange(256, dtype=np.float32)
        contrast = np.clip((bS / fS) ** s, *GAIN_LIMITS)
        exposure = s * np.clip(bL - fL, -40, 40)
        L = (v - fL) * contrast + fL + exposure
        # black level: move the graded foreground's 2nd percentile toward the background's, shadows only
        graded_black = (fK - fL) * contrast + fL + exposure
        L += s * np.clip(bK - graded_black, -20, 20) * (1 - L / 255).clip(0, 1) ** 2
        sat = np.clip((bC / fC) ** s, 0.85, 1.15)
        A = (v - 128) * sat + 128 + 0.5 * s * np.clip(ba - fa, -12, 12)
        B = (v - 128) * sat + 128 + 0.5 * s * np.clip(bb - fb, -12, 12)
        lut = lambda x: np.clip(x + 0.5, 0, 255).astype(np.uint8)
        l, a, b = cv2.split(cv2.cvtColor(fg, cv2.COLOR_BGR2LAB))
        lab = cv2.merge([cv2.LUT(l, lut(L)), cv2.LUT(a, lut(A)), cv2.LUT(b, lut(B))])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
