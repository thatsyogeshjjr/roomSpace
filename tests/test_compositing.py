import cv2
import numpy as np

from host.compositing import ColourMatcher, composite


def test_composite_formula():
    fg = np.full((2, 2, 3), 200, np.uint8)
    bg = np.full((2, 2, 3), 100, np.uint8)
    alpha = np.array([[0, 1], [0.5, 0.25]], np.float32)
    c = composite(fg, bg, alpha)
    assert c[0, 0, 0] == 100 and c[0, 1, 0] == 200 and c[1, 0, 0] == 150 and c[1, 1, 0] == 125


def lab_mean(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float).mean(0)


def test_matching_moves_foreground_toward_background_but_restrained():
    rng = np.random.default_rng(1)
    fg = np.clip(rng.normal((90, 140, 210), 20, (180, 320, 3)), 0, 255).astype(np.uint8)   # warm, bright
    bg = np.clip(rng.normal((140, 110, 80), 30, (180, 320, 3)), 0, 255).astype(np.uint8)   # cool, darker
    alpha = np.ones((180, 320), np.float32)
    out = ColourMatcher(strength=0.5)(fg, alpha, bg)
    f, b, o = lab_mean(fg), lab_mean(bg), lab_mean(out)
    for ch in range(3):
        assert abs(o[ch] - b[ch]) < abs(f[ch] - b[ch])          # closer to the background
    assert abs(o[0] - f[0]) <= 40                                 # but not replaced by it


def test_strength_zero_is_identity():
    img = np.full((10, 10, 3), 77, np.uint8)
    assert ColourMatcher(strength=0)(img, np.ones((10, 10), np.float32), img) is img
