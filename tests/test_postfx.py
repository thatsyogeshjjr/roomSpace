import numpy as np

from host import config
from host.postfx import PostFX

FPS = 15


def frames(n=1):
    # smooth, camera-like content (blur on pure noise is not "subtle" by any measure)
    y, x = np.mgrid[0:72, 0:128]
    return np.stack([40 + x, 60 + y * 2, 200 - x], -1).astype(np.uint8)


def run(fx, seconds, img):
    out = []
    for i in range(int(seconds * FPS)):
        out.append(fx.apply(img, i / FPS))
    return out


def test_bypass_is_identity():
    img = frames()
    fx = PostFX(dict(config.load()["postfx"], enabled=False))
    assert fx.apply(img, 0.0) is img
    fx.configure(enabled=True, intensity=0)
    assert fx.apply(img, 0.1) is img


def test_seeded_determinism():
    img = frames()
    a = run(PostFX(config.load()["postfx"]), 3, img)
    b = run(PostFX(config.load()["postfx"]), 3, img)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_baseline_is_subtle_and_events_follow_profile():
    cfg = config.load()["postfx"]
    img = frames()
    fx = PostFX(cfg)
    outs = run(fx, 120, img)
    diffs = np.array([np.abs(o.astype(int) - img).mean() for o in outs])
    assert np.median(diffs) < 8                   # low-amplitude baseline texture
    assert diffs.max() > np.median(diffs) * 1.5   # occasional stronger events
    kinds = {e["kind"] for e in fx.log}
    assert kinds == {"blur", "compression", "dip"}
    for e in fx.log:
        lo, hi = {"blur": cfg["blur_event_ms"], "compression": cfg["compression_event_ms"], "dip": [250, 600]}[e["kind"]]
        assert lo / 1000 <= e["dur"] <= hi / 1000
        if e["kind"] == "dip":
            assert cfg["recovery_ms"][0] / 1000 <= e["rec"] <= cfg["recovery_ms"][1] / 1000
    dips = [e["start"] for e in fx.log if e["kind"] == "dip"]
    gaps = np.diff(dips)
    assert len(dips) >= 3 and gaps.min() >= cfg["dip_interval_s"][0] - 1 / FPS and gaps.max() <= cfg["dip_interval_s"][1] + 1 / FPS


def test_event_rate_scales_frequency():
    img = frames()
    slow = PostFX(dict(config.load()["postfx"], event_rate=0.5))
    fast = PostFX(dict(config.load()["postfx"], event_rate=3.0))
    run(slow, 60, img)
    run(fast, 60, img)
    assert len(fast.log) > 2 * len(slow.log)


def test_pixelation_and_compression_are_tunable_and_monotonic():
    img = np.random.default_rng(0).integers(0, 255, (72, 128, 3), dtype=np.uint8)
    base = dict(config.load()["postfx"], grain=0, chroma_noise=0, blur=0, event_rate=1e-3)

    def diff(**kw):
        fx = PostFX(dict(base, **kw))
        fx.apply(img, 0.0)
        return np.abs(fx.apply(img, 0.05).astype(int) - img).mean()

    assert diff(pixelation=0.2) < diff(pixelation=0.6) < diff(pixelation=1.0)
    assert diff(compression=0.2) < diff(compression=0.9)
    blocky = PostFX(dict(base, pixelation=1.0)).apply(img, 0.0)
    assert (blocky[:24:3, :24:3] == blocky[0, 0]).all()  # 24 px blocks are flat


def test_movement_boosts_pixelation_and_blur():
    img = np.random.default_rng(0).integers(0, 255, (72, 128, 3), dtype=np.uint8)
    cfg = dict(config.load()["postfx"], grain=0, chroma_noise=0, event_rate=1e-3)
    still, moving = PostFX(cfg).apply(img, 0.0, 0.0), PostFX(cfg).apply(img, 0.0, 1.0)
    detail = lambda im: np.abs(np.diff(im.astype(int), axis=1)).mean()
    assert detail(moving) < 0.5 * detail(still)
