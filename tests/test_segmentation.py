import numpy as np
import pytest

import models
from host import config
from host.segmentation import MaskRefiner, MediaPipeSegmenter, Segmentation

MS = 1_000_000


def blob_mask():
    m = np.zeros((120, 160), np.float32)
    m[20:110, 50:110] = 0.95
    m[60:64, 70:74] = 0.0          # small hole inside the person
    m[5:8, 5:8] = 0.9              # isolated fragment
    return m


def test_refiner_fills_holes_drops_fragments_feathers():
    a = MaskRefiner(ema=1.0, feather_px=3, min_fragment_ratio=0.02)(blob_mask())
    assert a[62, 72] > 0.9          # hole filled
    assert a[6, 6] < 0.05           # fragment removed
    edge = a[60, 44:56]
    assert np.any((edge > 0.05) & (edge < 0.9))  # soft transition, not a hard cut


def test_refiner_temporal_smoothing():
    r = MaskRefiner(ema=0.5, feather_px=0)
    r(np.ones((10, 10), np.float32))
    r(np.zeros((10, 10), np.float32))
    assert np.allclose(r._prev, 0.5)  # one frame of "person gone" only halves the matte


class CountingSegmenter:
    def __init__(self):
        self.calls = 0
        self.fail = False

    def __call__(self, bgr, ts_ms):
        self.calls += 1
        if self.fail:
            raise RuntimeError("overloaded")
        return blob_mask()


def test_inference_rate_reuse_and_degradation():
    cfg = dict(config.load()["segmentation"], every_n_frames=2, mask_hold_ms=100)
    seg_model = CountingSegmenter()
    seg = Segmentation(cfg, lambda: seg_model)
    frame = np.zeros((120, 160, 3), np.uint8)
    for i in range(4):
        m = seg(frame, now_ns=i * 10 * MS)
    assert seg_model.calls == 2 and m[62, 72] > 0.9
    seg_model.fail = True
    assert seg(frame, now_ns=50 * MS)[6, 6] < 0.05       # failure: last mask held
    assert np.all(seg(frame, now_ns=500 * MS) == 1)       # held too long: pass-through


def test_missing_model_is_pass_through():
    seg = Segmentation(config.load()["segmentation"], lambda: (_ for _ in ()).throw(RuntimeError("no model")))
    assert not seg.available and "no model" in seg.error
    assert np.all(seg(np.zeros((4, 4, 3), np.uint8)) == 1)


@pytest.mark.skipif(models.weights_path("selfie_segmenter") is None, reason="weights not fetched")
def test_mediapipe_runs_on_cpu():
    s = MediaPipeSegmenter()
    out = s(np.zeros((720, 1280, 3), np.uint8), 0)
    s.close()
    assert out.shape == (720, 1280) and out.dtype == np.float32
