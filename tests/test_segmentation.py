import time

import cv2
import numpy as np
import pytest

import models
from host import config
from host.segmentation import MAX_REJECTS, HeadGuard, MaskRefiner, MediaPipeSegmenter, ModNetMatter, Segmentation, _openvino_gpu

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


def test_refiner_shrinks_at_once_and_smooths_growth():
    r = MaskRefiner(ema=0.5, feather_px=0, choke_px=0)
    r(np.ones((10, 10), np.float32))
    r(np.zeros((10, 10), np.float32))
    assert np.allclose(r._prev, 0.0)  # person moved away: no see-through ghost of the real room
    r(np.ones((10, 10), np.float32))
    assert np.allclose(r._prev, 0.5)  # growth is eased against flicker


class CountingSegmenter:
    def __init__(self):
        self.calls = 0
        self.fail = False

    def __call__(self, bgr, ts_ms):
        self.calls += 1
        if self.fail:
            raise RuntimeError("overloaded")
        return blob_mask()


def test_matte_is_paired_with_its_frame_and_expires():
    cfg = dict(config.load()["segmentation"], mask_hold_ms=100)
    seg_model = CountingSegmenter()
    seg = Segmentation(cfg, lambda: seg_model, threaded=False)
    frame = np.zeros((120, 160, 3), np.uint8)
    seg.submit(frame, 10 * MS)
    got, alpha = seg.result(20 * MS, frame.shape)
    assert got is frame and alpha[62, 72] > 0.9 and alpha[6, 6] < 0.05
    seg_model.fail = True
    seg.submit(np.ones_like(frame), 50 * MS)
    got, _ = seg.result(60 * MS, frame.shape)
    assert got is frame                                     # failure: last frame+matte pair held
    assert seg.result(500 * MS, frame.shape) is None        # too old: hide the person, never show the raw room


def test_letterbox_bars_never_matte():
    seg = Segmentation(config.load()["segmentation"], lambda: lambda bgr, ts: np.ones(bgr.shape[:2], np.float32), threaded=False)
    valid = np.zeros((120, 160), np.float32)
    valid[:, 40:120] = 1
    seg.submit(np.zeros((120, 160, 3), np.uint8), 0, valid)
    assert seg.result(0)[1][:, :30].max() == 0


def test_threaded_worker_publishes():
    seg = Segmentation(config.load()["segmentation"], CountingSegmenter)
    seg.submit(np.zeros((120, 160, 3), np.uint8), time.monotonic_ns())
    for _ in range(100):
        if seg.result(time.monotonic_ns()) is not None:
            break
        time.sleep(0.01)
    assert seg.result(time.monotonic_ns()) is not None


def test_missing_model_hides_person():
    seg = Segmentation(config.load()["segmentation"], lambda: (_ for _ in ()).throw(RuntimeError("no model")))
    assert not seg.available and "no model" in seg.error
    seg.submit(np.zeros((4, 4, 3), np.uint8), 0)
    assert seg.result(0) is None


@pytest.mark.skipif(models.weights_path("selfie_segmenter") is None, reason="weights not fetched")
def test_mediapipe_runs_on_cpu():
    s = MediaPipeSegmenter()
    out = s(np.zeros((720, 1280, 3), np.uint8), 0)
    s.close()
    assert out.shape == (720, 1280) and out.dtype == np.float32


@pytest.mark.skipif(models.weights_path("modnet") is None, reason="weights not fetched")
def test_modnet_runs_on_cpu():
    m = ModNetMatter(device="cpu")
    out = m(np.zeros((360, 640, 3), np.uint8))
    assert m.device == "cpu" and out.shape == (360, 640) and out.dtype == np.float32 and 0 <= out.min() and out.max() <= 1


@pytest.mark.skipif(models.weights_path("modnet") is None or _openvino_gpu() is None, reason="no weights or Intel GPU")
def test_modnet_gpu_matches_cpu(pano):
    img = cv2.resize(cv2.imread(str(pano)), (640, 320))
    cpu, gpu = ModNetMatter(device="cpu"), ModNetMatter(device="gpu", gpu_short_side=288)
    assert gpu.device == "gpu"
    a, b = cpu(img), gpu(img)
    # FP16 on the iGPU: a few ambiguous pixels differ, person/background decisions agree
    assert np.abs(a - b).mean() < 0.005 and ((a > 0.5) == (b > 0.5)).mean() > 0.99


def test_slow_network_does_not_expire_the_matte():
    seg = Segmentation(dict(config.load()["segmentation"], mask_hold_ms=100), CountingSegmenter, threaded=False)
    frame = np.zeros((120, 160, 3), np.uint8)
    seg.submit(frame, 0, submitted_ns=900 * MS)   # captured long ago, handed to matting just now
    assert seg.result(950 * MS) is not None


def test_single_model_misses_keep_the_last_good_person():
    model = CountingSegmenter()
    seg = Segmentation(config.load()["segmentation"], lambda: model, threaded=False)
    good = np.zeros((120, 160, 3), np.uint8)
    seg.submit(good, 0)
    blank = lambda bgr, ts: np.zeros(bgr.shape[:2], np.float32)
    seg.segmenter = blank                                  # model suddenly sees nobody
    for i in range(1, MAX_REJECTS + 1):
        seg.submit(np.ones_like(good), i * MS)
        assert seg.result(i * MS)[0] is good               # misses discarded: no blink
    seg.submit(np.ones_like(good), 5000 * MS)
    got, alpha = seg.result(5000 * MS)
    assert got is good and alpha.max() > 0.9 and seg.frozen  # nobody in view: frozen on the last frame with them
    seg.segmenter = model                                  # back in view: live again
    seg.submit(np.ones_like(good), 5001 * MS)
    assert seg.result(5001 * MS)[0] is not good and not seg.frozen


@pytest.mark.skipif(models.weights_path("yunet") is None, reason="weights not fetched")
def test_head_guard_keeps_face_and_learnt_hair():
    blue, hair, skin = (255, 0, 0), (30, 40, 90), (120, 150, 200)
    img = np.full((200, 200, 3), blue, np.uint8)
    img[35:80, 70:130] = hair
    cv2.ellipse(img, (100, 101), (24, 36), 0, 0, 360, skin, -1)
    g = HeadGuard()
    g.faces = lambda bgr: [(80.0, 80.0, 40.0, 50.0)]       # detector stub: face box below the hair
    raw = np.zeros((200, 200), np.float32)                 # the matting model lost the whole head
    out = g(img, raw)
    assert out[100, 100] == 1 and out[50, 100] == 0        # face kept; hair unknown without a reference
    g.learn(img, (img != blue).any(2).astype(np.float32))  # reference photo of the same person
    out = g(img, raw)
    assert out[50, 100] > 0.5                              # their hair is now kept too
    assert out[30, 50] < 0.1                               # room colours next to the head are not
