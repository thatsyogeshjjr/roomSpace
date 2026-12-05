"""Person extraction: MODNet portrait matting (MediaPipe selfie segmenter as fallback) + OpenCV matte
refinement (spec §9.2, FR-06).

Matting runs on its own thread and always returns the camera frame it was computed from together
with its matte, so the compositor never pairs a matte with a different (moved) frame: that mismatch
is what lets the real room show through at the person's edges. If no fresh matte exists the person is
hidden rather than shown with the real background (privacy beats completeness).
"""
import threading
import time

import cv2
import numpy as np

import models

MODEL_ID = "selfie_segmenter"
MODNET_ID = "modnet"
# matting and refinement work at this width; the soft matte is upsampled to the frame size
WORK_WIDTH = 640


class ModNetMatter:
    """MODNet (Apache-2.0) via onnxruntime CPU: soft portrait alpha in [0, 1], (H, W) float32."""

    def __init__(self, short_side=288, threads=6):
        path = models.weights_path(MODNET_ID)
        if path is None:
            raise RuntimeError(f"{MODNET_ID} weights not found; run: python -m models.fetch")
        import onnxruntime as ort
        opts = ort.SessionOptions()
        # matting runs beside the render/composite thread; an uncapped pool starves it
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.short_side = short_side
        self.name = "modnet"

    def __call__(self, bgr, ts_ms=None):
        h, w = bgr.shape[:2]
        s = self.short_side / min(h, w)
        size = (max(32, round(w * s / 32) * 32), max(32, round(h * s / 32) * 32))  # model needs /32 dims
        rgb = cv2.cvtColor(cv2.resize(bgr, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = (rgb.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None]
        alpha = self.session.run(None, {"input": x})[0][0, 0]
        return cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)


class MediaPipeSegmenter:
    """Adapter around mediapipe.tasks ImageSegmenter; raw person probability in [0, 1] (H, W) float32."""

    def __init__(self):
        path = models.weights_path(MODEL_ID)
        if path is None:
            raise RuntimeError(f"{MODEL_ID} weights not found; run: python -m models.fetch")
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self._mp = mp
        opts = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True, output_category_mask=False)
        self._seg = vision.ImageSegmenter.create_from_options(opts)
        self._last_ms = -1
        self.name = "mediapipe"

    def __call__(self, bgr, ts_ms):
        ts_ms = max(int(ts_ms), self._last_ms + 1)  # VIDEO mode needs strictly increasing timestamps
        self._last_ms = ts_ms
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = self._seg.segment_for_video(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), ts_ms)
        return res.confidence_masks[0].numpy_view()[..., 0].copy()

    def close(self):
        self._seg.close()


def default_factory(cfg):
    """MODNet when configured and fetched, else MediaPipe."""
    def make():
        if cfg.get("model", "modnet") == "modnet":
            try:
                return ModNetMatter(cfg.get("input_short_side", 288))
            except RuntimeError:
                pass
        return MediaPipeSegmenter()
    return make


class MaskRefiner:
    """Temporal smoothing, fragment/hole clean-up, edge choke and feathering."""

    def __init__(self, ema=0.6, feather_px=3, min_fragment_ratio=0.02, choke_px=2):
        self.ema, self.feather_px, self.min_fragment_ratio, self.choke_px = ema, feather_px, min_fragment_ratio, choke_px
        self._prev = None

    def reset(self):
        self._prev = None

    def __call__(self, raw):
        m = raw.astype(np.float32)
        if self._prev is not None and self._prev.shape == m.shape:
            # smooth growth only; shrink at once so a moving person leaves no see-through ghost of the real room
            m = np.where(m < self._prev, m, self.ema * m + (1 - self.ema) * self._prev)
        self._prev = m
        hard = (m > 0.5).astype(np.uint8)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        hard = cv2.morphologyEx(hard, cv2.MORPH_CLOSE, k)  # fill small holes
        n, labels, stats, _ = cv2.connectedComponentsWithStats(hard, connectivity=8)
        if n > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            keep = np.zeros(n, bool)
            keep[1:] = areas >= self.min_fragment_ratio * areas.max()  # drop isolated fragments
            hard = keep[labels].astype(np.uint8)
        # keep the model's soft values only near kept regions (hair/clothing edges), solid interior
        alpha = m * cv2.dilate(hard, k, iterations=2)
        alpha = np.maximum(alpha, cv2.erode(hard, k).astype(np.float32))
        if self.choke_px > 0:  # pull the edge inward: boundary pixels are the ones mixed with the real room
            alpha = cv2.erode(alpha, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self.choke_px + 1,) * 2))
        if self.feather_px > 0:
            ksz = self.feather_px * 2 + 1
            alpha = cv2.GaussianBlur(alpha, (ksz, ksz), 0)
        return np.clip(alpha, 0, 1)


class Segmentation:
    """Background matting worker with frame/matte pairing and graceful degradation (spec §15)."""

    def __init__(self, cfg, segmenter_factory=None, threaded=True):
        self.hold_ns = cfg["mask_hold_ms"] * 1e6
        self.refiner = MaskRefiner(cfg["ema"], cfg["feather_px"], cfg["min_fragment_ratio"], cfg.get("edge_choke_px", 2))
        self.error = None
        try:
            self.segmenter = (segmenter_factory or default_factory(cfg))()
        except Exception as e:  # noqa: BLE001 - no segmentation means no person layer, not a crash
            self.segmenter, self.error = None, str(e)
        self.model = getattr(self.segmenter, "name", "custom") if self.segmenter else None
        self.inference_ms = 0.0
        self._result = None          # (ts_ns, frame, alpha)
        self._pending = None         # (ts_ns, frame)
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self._thread = None
        self.threaded = threaded

    @property
    def available(self):
        return self.segmenter is not None

    def process(self, bgr, now_ns, valid=None):
        """Matte one frame synchronously and publish (ts, frame, alpha); `valid` masks letterbox bars."""
        h, w = bgr.shape[:2]
        t0 = time.perf_counter()
        try:
            small = bgr if w <= WORK_WIDTH else cv2.resize(bgr, (WORK_WIDTH, round(h * WORK_WIDTH / w)),
                                                           interpolation=cv2.INTER_AREA)
            mask = self.refiner(self.segmenter(small, now_ns / 1e6))
            alpha = mask if small is bgr else cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
            if valid is not None:
                alpha = alpha * valid
            with self._lock:
                self._result = (now_ns, bgr, alpha)
            self.error = None
        except Exception as e:  # noqa: BLE001
            self.error = str(e)
        self.inference_ms = (time.perf_counter() - t0) * 1000

    def _run(self):
        while True:
            self._wake.wait()
            self._wake.clear()
            with self._lock:
                job, self._pending = self._pending, None
            if job is not None:
                self.process(*job)

    def submit(self, bgr, now_ns, valid=None):
        """Offer the newest frame; the worker always mattes the latest one and skips stale ones."""
        if self.segmenter is None:
            return
        if not self.threaded:
            self.process(bgr, now_ns, valid)
            return
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="matting", daemon=True)
            self._thread.start()
        with self._lock:
            self._pending = (bgr, now_ns, valid)
        self._wake.set()

    def result(self, now_ns, shape=None):
        """(frame, alpha) of the newest matted frame, or None when there is no fresh, matching matte."""
        with self._lock:
            r = self._result
        if r is None or now_ns - r[0] > self.hold_ns or (shape is not None and r[1].shape != shape):
            return None
        return r[1], r[2]
