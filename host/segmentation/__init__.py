"""Person extraction: MediaPipe selfie segmenter + OpenCV mask refinement (spec §9.2, FR-06).

Inference may run below the output frame rate; the refined mask is reused between inferences and,
if inference fails, kept for mask_hold_ms before falling back to a full-frame (pass-through) mask.
"""
import time

import cv2
import numpy as np

import models

MODEL_ID = "selfie_segmenter"
# the model sees 256x256 anyway; segmenting and refining at this width and upsampling the soft mask
# costs far less than working at 720p
WORK_WIDTH = 640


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

    def __call__(self, bgr, ts_ms):
        ts_ms = max(int(ts_ms), self._last_ms + 1)  # VIDEO mode needs strictly increasing timestamps
        self._last_ms = ts_ms
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = self._seg.segment_for_video(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), ts_ms)
        return res.confidence_masks[0].numpy_view()[..., 0].copy()

    def close(self):
        self._seg.close()


class MaskRefiner:
    """Temporal smoothing, fragment/hole clean-up and edge feathering."""

    def __init__(self, ema=0.6, feather_px=5, min_fragment_ratio=0.02):
        self.ema, self.feather_px, self.min_fragment_ratio = ema, feather_px, min_fragment_ratio
        self._prev = None

    def reset(self):
        self._prev = None

    def __call__(self, raw):
        m = raw.astype(np.float32)
        if self._prev is not None and self._prev.shape == m.shape:
            # temporal EMA against flicker; weight on the new mask keeps motion responsive
            m = self.ema * m + (1 - self.ema) * self._prev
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
        if self.feather_px > 0:
            ksz = self.feather_px * 2 + 1
            alpha = cv2.GaussianBlur(alpha, (ksz, ksz), 0)
        return np.clip(alpha, 0, 1)


class Segmentation:
    """Runs the segmenter every N frames, refines, and degrades gracefully (spec §15)."""

    def __init__(self, cfg, segmenter_factory=MediaPipeSegmenter):
        self.every_n = max(1, cfg["every_n_frames"])
        self.hold_ns = cfg["mask_hold_ms"] * 1e6
        self.refiner = MaskRefiner(cfg["ema"], cfg["feather_px"], cfg["min_fragment_ratio"])
        self.error = None
        try:
            self.segmenter = segmenter_factory()
        except Exception as e:  # noqa: BLE001 - no segmentation means pass-through video, not a crash
            self.segmenter, self.error = None, str(e)
        self._n = 0
        self._mask = None
        self._mask_ns = 0
        self.inference_ms = 0.0

    @property
    def available(self):
        return self.segmenter is not None

    def set_every_n(self, n):
        self.every_n = max(1, int(n))

    def __call__(self, bgr, now_ns=None):
        now = time.monotonic_ns() if now_ns is None else now_ns
        h, w = bgr.shape[:2]
        due = self._mask is None or self._n % self.every_n == 0 or self._mask.shape != (h, w)
        self._n += 1
        if self.segmenter is not None and due:
            try:
                t0 = time.perf_counter()
                small = bgr if w <= WORK_WIDTH else cv2.resize(bgr, (WORK_WIDTH, round(h * WORK_WIDTH / w)),
                                                               interpolation=cv2.INTER_AREA)
                mask = self.refiner(self.segmenter(small, now / 1e6))
                self._mask = mask if small is bgr else cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
                self.inference_ms = (time.perf_counter() - t0) * 1000
                self._mask_ns = now
                self.error = None
            except Exception as e:  # noqa: BLE001
                self.error = str(e)
        if self._mask is not None and self._mask.shape == (h, w) and now - self._mask_ns <= self.hold_ns:
            return self._mask
        return np.ones((h, w), np.float32)  # pass-through: show the camera rather than a broken matte
