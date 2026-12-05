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
FACE_ID = "yunet"
# matting and refinement work at this width; the soft matte is upsampled to the frame size
WORK_WIDTH = 640
DROPOUT_RATIO = 0.35   # matte coverage below this share of the running average counts as a model miss
MAX_REJECTS = 6        # ~0.5 s of misses in a row, then accept that the person really left
ABSENT_RATIO = 0.002   # matte coverage below this: nobody in frame -> freeze on the last frame with the person
FACE_HOLD = 5          # frames a lost face box is kept (head turns, motion blur)
HEAD_BOX = (-0.9, -1.1, 2.8, 2.6)  # head+hair region around a face box (x, y, w, h in face-box units)
TEMPLATE = (64, 64)
COLOUR_BINS = 8 * 16 * 16  # Lab head colour model (L 8, a 16, b 16 bins)


def _colour_bin(bgr):
    """Lab colour bin per pixel: hue is noise on grey/black hair; grey hair vs a white wall differ in L.
    (numpy lookup: cv2.calcBackProject returns zeros for 3-channel Lab in OpenCV 5.1.)"""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab).astype(np.int32)
    return ((lab[..., 0] >> 5) * 16 + (lab[..., 1] >> 4)) * 16 + (lab[..., 2] >> 4)


def _colour_hist(bins, mask):
    h = np.bincount(bins[mask], minlength=COLOUR_BINS).astype(np.float32)
    return h / max(h.sum(), 1)


def _openvino_gpu():
    """OpenVINO Core when an Intel GPU (e.g. Iris Xe) is usable, else None. Optional: CPU is the baseline."""
    try:
        import openvino as ov
        core = ov.Core()
        return core if "GPU" in core.available_devices else None
    except Exception:  # noqa: BLE001 - package missing or driver problem: stay on CPU
        return None


class ModNetMatter:
    """MODNet (Apache-2.0): soft portrait alpha in [0, 1], (H, W) float32.

    Runs on the Intel iGPU through OpenVINO when available (MODNet 288p: ~24 ms there vs ~62 ms on CPU,
    and the CPU stays free for compositing), so a larger, more reliable input fits; otherwise
    onnxruntime on CPU (spec §5.1-7: GPU optional, CPU path required)."""

    def __init__(self, short_side=288, threads=4, device="auto", gpu_short_side=384):
        path = models.weights_path(MODNET_ID)
        if path is None:
            raise RuntimeError(f"{MODNET_ID} weights not found; run: python -m models.fetch")
        self.path, self.name = path, "modnet"
        self._core = _openvino_gpu() if device in ("auto", "gpu") else None
        self._compiled = {}
        if self._core is not None:
            self.device, self.short_side = "gpu", gpu_short_side
            # GPU kernels compile once and are cached on disk; warm up the usual 16:9 work size now so
            # the first seconds of a call do not run without a matte
            self._core.set_property({"CACHE_DIR": str(models.WEIGHTS / "openvino_cache")})
            self(np.zeros((360, WORK_WIDTH, 3), np.uint8))
        else:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            # matting runs beside the render/composite thread; an uncapped pool starves it
            opts.intra_op_num_threads = threads
            self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
            self.device, self.short_side = "cpu", short_side

    def _infer(self, x):
        if self.device == "cpu":
            return self.session.run(None, {"input": x})[0]
        req = self._compiled.get(x.shape)
        if req is None:  # static shapes compile once per frame size; GPU dynamic shapes are slow
            m = self._core.read_model(str(self.path))
            m.reshape({"input": list(x.shape)})
            req = self._compiled[x.shape] = self._core.compile_model(m, "GPU", {"PERFORMANCE_HINT": "LATENCY"}).create_infer_request()
        req.infer({0: x})
        return req.get_output_tensor(0).data

    def __call__(self, bgr, ts_ms=None):
        h, w = bgr.shape[:2]
        s = self.short_side / min(h, w)
        size = (max(32, round(w * s / 32) * 32), max(32, round(h * s / 32) * 32))  # model needs /32 dims
        rgb = cv2.cvtColor(cv2.resize(bgr, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = np.ascontiguousarray((rgb.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None])
        alpha = np.array(self._infer(x)[0, 0], np.float32)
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
                return ModNetMatter(cfg.get("input_short_side", 288), device=cfg.get("device", "auto"),
                                    gpu_short_side=cfg.get("gpu_input_short_side", 384))
            except RuntimeError:
                pass
        return MediaPipeSegmenter()
    return make


class HeadGuard:
    """Keeps the whole face in the matte: matting models drop dark hair, glasses rims or a shadowed cheek,
    a face detector does not. With a reference photo of the person it also learns their own head/hair
    silhouette and colours, and keeps head-region pixels that match both."""

    def __init__(self):
        path = models.weights_path(FACE_ID)
        if path is None:
            raise RuntimeError(f"{FACE_ID} weights not found; run: python -m models.fetch")
        self._det = cv2.FaceDetectorYN.create(str(path), "", (320, 320), 0.7)
        self.template, self.hist = None, None
        self._faces, self._miss = [], 0

    def faces(self, bgr):
        h, w = bgr.shape[:2]
        s = min(1.0, 320 / w)  # a call-sized face is still ~40 px at 320 wide; detection cost drops ~4x
        small = bgr if s == 1 else cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        self._det.setInputSize(small.shape[1::-1])
        _, f = self._det.detect(small)
        return [] if f is None else [tuple(float(v) / s for v in r[:4]) for r in f]

    @staticmethod
    def _head(face):
        x, y, fw, fh = face
        bx, by, bw, bh = HEAD_BOX
        return int(x + bx * fw), int(y + by * fh), max(int(bw * fw), 1), max(int(bh * fh), 1)

    def learn(self, photo, alpha):
        """Remember the head silhouette (in face-box units) and hair/skin colours from a reference photo."""
        faces = self.faces(photo)
        if not faces:
            raise ValueError("no face found in the reference photo")
        x, y, w, h = self._head(max(faces, key=lambda f: f[2] * f[3]))
        centre = (x + w / 2, y + h / 2)
        crop = cv2.getRectSubPix(alpha.astype(np.float32), (w, h), centre)
        self.hist = _colour_hist(_colour_bin(cv2.getRectSubPix(photo, (w, h), centre)), crop > 0.5)
        self.template = cv2.resize(crop, TEMPLATE, interpolation=cv2.INTER_AREA)

    def __call__(self, bgr, raw):
        """raw: person probability at bgr's size; returns it with the face (and learnt head) filled in."""
        faces = self.faces(bgr)
        if faces:
            self._faces, self._miss = faces, 0
        elif self._miss < FACE_HOLD:
            self._miss, faces = self._miss + 1, self._faces
        out = raw.astype(np.float32, copy=True)
        H, W = out.shape
        for f in faces:
            x, y, fw, fh = f
            face = np.zeros((H, W), np.uint8)  # the detector box runs hairline to chin: stay inside it
            cv2.ellipse(face, (int(x + fw / 2), int(y + 0.5 * fh)), (int(0.42 * fw), int(0.5 * fh)), 0, 0, 360, 1, -1)
            out = np.maximum(out, face)
            if self.template is None:
                continue
            hx, hy, hw, hh = self._head(f)
            x0, y0, x1, y1 = max(hx, 0), max(hy, 0), min(hx + hw, W), min(hy + hh, H)
            if x1 <= x0 or y1 <= y0:
                continue
            shape = cv2.resize(self.template, (hw, hh))[y0 - hy:y1 - hy, x0 - hx:x1 - hx]
            bins = _colour_bin(bgr[y0:y1, x0:x1])
            # colours of the real room right around this head now: matte says background, photo says no head
            room_hist = _colour_hist(bins, (raw[y0:y1, x0:x1] < 0.2) & (shape < 0.1))
            # keep a pixel only where its colour is likelier on the person than in the room beside them:
            # the learnt shape alone would keep room pixels where the hair is styled differently today
            ratio = self.hist / (self.hist + room_hist + 1e-6)  # 0.5: equally likely person or room
            ratio = np.clip((ratio - 0.35) / 0.3, 0, 1).astype(np.float32)
            like = cv2.GaussianBlur(ratio[bins], (0, 0), 2)
            out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], shape * like)
        return out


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
        if getattr(self.segmenter, "device", None):
            self.model += f" ({self.segmenter.device})"
        self.inference_ms = 0.0
        self.guard = None
        if self.segmenter is not None and cfg.get("face_guard", True):
            try:
                self.guard = HeadGuard()
            except RuntimeError:
                pass  # no face weights: matte as before
        self.reference = None        # path of the learnt reference photo
        self.frozen = False
        self._model_lock = threading.Lock()  # the worker and a reference-photo upload share one model
        self._result = None          # (submitted_ns, frame, alpha)
        self._pending = None         # (frame, ts_ns, valid, submitted_ns)
        self._coverage = None        # running person coverage, for the dropout guard
        self._rejects = 0
        self.rejected = 0
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self._thread = None
        self.threaded = threaded

    @property
    def available(self):
        return self.segmenter is not None

    def _dropout(self, raw):
        """True when a matte suddenly sees far less person than recent ones: a model miss (blur, low light),
        not the person leaving. Up to MAX_REJECTS in a row are discarded, so the last good frame+matte pair
        stays up instead of the person blinking out; a real exit is accepted after that."""
        cov = float((raw > 0.5).mean())
        if self._coverage and cov < DROPOUT_RATIO * self._coverage and self._rejects < MAX_REJECTS:
            self._rejects += 1
            self.rejected += 1
            return True
        self._rejects = 0
        self._coverage = cov if not self._coverage else 0.8 * self._coverage + 0.2 * cov
        return False

    def learn_reference(self, photo, path=None):
        """Teach the head guard how this person looks from a photo of them (raises ValueError if unusable)."""
        if self.guard is None:
            raise ValueError("face guard unavailable (run: python -m models.fetch)")
        h, w = photo.shape[:2]
        small = photo if w <= WORK_WIDTH else cv2.resize(photo, (WORK_WIDTH, round(h * WORK_WIDTH / w)),
                                                         interpolation=cv2.INTER_AREA)
        with self._model_lock:
            self.guard.learn(small, self.segmenter(small, time.monotonic_ns() / 1e6))
        self.reference = path

    def process(self, bgr, now_ns, valid=None, submitted_ns=None):
        """Matte one frame synchronously and publish (frame, alpha); `valid` masks letterbox bars.
        Freshness is judged by `submitted_ns` (host time), not the frame's capture time."""
        h, w = bgr.shape[:2]
        t0 = time.perf_counter()
        stamp = now_ns if submitted_ns is None else submitted_ns
        try:
            small = bgr if w <= WORK_WIDTH else cv2.resize(bgr, (WORK_WIDTH, round(h * WORK_WIDTH / w)),
                                                           interpolation=cv2.INTER_AREA)
            with self._model_lock:
                raw = self.segmenter(small, now_ns / 1e6)
                if self.guard is not None:
                    raw = self.guard(small, raw)
            if valid is not None:
                raw = raw * cv2.resize(valid, raw.shape[1::-1], interpolation=cv2.INTER_NEAREST)
            if float((raw > 0.5).mean()) < ABSENT_RATIO:
                with self._lock:  # nobody in frame: keep showing the last frame that had the person
                    if self._result is not None:
                        self._result = (stamp,) + self._result[1:]
                        self.frozen = True
                        return
            if self._dropout(raw):
                return
            mask = self.refiner(raw)
            alpha = mask if small is bgr else cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
            if valid is not None:
                alpha = alpha * valid
            with self._lock:
                self._result = (stamp, bgr, alpha)
                self.frozen = False
            self.error = None
        except Exception as e:  # noqa: BLE001
            self.error = str(e)
        finally:
            self.inference_ms = (time.perf_counter() - t0) * 1000

    def _run(self):
        while True:
            self._wake.wait()
            self._wake.clear()
            with self._lock:
                job, self._pending = self._pending, None
            if job is not None:
                self.process(*job)

    def submit(self, bgr, now_ns, valid=None, submitted_ns=None):
        """Offer the newest frame; the worker always mattes the latest one and skips stale ones."""
        if self.segmenter is None:
            return
        if not self.threaded:
            self.process(bgr, now_ns, valid, submitted_ns)
            return
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="matting", daemon=True)
            self._thread.start()
        with self._lock:
            self._pending = (bgr, now_ns, valid, submitted_ns)
        self._wake.set()

    def result(self, now_ns, shape=None):
        """(frame, alpha) of the newest matted frame, or None when there is no fresh, matching matte."""
        with self._lock:
            r = self._result
        if r is None or now_ns - r[0] > self.hold_ns or (shape is not None and r[1].shape != shape):
            return None
        return r[1], r[2]
