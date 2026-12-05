"""Live pipeline: frame + pose -> background render -> segmentation -> colour match -> composite ->
post-FX -> virtual camera + preview (spec Fig. 5). Runs on its own thread at the configured rate."""
import threading
import time

import cv2
import numpy as np

from host.compositing import ColourMatcher, composite
from host.obs import VirtualCameraOutput
from host.postfx import PostFX
from host.render import EnvironmentRenderer
from host.segmentation import Segmentation

# CPU overload ladder (spec §15): drop optional work before touching core compositing
DEGRADE_STEPS = ("full", "no post-fx", "no colour match", "segment every 4th frame")
CAMERA_HOLD_NS = 500e6


def fit(frame, width, height):
    """Letterbox a camera frame into the output size; returns (canvas, valid-area mask)."""
    h, w = frame.shape[:2]
    s = min(width / w, height / h)
    nw, nh = int(w * s), int(h * s)
    x, y = (width - nw) // 2, (height - nh) // 2
    canvas = np.zeros((height, width, 3), np.uint8)
    canvas[y:y + nh, x:x + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    valid = np.zeros((height, width), np.float32)
    valid[y:y + nh, x:x + nw] = 1
    return canvas, valid


class Pipeline:
    def __init__(self, cfg, lib, inputs, segmenter_factory=None, camera_factory=None):
        self.cfg, self.lib, self.inputs = cfg, lib, inputs
        v = cfg["video"]
        self.size, self.fps = (v["width"], v["height"]), v["fps"]
        seg_kw = {} if segmenter_factory is None else {"segmenter_factory": segmenter_factory}
        self.seg = Segmentation(cfg["segmentation"], **seg_kw)
        self.colour = ColourMatcher(cfg["colour"]["strength"])
        self.colour_enabled = cfg["colour"]["enabled"]
        self.postfx = PostFX(cfg["postfx"])
        self.output = VirtualCameraOutput(*self.size, self.fps, cfg["output"]["backend"], camera_factory)
        self.env_id, self.renderer, self.env_error = None, None, None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.preview_jpeg, self.frame_no = None, 0
        self.timings, self.out_fps = {}, 0.0
        self.degrade = 0
        self._over, self._under = 0, 0
        self._last_cam = None

    # --- control -----------------------------------------------------------------------------
    def select(self, env_id):
        """Load an environment's live renderer; a broken package keeps the previous one (spec §15)."""
        if env_id is None:
            with self._lock:
                self.env_id, self.renderer = None, None
            return
        r = self.cfg["render"]
        try:
            renderer = EnvironmentRenderer(self.lib.path(env_id), *self.size, r["fov_deg"], r["render_scale"])
        except Exception as e:  # noqa: BLE001
            self.env_error = f"{env_id}: {e}"
            return
        with self._lock:
            self.env_id, self.renderer, self.env_error = env_id, renderer, None

    def update_settings(self, body):
        if "postfx" in body:
            self.postfx.configure(**body["postfx"])
        if "colour" in body:
            self.colour_enabled = bool(body["colour"].get("enabled", self.colour_enabled))
            self.colour.strength = float(body["colour"].get("strength", self.colour.strength))
        if "render" in body:
            p = self.inputs.poses
            p.movement_scale = float(body["render"].get("movement_scale", p.movement_scale))
            p.parallax_scale = float(body["render"].get("parallax_scale", p.parallax_scale))

    def start(self):
        if self.cfg["output"]["virtual_camera"]:
            self.output.start()
        default = self.lib.default()
        if default and self.lib.manifest(default)["status"] == "ready":
            self.select(default)
        self._thread = threading.Thread(target=self._run, name="pipeline", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        self.output.close()

    # --- frame loop --------------------------------------------------------------------------
    def _run(self):
        period = 1.0 / self.fps
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                self.step()
            except Exception as e:  # noqa: BLE001 - one bad frame must not kill the virtual camera
                self.env_error = f"frame error: {e}"
            spent = time.perf_counter() - t0
            self._adapt(spent, period)
            self.out_fps = 0.9 * self.out_fps + 0.1 / max(spent, period)
            self._stop.wait(max(0.0, period - spent))

    def _adapt(self, spent, period):
        if spent > period * 1.05:
            self._over, self._under = self._over + 1, 0
        elif spent < period * 0.6:
            self._under, self._over = self._under + 1, 0
        if self._over >= 15 and self.degrade < len(DEGRADE_STEPS) - 1:
            self.degrade, self._over = self.degrade + 1, 0
        elif self._under >= 90 and self.degrade > 0:
            self.degrade, self._under = self.degrade - 1, 0
        self.seg.set_every_n(4 if self.degrade >= 3 else self.cfg["segmentation"]["every_n_frames"])

    def step(self, now_ns=None):
        now = time.monotonic_ns() if now_ns is None else now_ns
        w, h = self.size
        tm = {}
        t = time.perf_counter()
        got = self.inputs.frames.latest(now)
        if got is not None:
            self._last_cam = got
        elif self._last_cam is not None and now - self._last_cam[0] > CAMERA_HOLD_NS:
            self._last_cam = None  # camera gone: show the environment alone
        pose_ts = self._last_cam[0] if self._last_cam else now
        rot, trans = self.inputs.poses.at(pose_ts)
        with self._lock:
            renderer = self.renderer
        if renderer is not None:
            bg = renderer.render(rot, trans)
        else:
            bg = np.full((h, w, 3), 48, np.uint8)
        tm["render"] = time.perf_counter() - t

        out = bg
        if self._last_cam is not None:
            t = time.perf_counter()
            cam, valid = fit(self._last_cam[1], w, h)
            alpha = self.seg(cam, now) * valid
            tm["segment"] = time.perf_counter() - t
            t = time.perf_counter()
            if self.colour_enabled and self.degrade < 2:
                cam = self.colour(cam, alpha, bg)
            out = composite(cam, bg, alpha)
            tm["composite"] = time.perf_counter() - t
        if self.degrade < 1:
            t = time.perf_counter()
            out = self.postfx.apply(out, now / 1e9)  # after compositing: one shared texture (spec §11)
            tm["postfx"] = time.perf_counter() - t
        t = time.perf_counter()
        self.output.send(out)
        self.preview_jpeg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        self.frame_no += 1
        tm["output"] = time.perf_counter() - t
        self.timings = {k: round(v * 1000, 1) for k, v in tm.items()}
        return out

    def status(self):
        ph = self.inputs.phone
        return {
            "environment": self.env_id, "environment_error": self.env_error,
            "camera": "live" if self._last_cam is not None else "none",
            "phone": {k: ph[k] for k in ("connected", "device", "pose_source", "frames", "poses", "rejected")},
            "tracking": self.inputs.poses.state, "dropped_frames": self.inputs.frames.dropped,
            "segmentation": {"available": self.seg.available, "error": self.seg.error,
                             "every_n": self.seg.every_n, "inference_ms": round(self.seg.inference_ms, 1)},
            "virtual_camera": self.output.status(),
            "postfx": self.postfx.status(), "colour": {"enabled": self.colour_enabled, "strength": self.colour.strength},
            "degrade": DEGRADE_STEPS[self.degrade], "fps": round(self.out_fps, 1), "timings_ms": self.timings,
        }
