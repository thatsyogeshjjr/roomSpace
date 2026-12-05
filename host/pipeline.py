"""Live pipeline: frame + pose -> background render -> matting -> decontaminate -> colour match ->
relight by the room -> lens match -> composite + light wrap -> post-FX -> virtual camera + preview
(spec Fig. 5). Runs on its own thread at the configured rate; matting runs on its own worker."""
import threading
import time

import cv2
import numpy as np

from host import config
from host.compositing import ColourMatcher, composite, decontaminate, light_wrap, match_sharpness
from host.obs import VirtualCameraOutput
from host.postfx import PostFX
from host.relight import relight
from host.render import EnvironmentRenderer
from host.segmentation import Segmentation

# CPU overload ladder (spec §15): drop optional work before touching core compositing; the shared
# post-FX texture goes last because without it the person looks pasted on
DEGRADE_STEPS = ("full", "no relight", "no lens match", "post-fx blur only")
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
    def __init__(self, cfg, lib, inputs, segmenter_factory=None, camera_factory=None, threaded_matting=True):
        self.cfg, self.lib, self.inputs = cfg, lib, inputs
        v = cfg["video"]
        self.size, self.fps = (v["width"], v["height"]), v["fps"]
        seg_kw = {} if segmenter_factory is None else {"segmenter_factory": segmenter_factory}
        self.seg = Segmentation(cfg["segmentation"], threaded=threaded_matting, **seg_kw)
        self.look = dict(cfg["look"])
        self.colour = ColourMatcher(cfg["colour"]["strength"])
        self.colour_enabled = cfg["colour"]["enabled"]
        self.postfx = PostFX(cfg["postfx"])
        self._camera_factory = camera_factory
        self.output = VirtualCameraOutput(*self.size, self.fps, cfg["output"]["backend"], camera_factory)
        self.reference_path = config.ROOT / cfg["segmentation"].get("reference_photo", "person_reference.jpg")
        if self.reference_path.exists():
            try:
                self.set_reference(cv2.imread(str(self.reference_path)))
            except ValueError as e:
                self.seg.error = f"reference photo: {e}"
        self.motion, self._motion_prev = 0.0, None
        self.env_id, self.renderer, self.env_error = None, None, None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.preview_jpeg, self.frame_no = None, 0
        self.timings, self.out_fps = {}, 0.0
        self.degrade = 0
        self._over, self._under = 0, 0
        self._last_cam, self._last_cam_at = None, 0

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

    def set_reference(self, photo, save=False):
        """Learn how the person looks from a photo of them; `save` keeps it for the next start."""
        if photo is None:
            raise ValueError("not a readable image")
        self.seg.learn_reference(photo, str(self.reference_path))
        if save:
            cv2.imwrite(str(self.reference_path), photo)

    def _match_size(self, size):
        """Make the output (virtual camera, background, preview) the phone's frame size."""
        self.size = size
        was_on = self.output.active
        self.output.close()
        self.output = VirtualCameraOutput(*size, self.fps, self.cfg["output"]["backend"], self._camera_factory)
        if was_on:
            self.output.start()
        if self.env_id is not None:
            self.select(self.env_id)

    def _measure_motion(self, frame):
        """0-1 movement of the camera image (person or phone), fast attack and ~0.5 s decay."""
        g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.int16)
        if self._motion_prev is not None:
            diff = float(np.abs(g - self._motion_prev).mean()) / 255
            level = float(np.clip((diff - 0.01) / 0.06, 0, 1))  # below ~1 % change is sensor noise / JPEG
            self.motion = max(level, self.motion * 0.85)
        self._motion_prev = g

    def update_settings(self, body):
        if "postfx" in body:
            self.postfx.configure(**body["postfx"])
        if "colour" in body:
            self.colour_enabled = bool(body["colour"].get("enabled", self.colour_enabled))
            self.colour.strength = float(body["colour"].get("strength", self.colour.strength))
        if "look" in body:
            unknown = set(body["look"]) - set(self.look)
            if unknown:
                raise ValueError(f"unknown look settings {sorted(unknown)}")
            self.look.update(body["look"])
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

    def step(self, now_ns=None):
        now = time.monotonic_ns() if now_ns is None else now_ns
        w, h = self.size
        tm = {}
        t = time.perf_counter()
        got = self.inputs.frames.latest(now)
        if got is not None:
            self._last_cam, self._last_cam_at = got, now
            self._measure_motion(got[1])
            phone_size = got[1].shape[1::-1]
            if self.cfg["video"].get("match_phone") and phone_size != self.size:
                self._match_size(phone_size)
                w, h = self.size
        elif self._last_cam is not None and now - self._last_cam_at > CAMERA_HOLD_NS:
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

        lk = self.look
        if lk["dof_sigma"] > 0:  # the room is behind the focus plane: slightly defocused like a real lens
            bg = cv2.GaussianBlur(bg, (0, 0), lk["dof_sigma"])
        out = bg
        if got is not None:
            t = time.perf_counter()
            cam, valid = fit(got[1], w, h)
            self.seg.submit(cam, got[0], valid, now)
            tm["segment"] = time.perf_counter() - t
        res = self.seg.result(now, (h, w, 3)) if self._last_cam is not None else None
        if res is not None:  # matte + the exact frame it came from; no matte -> no person, never the real room
            t = time.perf_counter()
            cam, alpha = res
            # person-layer work only inside the person's bounding box (+margin for blurs)
            x, y, bw, bh = cv2.boundingRect((alpha > 0.002).astype(np.uint8))
            if bw and bh:
                m = 24
                x0, y0, x1, y1 = max(x - m, 0), max(y - m, 0), min(x + bw + m, w), min(y + bh + m, h)
                c, a, b = cam[y0:y1, x0:x1], alpha[y0:y1, x0:x1], bg[y0:y1, x0:x1]
                # grade at half size: the lens match softens the person to the room's sharpness anyway,
                # so the detail lost here would be blurred away (composite still uses the full matte)
                full = c.shape[1::-1]
                half = lambda im: cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                c, a, b = half(c), half(a), half(b)
                if lk["decontaminate"]:
                    c = decontaminate(c, a)
                if self.colour_enabled:
                    c = self.colour(c, a, b)  # grade toward the room right behind the person
                if renderer is not None and self.degrade < 1:
                    c = relight(c, a, renderer.cam_to_room(rot), renderer.room_light(trans), lk["relight"])
                if lk["match_sharpness"] and self.degrade < 2:
                    c = match_sharpness(c, a, b)
                c = cv2.resize(c, full, interpolation=cv2.INTER_LINEAR)
                # blend and light wrap only touch pixels inside the box (alpha is 0 outside it)
                a, b = alpha[y0:y1, x0:x1], bg[y0:y1, x0:x1]
                roi = composite(c, b, a)
                if self.degrade < 2:
                    roi = light_wrap(roi, a, b, lk["light_wrap"])
                out = bg.copy()
                out[y0:y1, x0:x1] = roi
            tm["composite"] = time.perf_counter() - t
        t = time.perf_counter()
        if self.degrade < 3:
            out = self.postfx.apply(out, now / 1e9, self.motion)  # after compositing: one shared texture (spec §11)
        elif self.postfx.cfg["enabled"]:  # overloaded: keep the shared lens softness (and its motion smear)
            sigma = self.postfx.cfg.get("blur", 0) + self.postfx.cfg.get("motion_blur", 0) * self.motion
            if sigma > 0.3:
                out = cv2.GaussianBlur(out, (0, 0), sigma)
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
            "segmentation": {"available": self.seg.available, "model": self.seg.model, "error": self.seg.error,
                             "inference_ms": round(self.seg.inference_ms, 1), "frozen": self.seg.frozen,
                             "face_guard": None if self.seg.guard is None else
                             ("learnt from photo" if self.seg.guard.template is not None else "face only")},
            "output_size": list(self.size), "motion": round(self.motion, 2),
            "look": self.look,
            "virtual_camera": self.output.status(),
            "postfx": self.postfx.status(), "colour": {"enabled": self.colour_enabled, "strength": self.colour.strength},
            "degrade": DEGRADE_STEPS[self.degrade], "fps": round(self.out_fps, 1), "timings_ms": self.timings,
        }
