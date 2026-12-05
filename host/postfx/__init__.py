"""Stochastic signal-texture finishing (spec §11, FR-09).

A purely stylistic, locally generated effect applied to the final composite. It is NOT network-aware
and does not simulate packet loss or radio conditions. Every effect is an existing OpenCV operation;
this module only schedules them with a seeded, temporally correlated event model.
"""
import cv2
import numpy as np

NOISE_BANK = 8
MOTION_KERNELS = {n: np.full((1, n), 1.0 / n, np.float32) for n in (3, 5, 7, 9)}


class _OU:
    """Ornstein-Uhlenbeck process: smooth, mean-reverting random variation."""

    def __init__(self, rng, mean, theta, sigma, lo, hi):
        self.rng, self.mean, self.theta, self.sigma, self.lo, self.hi = rng, mean, theta, sigma, lo, hi
        self.x = mean

    def step(self, dt):
        self.x += self.theta * (self.mean - self.x) * dt + self.sigma * np.sqrt(dt) * self.rng.normal()
        self.x = float(np.clip(self.x, self.lo, self.hi))
        return self.x


class PostFX:
    def __init__(self, cfg):
        self.cfg = dict(cfg)
        self.reset()

    def configure(self, **kw):
        reseed = "seed" in kw and kw["seed"] != self.cfg.get("seed")
        self.cfg.update(kw)
        if reseed:
            self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.cfg["seed"])
        self._grain = _OU(self.rng, 1.0, 0.6, 0.35, 0.3, 2.0)
        self._soft = _OU(self.rng, 0.15, 0.4, 0.25, 0.0, 0.8)   # baseline sharpness variation (blur sigma)
        self._t = None
        self._next = {}
        self.events = []        # active/recent events: dicts with kind, start, dur, rec
        self.log = []           # every event ever started (for tests and the status panel)
        self._bank = None

    # --- event model -------------------------------------------------------------------------
    def _gap(self, kind):
        rate = max(self.cfg["event_rate"], 1e-3)
        if kind == "dip":
            return self.rng.uniform(*self.cfg["dip_interval_s"]) / rate
        return self.rng.exponential({"blur": 6.0, "compression": 9.0}[kind]) / rate

    def _start(self, kind, t):
        ms = {"blur": self.cfg["blur_event_ms"], "compression": self.cfg["compression_event_ms"],
              "dip": [250, 600]}[kind]
        ev = {"kind": kind, "start": t, "dur": self.rng.uniform(*ms) / 1000,
              "rec": self.rng.uniform(*self.cfg["recovery_ms"]) / 1000 if kind == "dip" else 0.0,
              "motion": kind == "blur" and self.rng.random() < 0.5,
              "motion_len": int(self.rng.choice(list(MOTION_KERNELS)))}
        self.events.append(ev)
        self.log.append(ev)

    @staticmethod
    def _envelope(ev, t):
        x = t - ev["start"]
        if x < 0:
            return 0.0
        if ev["kind"] != "dip":
            return float(np.sin(np.pi * x / ev["dur"])) if x < ev["dur"] else 0.0
        if x < ev["dur"]:
            return 1.0
        return max(0.0, 1.0 - (x - ev["dur"]) / ev["rec"])  # gradual recovery

    def _advance(self, t):
        if self._t is None:
            self._t = t
            self._next = {k: t + self._gap(k) for k in ("blur", "compression", "dip")}
        dt = float(np.clip(t - self._t, 0, 0.25))
        self._t = t
        for k in self._next:
            if t >= self._next[k]:
                self._start(k, t)
                self._next[k] = t + self._gap(k)
        self.events = [e for e in self.events if t - e["start"] < e["dur"] + e["rec"]]
        return dt

    # --- rendering ---------------------------------------------------------------------------
    def _noise(self, shape):
        if self._bank is None or self._bank[0][0].shape != shape:
            h, w = shape[:2]
            luma = [np.repeat(self.rng.normal(0, 32, (h, w, 1)).astype(np.int16), 3, 2) for _ in range(NOISE_BANK)]
            # chroma noise is blotchy: generate at 1/4 resolution and upscale
            chroma = [cv2.resize(self.rng.normal(0, 32, (h // 4, w // 4, 3)).astype(np.float32), (w, h)).astype(np.int16)
                      for _ in range(NOISE_BANK)]
            self._bank = (luma, chroma)
        i = self.rng.integers(NOISE_BANK)
        return self._bank[0][i], self._bank[1][self.rng.integers(NOISE_BANK)]

    def apply(self, img, t, motion=0.0):
        """img: final 8-bit BGR composite; t: frame time in seconds (monotonic); motion: 0-1 scene movement,
        which pushes pixelation and blur up the way a real call's encoder smears fast motion."""
        c = self.cfg
        if not c["enabled"] or c["intensity"] <= 0:
            return img
        k = c["intensity"]
        dt = self._advance(t)
        grain_mod, soft = self._grain.step(dt), self._soft.step(dt)
        env = {kind: max([self._envelope(e, t) for e in self.events if e["kind"] == kind], default=0.0)
               for kind in ("blur", "compression", "dip")}
        out = img
        h, w = img.shape[:2]
        if env["dip"] > 0:  # short resolution drop
            s = 1 - 0.6 * env["dip"] * min(k, 1)
            small = cv2.resize(out, (max(int(w * s), 16), max(int(h * s), 9)), interpolation=cv2.INTER_AREA)
            out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        pix = float(np.clip(c.get("pixelation", 0.0) + c.get("motion_pixelation", 0.0) * motion, 0, 1))
        if pix > 0:  # tunable mosaic: 0 -> off, 1 -> 24 px blocks
            block = 1 + pix * 23
            small = cv2.resize(out, (max(int(w / block), 1), max(int(h / block), 1)), interpolation=cv2.INTER_AREA)
            out = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        sigma = k * (c.get("blur", 0.0) + soft + 2.0 * env["blur"] + 1.2 * env["dip"]) + c.get("motion_blur", 0.0) * motion
        motion = next((e for e in self.events if e["kind"] == "blur" and e["motion"] and self._envelope(e, t) > 0.3), None)
        if motion is not None:
            out = cv2.filter2D(out, -1, MOTION_KERNELS[motion["motion_len"]])
        elif sigma > 0.3:
            out = cv2.GaussianBlur(out, (0, 0), sigma)
        # constant tunable compression plus the transient events, whichever is stronger
        comp = max(float(np.clip(c.get("compression", 0.0), 0, 1)), max(env["compression"], env["dip"]) * min(k, 1))
        if comp > 0.05:  # compression-like blocking/ringing via a real JPEG round trip
            q = int(np.clip(90 - 75 * comp, 8, 95))
            out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
            if env["compression"] > 0.7:
                out = (out & 0xF8) | 4  # brief colour quantisation
        luma, chroma = self._noise(out.shape)
        g, ch = c["grain"] * 255 / 32 * k * grain_mod, c["chroma_noise"] * 255 / 32 * k
        base = out.astype(np.int16)
        out = cv2.addWeighted(base, 1.0, luma, g, 0, dtype=cv2.CV_16S)
        out = cv2.addWeighted(out, 1.0, chroma, ch, 0, dtype=cv2.CV_16S)
        return np.clip(out, 0, 255).astype(np.uint8)

    def status(self):
        return {"enabled": self.cfg["enabled"], "active": sorted({e["kind"] for e in self.events}),
                "events_started": len(self.log),
                **{k: self.cfg.get(k, 0.0) for k in ("blur", "pixelation", "compression", "intensity", "event_rate",
                                                     "motion_pixelation", "motion_blur")}}
