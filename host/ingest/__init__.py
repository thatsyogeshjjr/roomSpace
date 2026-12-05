"""Video + pose receivers (spec §8.4, FR-05).

Phone protocol over WebSocket /ws/phone?token=<session token>:
  binary message: 8-byte little-endian sender monotonic timestamp (ns) + JPEG bytes
  text message:   {"type": "pose", "t": ns, "q": [x, y, z, w], "p": [x, y, z] | null,
                   "state": "tracking" | "paused" | "lost", "frame": "arcore" | "android_rotvec" | "android_rotvec_front"}
                  {"type": "hello", "device": "...", "pose_source": "..."}
The host answers {"type": "status", ...} once per second so the phone can show the host's view.
"""
import asyncio
import json
import math
import secrets
import threading
import time

import cv2
import numpy as np
from aiohttp import WSMsgType, web

from host.sync import ClockSync, FrameBuffer, PoseTracker

POSE_STATES = {"tracking", "paused", "lost"}
POSE_FRAMES = {"arcore", "android_rotvec", "android_rotvec_front"}


class LiveInputs:
    """Shared state between receivers and the pipeline."""

    def __init__(self, cfg):
        s, r = cfg["sync"], cfg["render"]
        self.frames = FrameBuffer(s["buffer_size"], s["max_frame_age_ms"])
        self.poses = PoseTracker(s["tracking_hold_ms"], s["neutral_ease_ms"], r["max_translation"],
                                 r["parallax_scale"], r["movement_scale"])
        self.clock = ClockSync()
        self.token = secrets.token_urlsafe(9)  # per-run pairing token (spec §16)
        self.phone = {"connected": False, "device": None, "pose_source": None, "frames": 0, "poses": 0,
                      "rejected": 0, "last_frame_ns": None, "last_pose_ns": None}


def parse_pose(msg):
    """Validate a pose message; returns (t, q, p, state, frame) or raises ValueError."""
    q = [float(v) for v in msg["q"]]
    p = None if msg.get("p") is None else [float(v) for v in msg["p"]]
    if len(q) != 4 or (p is not None and len(p) != 3):
        raise ValueError("q needs 4 values, p 3")
    if not all(map(math.isfinite, q + (p or []))) or sum(v * v for v in q) < 1e-6:
        raise ValueError("non-finite or zero quaternion")
    if msg["state"] not in POSE_STATES or msg["frame"] not in POSE_FRAMES:
        raise ValueError("unknown state or frame")
    return int(msg["t"]), q, p, msg["state"], msg["frame"]


def decode_frame(data):
    if len(data) <= 8:
        raise ValueError("frame message too short")
    ts = int.from_bytes(data[:8], "little")
    img = cv2.imdecode(np.frombuffer(data, np.uint8, offset=8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("frame is not a JPEG")
    return ts, img


def phone_handler(inputs):
    async def handle(request):
        if not secrets.compare_digest(request.query.get("token", ""), inputs.token):
            raise web.HTTPForbidden(text="bad or missing session token")
        ws = web.WebSocketResponse(heartbeat=5, max_msg_size=8 * 1024 * 1024)
        await ws.prepare(request)
        ph = inputs.phone
        ph["connected"] = True

        async def report():
            while not ws.closed:
                await ws.send_json({"type": "status", "frames": ph["frames"], "dropped": inputs.frames.dropped,
                                    "tracking": inputs.poses.state})
                await asyncio.sleep(1)
        reporter = asyncio.create_task(report())
        try:
            async for msg in ws:
                try:
                    if msg.type == WSMsgType.BINARY:
                        ts, img = await asyncio.to_thread(decode_frame, msg.data)
                        now = time.monotonic_ns()
                        inputs.clock.observe(ts, now)
                        inputs.frames.push(inputs.clock.to_host(ts), img, now)
                        ph["frames"] += 1
                        ph["last_frame_ns"] = now
                    elif msg.type == WSMsgType.TEXT:
                        data = json.loads(msg.data)
                        if data.get("type") == "pose":
                            t, q, p, state, frame = parse_pose(data)
                            now = time.monotonic_ns()
                            inputs.clock.observe(t, now)
                            inputs.poses.add(inputs.clock.to_host(t), q, p, state, frame)
                            ph["poses"] += 1
                            ph["last_pose_ns"] = now
                        elif data.get("type") == "hello":
                            ph["device"], ph["pose_source"] = data.get("device"), data.get("pose_source")
                except (ValueError, KeyError, TypeError) as e:
                    ph["rejected"] += 1  # malformed packet: drop it, keep the session (spec §15)
                    print(f"phone: rejected message: {e}")
        finally:
            reporter.cancel()
            ph["connected"] = False
        return ws
    return handle


class WebcamSource:
    """Local camera fallback for development/testing without a phone; no pose (rotation stays neutral)."""

    def __init__(self, inputs, index=0, width=1280, height=720):
        self.inputs, self.index, self.size = inputs, index, (width, height)
        self._stop = threading.Event()
        self._thread = None
        self.error = None

    def start(self):
        self._thread = threading.Thread(target=self._run, name="webcam", daemon=True)
        self._thread.start()
        return self

    def _run(self):
        cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
        if not cap.isOpened():
            self.error = f"camera {self.index} could not be opened"
            return
        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    self.error = "camera read failed"
                    time.sleep(0.2)
                    continue
                self.inputs.frames.push(time.monotonic_ns(), frame)
        finally:
            cap.release()

    def stop(self):
        self._stop.set()
