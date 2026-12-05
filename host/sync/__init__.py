"""Timestamp alignment, bounded frame buffering and pose handling (spec §8.2-8.4, §9.3, §15).

Quaternions are [x, y, z, w]. Renderer frame: +Y up, -Z forward (same as Three.js and ARCore's
world/camera convention).
"""
import threading
import time
from collections import deque

import numpy as np


# --- quaternion helpers -------------------------------------------------------------------------
def q_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def q_conj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def q_axis_angle(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.append(axis * np.sin(angle / 2), np.cos(angle / 2))


def q_slerp(a, b, t):
    a, b = np.asarray(a, float), np.asarray(b, float)
    dot = np.dot(a, b)
    if dot < 0:
        b, dot = -b, -dot
    if dot > 0.9995:
        q = a + t * (b - a)
        return q / np.linalg.norm(q)
    th = np.arccos(dot)
    return (np.sin((1 - t) * th) * a + np.sin(t * th) * b) / np.sin(th)


def q_to_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])
# Android rotation-vector world is ENU (x east, y north, z up); renderer is y up, -z forward (north)
_ENU_TO_RENDERER = q_axis_angle([1, 0, 0], -np.pi / 2)
_FLIP_Y = q_axis_angle([0, 1, 0], np.pi)


def to_renderer(q, frame):
    """Device/camera orientation in the sender's frame -> camera orientation in renderer axes."""
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q)
    if frame == "arcore":  # ARCore camera pose: OpenGL axes already
        return q
    if frame == "android_rotvec":  # device axes == back-camera axes in portrait (camera looks -Z)
        return q_mul(_ENU_TO_RENDERER, q)
    if frame == "android_rotvec_front":  # selfie camera looks out of the screen (+Z): turn 180 deg about device Y
        return q_mul(_ENU_TO_RENDERER, q_mul(q, _FLIP_Y))
    raise ValueError(f"unknown coordinate frame {frame!r}")


def yaw_of(q):
    f = q_to_mat(q) @ [0, 0, -1]
    return np.arctan2(-f[0], -f[2])


def soft_clamp(v, max_len):
    """tanh soft clamp: small translation passes ~unchanged, large translation saturates (spec §8.3)."""
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if n < 1e-9 or max_len <= 0:
        return v * 0
    return v * (max_len * np.tanh(n / max_len) / n)


# --- clocks and buffers -------------------------------------------------------------------------
class ClockSync:
    """Maps sender monotonic ns to host monotonic ns. Uses the minimum observed (host - sender) delta
    over a sliding window: the least-delayed packet is the best estimate of the clock offset."""

    def __init__(self, window=200):
        self._deltas = deque(maxlen=window)

    def observe(self, sender_ns, host_ns=None):
        self._deltas.append((time.monotonic_ns() if host_ns is None else host_ns) - sender_ns)

    def to_host(self, sender_ns):
        return sender_ns + (min(self._deltas) if self._deltas else 0)


class FrameBuffer:
    """Bounded jitter buffer: keeps at most `size` frames and never returns one that has waited on this
    host longer than max_age. Waiting is measured from receipt, not capture: network delay makes the
    newest frame look old by capture time, and dropping it would only leave a gap with nothing newer."""

    def __init__(self, size=4, max_age_ms=250):
        self._q = deque(maxlen=size)
        self.max_age_ns = int(max_age_ms * 1e6)
        self.dropped = 0
        self._lock = threading.Lock()

    def push(self, host_ts_ns, frame, received_ns=None):
        with self._lock:
            if len(self._q) == self._q.maxlen:
                self.dropped += 1
            self._q.append((host_ts_ns, frame, host_ts_ns if received_ns is None else received_ns))

    def latest(self, now_ns=None):
        """Newest fresh frame as (host_ts_ns, frame), dropping everything older; None if all stale."""
        now = time.monotonic_ns() if now_ns is None else now_ns
        with self._lock:
            if not self._q:
                return None
            ts, frame, received = self._q[-1]
            self.dropped += len(self._q) - 1
            self._q.clear()
        if now - received > self.max_age_ns:
            self.dropped += 1
            return None
        return ts, frame


class PoseTracker:
    """Pose history with timestamp slerp, recentering, translation clamp and tracking-loss fallback."""

    def __init__(self, hold_ms=1000, ease_ms=800, max_translation=0.3, parallax_scale=0.15, movement_scale=1.0):
        self._hist = deque(maxlen=64)  # (host_ns, q_renderer, p or None)
        self._lock = threading.Lock()
        self.hold_ns, self.ease_ns = hold_ms * 1e6, ease_ms * 1e6
        self.max_translation, self.parallax_scale, self.movement_scale = max_translation, parallax_scale, movement_scale
        self._ref_yaw = IDENTITY
        self._ref_p = np.zeros(3)
        self.state = "none"
        self._last_good_ns = None

    def add(self, host_ns, q, p, state, frame):
        q = to_renderer(q, frame)
        if frame.startswith("android_rotvec"):
            p = None  # IMU-only: never integrate acceleration into translation (spec §8.2)
        with self._lock:
            self.state = state
            if state == "tracking":
                if self._hist and np.dot(self._hist[-1][1], q) < 0:
                    q = -q  # keep the hemisphere continuous for slerp
                self._hist.append((host_ns, q, None if p is None else np.asarray(p, float)))
                self._last_good_ns = host_ns

    def recenter(self):
        with self._lock:
            if self._hist:
                _, q, p = self._hist[-1]
                self._ref_yaw = q_axis_angle([0, 1, 0], yaw_of(q))
                self._ref_p = np.zeros(3) if p is None else p

    def _raw_at(self, t):
        h = self._hist
        if t <= h[0][0]:
            return h[0][1], h[0][2]
        for (t0, q0, p0), (t1, q1, p1) in zip(h, list(h)[1:]):
            if t0 <= t <= t1:
                a = (t - t0) / max(t1 - t0, 1)
                p = None if p0 is None or p1 is None else p0 + a * (p1 - p0)
                return q_slerp(q0, q1, a), p
        return h[-1][1], h[-1][2]

    def at(self, host_ns=None):
        """Camera rotation matrix and clamped translation (renderer units) for a host timestamp."""
        now = time.monotonic_ns() if host_ns is None else host_ns
        with self._lock:
            if not self._hist:
                return np.eye(3), np.zeros(3)
            q, p = self._raw_at(now)
            inv_ref = q_conj(self._ref_yaw)
            q = q_mul(inv_ref, q)
            t = np.zeros(3) if p is None else q_to_mat(inv_ref) @ (p - self._ref_p)
            t = soft_clamp(t * self.parallax_scale * self.movement_scale, self.max_translation)
            lost_for = now - self._last_good_ns
        if lost_for > self.hold_ns:
            # tracking lost: hold the last stable view, then ease back to the neutral view (spec §15)
            a = min((lost_for - self.hold_ns) / self.ease_ns, 1.0)
            q = q_slerp(q, IDENTITY, a)
            t = t * (1 - a)
        return q_to_mat(q), t
