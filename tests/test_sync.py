import numpy as np

from host.sync import (ClockSync, FrameBuffer, PoseTracker, q_axis_angle, q_slerp, q_to_mat, soft_clamp,
                       to_renderer, yaw_of)

MS = 1_000_000


def test_frame_buffer_drops_stale_and_bounds_latency():
    fb = FrameBuffer(size=3, max_age_ms=100)
    for i in range(5):
        fb.push(i * 10 * MS, i)
    assert fb.latest(now_ns=60 * MS) == (40 * MS, 4)
    assert fb.latest(now_ns=60 * MS) is None  # consumed
    fb.push(0, "old")
    assert fb.latest(now_ns=500 * MS) is None and fb.dropped >= 3


def test_clock_sync_uses_least_delayed_packet():
    cs = ClockSync()
    for sender, host in [(100, 1150), (200, 1210), (300, 1330)]:
        cs.observe(sender, host)
    assert cs.to_host(400) == 1410


def test_slerp_midpoint_and_soft_clamp():
    q = q_slerp(q_axis_angle([0, 1, 0], 0), q_axis_angle([0, 1, 0], np.pi / 2), 0.5)
    assert abs(yaw_of(q) - np.pi / 4) < 1e-6
    small = soft_clamp([0.01, 0, 0], 0.3)
    assert abs(small[0] - 0.01) < 1e-4
    assert np.linalg.norm(soft_clamp([10, 0, 0], 0.3)) <= 0.3


def test_android_rotvec_phone_upright_facing_north_looks_forward():
    # phone upright (screen toward user, back camera north): device +Y up -> ENU +Z, device -Z -> ENU +Y
    q_dev = q_axis_angle([1, 0, 0], np.pi / 2)
    fwd = q_to_mat(to_renderer(q_dev, "android_rotvec")) @ [0, 0, -1]
    assert np.allclose(fwd, [0, 0, -1], atol=1e-9)


def test_tracker_interpolates_recenters_and_eases_on_loss():
    pt = PoseTracker(hold_ms=100, ease_ms=100, max_translation=0.3, parallax_scale=1.0)
    pt.add(0, q_axis_angle([0, 1, 0], 0.0), [0, 0, 0], "tracking", "arcore")
    pt.add(10 * MS, q_axis_angle([0, 1, 0], 0.4), [5, 0, 0], "tracking", "arcore")
    r, t = pt.at(5 * MS)
    assert abs(yaw_of_mat(r) - 0.2) < 1e-6
    assert np.linalg.norm(t) <= 0.3
    pt.recenter()
    r, t = pt.at(10 * MS)
    assert np.allclose(r, np.eye(3), atol=1e-9) and np.allclose(t, 0)
    pt.add(20 * MS, q_axis_angle([0, 1, 0], 1.0), None, "lost", "arcore")
    r, _ = pt.at(50 * MS)  # within hold: last stable pose kept
    assert np.allclose(r, np.eye(3), atol=1e-9)
    pt.recenter()  # no-op on same pose
    r, t = pt.at(500 * MS)  # past hold + ease: neutral
    assert np.allclose(r, np.eye(3), atol=1e-9) and np.allclose(t, 0)


def test_rotvec_ignores_translation():
    pt = PoseTracker(parallax_scale=1.0)
    pt.add(0, [0, 0, 0, 1], [1, 2, 3], "tracking", "android_rotvec")
    assert np.allclose(pt.at(0)[1], 0)


def yaw_of_mat(r):
    f = r @ [0, 0, -1]
    return np.arctan2(-f[0], -f[2])


def test_selfie_camera_looks_opposite_to_back_camera():
    # phone upright facing north: back camera looks north, the selfie camera looks south (behind the user)
    q_dev = q_axis_angle([1, 0, 0], np.pi / 2)
    back = q_to_mat(to_renderer(q_dev, "android_rotvec")) @ [0, 0, -1]
    front = q_to_mat(to_renderer(q_dev, "android_rotvec_front")) @ [0, 0, -1]
    assert np.allclose(front, -back, atol=1e-9)
    up = q_to_mat(to_renderer(q_dev, "android_rotvec_front")) @ [0, 1, 0]
    assert np.allclose(up, [0, 1, 0], atol=1e-9)  # still upright


def test_network_delay_does_not_make_the_newest_frame_stale():
    fb = FrameBuffer(size=3, max_age_ms=100)
    # captured 400 ms ago (slow Wi-Fi) but received just now: it is the newest frame there is
    fb.push(0, "late", received_ns=400 * MS)
    assert fb.latest(now_ns=410 * MS) == (0, "late")
    fb.push(0, "waited", received_ns=400 * MS)
    assert fb.latest(now_ns=600 * MS) is None  # sat on this host too long: drop
