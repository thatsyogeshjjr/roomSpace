import asyncio
import time
from types import SimpleNamespace

import numpy as np
import pytest
from aiohttp import web

from environment.importer import Library
from environment.prepare import prepare
from host import config
from host.app.server import lan_guard
from host.ingest import LiveInputs
from host.obs import VirtualCameraOutput
from host.pipeline import DEGRADE_STEPS, Pipeline, fit
from host.sync import q_axis_angle
from tests.test_prepare import FakeEstimator


class FakeCam:
    def __init__(self, w, h, fps):
        self.device, self.frames = "FakeCam", []

    def send(self, f):
        self.frames.append(f)

    def close(self):
        pass


def centre_person(bgr, ts_ms):
    m = np.zeros(bgr.shape[:2], np.float32)
    h, w = m.shape
    m[h // 4:, w // 3: 2 * w // 3] = 1
    return m


@pytest.fixture
def pipe(tmp_path, pano):
    cfg = config.load()
    cfg["video"].update(width=320, height=180, match_phone=False)
    cfg["segmentation"].update(face_guard=False, reference_photo=str(tmp_path / "none.jpg"))
    lib = Library(tmp_path)
    env = lib.add(pano)
    prepare(lib, env, estimator=FakeEstimator())
    inputs = LiveInputs(cfg)
    p = Pipeline(cfg, lib, inputs, segmenter_factory=lambda: centre_person, camera_factory=FakeCam,
                 threaded_matting=False)
    p.output.start()
    p.select(env)
    return p


def test_full_frame_path_reaches_virtual_camera(pipe):
    now = time.monotonic_ns()
    pipe.inputs.frames.push(now, np.full((720, 1280, 3), 250, np.uint8))
    pipe.inputs.poses.add(now, q_axis_angle([0, 1, 0], 0.3), [0, 0, 0], "tracking", "arcore")
    out = pipe.step(now)
    assert out.shape == (180, 320, 3)
    assert pipe.output._cam.frames[-1] is out and pipe.preview_jpeg
    assert out[150, 160].mean() > 150          # person region shows the (bright) camera
    s = pipe.status()
    assert s["camera"] == "live" and s["virtual_camera"]["active"] and set(s["timings_ms"]) >= {"render", "segment"}


def test_output_matches_phone_resolution(pipe):
    pipe.cfg["video"]["match_phone"] = True
    now = time.monotonic_ns()
    pipe.inputs.frames.push(now, np.full((640, 360, 3), 250, np.uint8))  # portrait phone
    out = pipe.step(now)
    assert out.shape == (640, 360, 3) and pipe.output._cam.frames[-1].shape == (640, 360, 3)
    assert pipe.status()["output_size"] == [360, 640] and pipe.renderer.out_size == (360, 640)


def test_movement_is_measured_and_decays(pipe):
    for v in (40, 200, 40):  # big scene change between frames
        pipe._measure_motion(np.full((180, 320, 3), v, np.uint8))
    assert pipe.motion > 0.9
    still = np.full((180, 320, 3), 90, np.uint8)
    for _ in range(30):
        pipe._measure_motion(still)
    assert pipe.motion < 0.05


def test_unreadable_reference_photo_is_rejected(pipe):
    with pytest.raises(ValueError):
        pipe.set_reference(None)


def test_no_camera_shows_environment_only(pipe):
    out = pipe.step()
    assert out.shape == (180, 320, 3) and pipe.status()["camera"] == "none"


def test_broken_environment_keeps_previous(pipe, tmp_path):
    before = pipe.env_id
    (tmp_path / before / "corrected_panorama.jpg").unlink()
    pipe.select(before)
    assert pipe.env_id == before and pipe.renderer is not None and pipe.env_error


def test_overload_ladder_drops_optional_work_first(pipe):
    for _ in range(15 * 3):
        pipe._adapt(1.0, 1 / 15)
    assert DEGRADE_STEPS[pipe.degrade] == "post-fx blur only"
    for _ in range(90 * 3):
        pipe._adapt(0.001, 1 / 15)
    assert pipe.degrade == 0


def test_missing_obs_is_reported_not_faked():
    def no_obs(*a):
        raise RuntimeError("OBS Virtual Camera is not installed")
    out = VirtualCameraOutput(320, 180, 15, camera_factory=no_obs)
    assert not out.start()
    out.send(np.zeros((180, 320, 3), np.uint8))  # no crash
    assert out.status() == {"active": False, "device": None, "error": "virtual camera unavailable: OBS Virtual Camera is not installed"}


def test_fit_letterboxes_portrait():
    canvas, valid = fit(np.full((1280, 720, 3), 9, np.uint8), 1280, 720)
    assert canvas.shape == (720, 1280, 3) and valid[:, 0].sum() == 0 and valid[:, 640].all()


def test_lan_guard_blocks_remote_control_but_allows_phone():
    async def ok(_):
        return web.Response(text="ok")

    async def go():
        phone = SimpleNamespace(remote="192.168.1.20", path="/ws/phone")
        assert (await lan_guard(phone, ok)).text == "ok"
        with pytest.raises(web.HTTPForbidden):
            await lan_guard(SimpleNamespace(remote="192.168.1.20", path="/api/status"), ok)
        assert (await lan_guard(SimpleNamespace(remote="127.0.0.1", path="/api/status"), ok)).text == "ok"
    asyncio.run(go())
