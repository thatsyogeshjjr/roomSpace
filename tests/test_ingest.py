import asyncio
import json
import time

import cv2
import numpy as np
import pytest
from aiohttp import WSServerHandshakeError, web
from aiohttp.test_utils import TestClient, TestServer

from host import config
from host.ingest import LiveInputs, parse_pose, phone_handler


def make():
    inputs = LiveInputs(config.load())
    app = web.Application()
    app.router.add_get("/ws/phone", phone_handler(inputs))
    return inputs, app


def run(app, scenario):
    async def go():
        async with TestClient(TestServer(app)) as c:
            await scenario(c)
    asyncio.run(go())


def test_phone_streams_frames_and_pose():
    inputs, app = make()

    async def scenario(c):
        ws = await c.ws_connect(f"/ws/phone?token={inputs.token}")
        await ws.send_str(json.dumps({"type": "hello", "device": "Pixel", "pose_source": "arcore"}))
        t = time.monotonic_ns()
        ok, jpg = cv2.imencode(".jpg", np.full((72, 128, 3), 90, np.uint8))
        await ws.send_bytes(t.to_bytes(8, "little") + jpg.tobytes())
        await ws.send_str(json.dumps({"type": "pose", "t": t, "q": [0, 0.3826834, 0, 0.9238795], "p": [0, 0, 0],
                                      "state": "tracking", "frame": "arcore"}))
        await ws.send_str(json.dumps({"type": "pose", "t": t, "q": [0, 0, 0, 0], "state": "tracking", "frame": "arcore"}))
        status = await ws.receive_json(timeout=3)
        assert status["type"] == "status"
        await ws.close()

    run(app, scenario)
    ts, frame = inputs.frames.latest()
    assert frame.shape == (72, 128, 3)
    assert inputs.phone["device"] == "Pixel" and inputs.phone["poses"] == 1 and inputs.phone["rejected"] == 1
    rot, _ = inputs.poses.at()
    assert not np.allclose(rot, np.eye(3))


def test_wrong_token_is_rejected():
    inputs, app = make()

    async def scenario(c):
        with pytest.raises(WSServerHandshakeError):
            await c.ws_connect("/ws/phone?token=nope")

    run(app, scenario)


def test_parse_pose_validation():
    good = {"t": 1, "q": [0, 0, 0, 1], "p": None, "state": "tracking", "frame": "android_rotvec"}
    assert parse_pose(good)[1] == [0, 0, 0, 1]
    for bad in ({**good, "q": [0, 0, 1]}, {**good, "q": [float("nan"), 0, 0, 1]}, {**good, "frame": "x"}):
        with pytest.raises(ValueError):
            parse_pose(bad)
