import asyncio

import aiohttp
from aiohttp.test_utils import TestClient, TestServer

from environment.importer import Library
from environment.prepare import Jobs
from host.app.server import make_app
from tests.test_prepare import FakeEstimator


def run(app, scenario):
    async def go():
        async with TestClient(TestServer(app)) as client:
            await scenario(client)
    asyncio.run(go())


def upload(pano, **fields):
    form = aiohttp.FormData()
    form.add_field("file", pano.read_bytes(), filename=pano.name)
    for k, v in fields.items():
        form.add_field(k, v)
    return form


def test_import_prepare_select_delete(tmp_path, pano):
    lib = Library(tmp_path)
    jobs = Jobs(lib, FakeEstimator)

    async def scenario(c):
        r = await c.post("/api/environments", data=upload(pano, name="Bedroom"))
        assert r.status == 201
        env = (await r.json())["id"]
        jobs.jobs[(await r.json())["job"]]["future"].result()
        assert (await c.post("/api/environments", data=upload(pano))).status == 409
        envs = await (await c.get("/api/environments")).json()
        assert envs[0]["status"] == "ready" and envs[0]["default"]
        r = await c.get(f"/env/{env}/scene/depth_mesh.glb")
        assert r.status == 200 and len(await r.read()) > 1000
        assert (await c.get(f"/env/{env}/../library.json")).status == 404
        r = await c.patch(f"/api/environments/{env}", json={"name": "Den", "settings": {"yaw_offset_deg": 30}})
        assert (await r.json())["name"] == "Den" and lib.settings(env)["yaw_offset_deg"] == 30
        assert (await c.patch(f"/api/environments/{env}", json={"settings": {"rm": 1}})).status == 400
        assert (await c.post(f"/api/environments/{env}/select")).status == 200
        assert (await c.delete(f"/api/environments/{env}")).status == 200
        assert await (await c.get("/api/environments")).json() == []
        assert (await c.get("/")).status == 200

    run(make_app(lib, jobs), scenario)


def test_bad_upload_reports_stage(tmp_path):
    lib = Library(tmp_path)

    async def scenario(c):
        form = aiohttp.FormData()
        form.add_field("file", b"junk", filename="x.jpg")
        r = await c.post("/api/environments", data=form)
        assert r.status == 400 and (await r.json())["stage"] == "validate"

    run(make_app(lib, Jobs(lib)), scenario)
