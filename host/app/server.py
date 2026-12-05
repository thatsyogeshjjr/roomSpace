"""Local web app: environment library API, package files, Three.js UI (spec §7.5, §13, FR-11).

Bound to 127.0.0.1 unless the user opts into LAN access (spec §16).
"""
import asyncio
import tempfile
from pathlib import Path

import cv2
import numpy as np
from aiohttp import web

from environment.importer import Duplicate, ImportFailed
from host.ingest import phone_handler

RENDERER = Path(__file__).resolve().parents[2] / "environment" / "renderer"
MAX_UPLOAD = 200 * 1024 * 1024
EDITABLE_SETTINGS = {"yaw_offset_deg", "default_pitch_deg", "white_balance", "exposure", "parallax_scale"}


def _err(status, stage, message):
    return web.json_response({"stage": stage, "message": message}, status=status)


def _loopback(request):
    return request.remote in ("127.0.0.1", "::1")


@web.middleware
async def lan_guard(request, handler):
    """With --lan the phone may connect from the network, but the control UI/API stays loopback-only:
    no unauthenticated control endpoints on the LAN (spec §16)."""
    if request.path != "/ws/phone" and not _loopback(request):
        raise web.HTTPForbidden(text="RoomSpace control is only available from this computer")
    return await handler(request)


def make_app(lib, jobs, pipeline=None, inputs=None):
    app = web.Application(client_max_size=MAX_UPLOAD, middlewares=[lan_guard])
    r = web.RouteTableDef()

    def env_or_404(request):
        env_id = request.match_info["env_id"]
        try:
            lib.path(env_id)
        except KeyError:
            raise web.HTTPNotFound(text=f"no environment {env_id}")
        return env_id

    @r.get("/")
    async def index(_):
        return web.FileResponse(RENDERER / "index.html")

    @r.get("/api/environments")
    async def list_envs(_):
        return web.json_response(lib.list())

    @r.post("/api/environments")
    async def import_env(request):
        form = await request.post()
        upload = form.get("file")
        if not isinstance(upload, web.FileField):
            return _err(400, "upload", "multipart field 'file' is required")
        suffix = Path(upload.filename).suffix
        with tempfile.TemporaryDirectory() as tmp:
            # keep the user's file name: it becomes the default environment name
            src = Path(tmp) / (Path(upload.filename).stem[:80] + suffix)
            src.write_bytes(upload.file.read())
            try:
                env_id = lib.add(src, name=form.get("name") or None, projection=form.get("projection") or None)
            except Duplicate as e:
                return web.json_response({"stage": e.stage, "message": str(e), "id": e.env_id}, status=409)
            except ImportFailed as e:
                return _err(400, e.stage, str(e))
        job = jobs.submit(env_id)
        return web.json_response({"id": env_id, "job": job["id"]}, status=201)

    @r.patch("/api/environments/{env_id}")
    async def patch_env(request):
        env_id = env_or_404(request)
        body = await request.json()
        if "name" in body:
            try:
                lib.rename(env_id, str(body["name"]))
            except ValueError as e:
                return _err(400, "rename", str(e))
        if "settings" in body:
            unknown = set(body["settings"]) - EDITABLE_SETTINGS
            if unknown:
                return _err(400, "settings", f"unknown settings {sorted(unknown)}")
            lib.update_settings(env_id, **body["settings"])
            if pipeline and pipeline.env_id == env_id:
                pipeline.select(env_id)
        return web.json_response(lib.manifest(env_id))

    @r.delete("/api/environments/{env_id}")
    async def delete_env(request):
        env_id = env_or_404(request)
        if pipeline and pipeline.env_id == env_id:
            pipeline.select(None)
        lib.delete(env_id)
        return web.json_response({"deleted": env_id})

    @r.post("/api/environments/{env_id}/default")
    async def default_env(request):
        lib.set_default(env_or_404(request))
        return web.json_response({"default": lib.default()})

    @r.post("/api/environments/{env_id}/reprocess")
    async def reprocess(request):
        job = jobs.submit(env_or_404(request))
        return web.json_response({"job": job["id"]})

    @r.post("/api/environments/{env_id}/select")
    async def select(request):
        env_id = env_or_404(request)
        if lib.manifest(env_id)["status"] != "ready":
            return _err(409, "select", "environment is not prepared yet")
        if pipeline:
            pipeline.select(env_id)
        return web.json_response({"selected": env_id})

    @r.get("/api/jobs")
    async def list_jobs(_):
        return web.json_response(jobs.snapshot())

    @r.get("/env/{env_id}/{path:.+}")
    async def env_file(request):
        base = lib.path(env_or_404(request)).resolve()
        target = (base / request.match_info["path"]).resolve()
        if base not in target.parents or not target.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(target, headers={"Cache-Control": "no-cache"})

    if pipeline is not None:
        @r.get("/api/status")
        async def status(_):
            s = pipeline.status()
            s["session_token"] = inputs.token  # loopback only (lan_guard), shown so the user can pair the phone
            return web.json_response(s)

        @r.post("/api/recenter")
        async def recenter(_):
            inputs.poses.recenter()
            return web.json_response({"recentered": True})

        @r.post("/api/settings")
        async def settings(request):
            try:
                pipeline.update_settings(await request.json())
            except (TypeError, ValueError) as e:
                return _err(400, "settings", str(e))
            return web.json_response(pipeline.status())

        @r.post("/api/person-photo")
        async def person_photo(request):
            upload = (await request.post()).get("file")
            if not isinstance(upload, web.FileField):
                return _err(400, "upload", "multipart field 'file' is required")
            photo = cv2.imdecode(np.frombuffer(upload.file.read(), np.uint8), cv2.IMREAD_COLOR)
            try:
                await asyncio.to_thread(pipeline.set_reference, photo, True)
            except ValueError as e:
                return _err(400, "person-photo", str(e))
            return web.json_response(pipeline.status()["segmentation"])

        @r.post("/api/virtual-camera/start")
        async def vcam_start(_):
            pipeline.output.close()
            pipeline.output.start()
            return web.json_response(pipeline.output.status())

        @r.get("/preview.mjpg")
        async def preview(request):
            resp = web.StreamResponse(headers={"Content-Type": "multipart/x-mixed-replace; boundary=frame",
                                               "Cache-Control": "no-cache"})
            await resp.prepare(request)
            last = -1
            while True:
                if pipeline.frame_no != last and pipeline.preview_jpeg is not None:
                    last, jpg = pipeline.frame_no, pipeline.preview_jpeg
                    await resp.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                await asyncio.sleep(1 / 30)

    if inputs is not None:
        app.router.add_get("/ws/phone", phone_handler(inputs))
    app.add_routes(r)
    app.router.add_static("/static", RENDERER)
    return app
