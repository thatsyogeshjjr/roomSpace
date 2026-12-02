"""Local web app: environment library API, package files, Three.js UI (spec §7.5, §13, FR-11).

Bound to 127.0.0.1 unless the user opts into LAN access (spec §16).
"""
import tempfile
from pathlib import Path

from aiohttp import web

from environment.importer import Duplicate, ImportFailed

RENDERER = Path(__file__).resolve().parents[2] / "environment" / "renderer"
MAX_UPLOAD = 200 * 1024 * 1024
EDITABLE_SETTINGS = {"yaw_offset_deg", "default_pitch_deg", "white_balance", "exposure", "parallax_scale"}


def _err(status, stage, message):
    return web.json_response({"stage": stage, "message": message}, status=status)


def make_app(lib, jobs, pipeline=None):
    app = web.Application(client_max_size=MAX_UPLOAD)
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

    app.add_routes(r)
    app.router.add_static("/static", RENDERER)
    return app
