"""Offline environment preparation (spec §7.2, Fig. 3) and the background job runner (spec §7.5)."""
import itertools
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import cv2

from environment import depth as depth_mod
from environment import geometry
from environment.projection import FACES, correct, equirect_to_cubemap

STAGES = ("load", "correct", "cubemap", "depth", "geometry", "preview", "package")


def prepare(lib, env_id, progress=lambda stage, frac: None, estimator=None):
    """Build every generated asset of a package from its preserved source. Depth failure degrades to a
    rotation-only environment (FR-12); any other failure marks the package failed with its stage."""
    d = lib.path(env_id)
    m = lib.manifest(env_id)
    s = lib.settings(env_id)
    stage = "load"
    try:
        lib.update_manifest(env_id, status="processing", error=None)
        progress(stage, 0.0)
        src = cv2.imread(str(d / m["source"]["file"]), cv2.IMREAD_COLOR)
        if src is None:
            raise ValueError("source panorama unreadable")
        h, w = src.shape[:2]

        stage = "correct"
        progress(stage, 0.1)
        pano = correct(src, s["white_balance"], s["exposure"])
        cv2.imwrite(str(d / "corrected_panorama.jpg"), pano, [cv2.IMWRITE_JPEG_QUALITY, 95])

        stage = "cubemap"
        progress(stage, 0.2)
        faces = equirect_to_cubemap(pano, w // 4)
        (d / "cubemap").mkdir(exist_ok=True)
        for f in FACES:
            cv2.imwrite(str(d / "cubemap" / f"{f}.png"), faces[f])

        stage = "depth"
        progress(stage, 0.3)
        try:
            per_face, eq = depth_mod.estimate(faces, w, h, estimator)
            (d / "depth").mkdir(exist_ok=True)
            for f in FACES:
                depth_mod.write_png16(d / "depth" / f"{f}.png", per_face[f])
            depth_mod.write_png16(d / "depth" / "equirect.png", eq)
            depth_info = {"model": depth_mod.MODEL_ID, "format": "png16 normalised radius",
                          "radius_scale": depth_mod.R_MAX, "status": "ok"}
        except Exception as e:  # noqa: BLE001 - any depth failure means rotation-only, not a failed import
            eq = None
            depth_info = {"model": depth_mod.MODEL_ID, "status": "unavailable", "reason": str(e)}

        stage = "geometry"
        progress(stage, 0.8)
        (d / "scene").mkdir(exist_ok=True)
        geometry.export_glb(geometry.build_mesh(pano, eq), d / "scene" / "depth_mesh.glb", pano)

        stage = "preview"
        progress(stage, 0.9)
        cv2.imwrite(str(d / "scene" / "preview.jpg"), geometry.preview(pano, s["yaw_offset_deg"]))

        stage = "package"
        lib.update_manifest(env_id, status="ready", depth=depth_info,
                            processing={"settings": s, "cubemap_face_size": w // 4,
                                        "prepared_at": datetime.now(timezone.utc).isoformat()})
        progress("done", 1.0)
    except Exception as e:
        lib.update_manifest(env_id, status="failed", error={"stage": stage, "message": str(e)})
        raise


class Jobs:
    """Runs preparations one at a time on a background thread and tracks their progress."""

    def __init__(self, lib, estimator_factory=None):
        self.lib = lib
        self.estimator_factory = estimator_factory
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="prepare")
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self.jobs = {}

    def submit(self, env_id):
        job = {"id": next(self._ids), "env_id": env_id, "status": "queued", "stage": None,
               "progress": 0.0, "error": None}
        with self._lock:
            self.jobs[job["id"]] = job

        def run():
            job["status"] = "running"

            def progress(stage, frac):
                job["stage"], job["progress"] = stage, frac
            try:
                est = self.estimator_factory() if self.estimator_factory else None
                prepare(self.lib, env_id, progress, est)
                job["status"] = "done"
            except Exception as e:  # noqa: BLE001 - reported to the UI, never crashes the host
                job["status"], job["error"] = "failed", f"{job['stage']}: {e}"
                traceback.print_exc()
        job["future"] = self._pool.submit(run)
        return job

    def snapshot(self):
        with self._lock:
            return [{k: v for k, v in j.items() if k != "future"} for j in self.jobs.values()]
