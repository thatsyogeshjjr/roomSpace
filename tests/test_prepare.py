import json

import numpy as np
import trimesh

from environment.depth import read_png16
from environment.importer import Library
from environment.prepare import Jobs, prepare
from environment.projection import FACES


class FakeEstimator:
    """Disparity that grows toward the image bottom: enough structure to exercise the pipeline fast."""

    def disparity(self, bgr):
        h, w = bgr.shape[:2]
        return np.tile(np.linspace(1, 3, h, dtype=np.float32)[:, None], (1, w))


class BrokenEstimator:
    def disparity(self, bgr):
        raise RuntimeError("model crashed")


def test_prepare_builds_package(tmp_path, pano):
    lib = Library(tmp_path)
    env = lib.add(pano)
    prepare(lib, env, estimator=FakeEstimator())
    d = tmp_path / env
    for f in FACES:
        assert (d / "cubemap" / f"{f}.png").exists() and (d / "depth" / f"{f}.png").exists()
    assert read_png16(d / "depth" / "equirect.png").shape == (800, 1600)
    assert (d / "corrected_panorama.jpg").exists() and (d / "scene" / "preview.jpg").exists()
    mesh = trimesh.load(d / "scene" / "depth_mesh.glb", force="mesh")
    assert len(mesh.faces) > 1000
    m = json.loads((d / "manifest.json").read_text())
    assert m["status"] == "ready" and m["depth"]["status"] == "ok"


def test_depth_failure_degrades_to_rotation_only(tmp_path, pano):
    lib = Library(tmp_path)
    env = lib.add(pano)
    prepare(lib, env, estimator=BrokenEstimator())
    m = lib.manifest(env)
    assert m["status"] == "ready" and m["depth"]["status"] == "unavailable"
    assert (tmp_path / env / "scene" / "depth_mesh.glb").exists()


def test_corrupt_source_reports_stage(tmp_path, pano):
    lib = Library(tmp_path)
    env = lib.add(pano)
    (tmp_path / env / "source_panorama.jpeg").write_bytes(b"corrupt")
    jobs = Jobs(lib, FakeEstimator)
    job = jobs.submit(env)
    job["future"].result()
    assert job["status"] == "failed" and job["error"].startswith("load")
    assert lib.manifest(env)["error"]["stage"] == "load"
