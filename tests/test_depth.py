import cv2
import numpy as np
import pytest

import models
from environment.depth import R_MAX, DepthEstimator, DepthUnavailable, faces_to_radius, read_png16, write_png16
from environment.projection import FACES, equirect_to_cubemap


def test_faces_to_radius_median_is_one():
    disp = {f: np.full((32, 32), 5.0 + i, np.float32) for i, f in enumerate(FACES)}
    per_face, eq = faces_to_radius(disp, 128, 64)
    assert eq.shape == (64, 128)
    assert np.allclose(eq, 1 / R_MAX, atol=1e-3)  # every face aligned to radius 1


def test_seam_alignment_recovers_per_face_scale():
    from environment.depth import seam_alignment
    from environment.projection import equirect_dirs, equirect_to_cubemap
    truth = (2 + equirect_dirs(256, 128) @ np.array([0.3, 0.5, 0.2], np.float32)).astype(np.float32)
    faces = equirect_to_cubemap(truth, 64)
    rng = np.random.default_rng(0)
    scale = {f: 1.0 if f == "pz" else rng.uniform(0.5, 2.0) for f in FACES}
    warped = {f: faces[f] * scale[f] for f in FACES}
    for f, s in seam_alignment(warped, 256, 128).items():
        assert abs(s * scale[f] - 1) < 0.05, f


def test_png16_roundtrip(tmp_path):
    v = np.linspace(0, 1, 100, dtype=np.float32).reshape(10, 10)
    write_png16(tmp_path / "d.png", v)
    assert np.abs(read_png16(tmp_path / "d.png") - v).max() < 1e-4


def test_missing_weights_raise(monkeypatch):
    monkeypatch.setattr(models, "weights_path", lambda _id: None)
    with pytest.raises(DepthUnavailable):
        DepthEstimator()


@pytest.mark.skipif(models.weights_path("depth_anything_v2_small") is None, reason="weights not fetched")
def test_model_on_reference_face(pano):
    face = equirect_to_cubemap(cv2.imread(str(pano)), 256)["nz"]
    d = DepthEstimator().disparity(face)
    assert d.shape == (256, 256) and np.isfinite(d).all() and d.std() > 0
