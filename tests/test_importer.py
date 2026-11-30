import json

import cv2
import numpy as np
import pytest

from environment.importer import Duplicate, ImportFailed, Library, validate


def test_validate_reference_panorama(pano):
    facts = validate(pano)
    assert (facts["width"], facts["height"]) == (1600, 800)
    assert facts["projection"] == "equirectangular"


def test_rejects_non_2to1_unless_confirmed(tmp_path):
    p = tmp_path / "wide.png"
    cv2.imwrite(str(p), np.zeros((600, 1600, 3), np.uint8))
    with pytest.raises(ImportFailed) as e:
        validate(p)
    assert e.value.stage == "projection"
    assert validate(p, projection="equirectangular")["projection_confirmed_by_user"]


def test_rejects_bad_files(tmp_path):
    bad = tmp_path / "x.jpg"
    bad.write_bytes(b"not an image")
    with pytest.raises(ImportFailed):
        validate(bad)
    with pytest.raises(ImportFailed):
        validate(tmp_path / "x.gif")


def test_library_lifecycle(tmp_path, pano):
    lib = Library(tmp_path)
    env = lib.add(pano, name="Bedroom")
    d = tmp_path / env
    assert (d / "source_panorama.jpeg").read_bytes() == pano.read_bytes()
    m = json.loads((d / "manifest.json").read_text())
    assert m["source"]["sha256"] and m["coordinate_convention"] and m["created_at"]
    assert lib.default() == env
    with pytest.raises(Duplicate):
        lib.add(pano)
    lib.rename(env, "Guest room")
    assert lib.list()[0]["name"] == "Guest room"
    lib.delete(env)
    assert lib.list() == [] and lib.default() is None
