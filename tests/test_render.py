import numpy as np
import pytest

from environment.importer import Library
from environment.prepare import prepare
from host.render import EnvironmentRenderer
from host.sync import q_axis_angle, q_to_mat
from tests.test_prepare import BrokenEstimator, FakeEstimator


@pytest.fixture(scope="module")
def envs(tmp_path_factory, pano):
    lib = Library(tmp_path_factory.mktemp("lib"))
    with_depth = lib.add(pano, name="depth")
    prepare(lib, with_depth, estimator=FakeEstimator())
    return lib, with_depth


@pytest.fixture(scope="module")
def pano():
    from tests.conftest import PANO
    return PANO


def test_rotation_changes_view_and_output_size(envs):
    lib, env = envs
    r = EnvironmentRenderer(lib.path(env), 1280, 720)
    a = r.render()
    b = r.render(q_to_mat(q_axis_angle([0, 1, 0], np.pi / 2)))
    assert a.shape == (720, 1280, 3) and np.abs(a.astype(int) - b).mean() > 10


def test_small_translation_gives_controlled_parallax(envs):
    lib, env = envs
    r = EnvironmentRenderer(lib.path(env), 320, 180, render_scale=1.0)
    base = r.render()
    moved = r.render(t=np.array([0.1, 0, 0]))
    diff = np.abs(base.astype(int) - moved).mean()
    assert 0.5 < diff < 60  # visible change, not a different scene


def test_without_depth_translation_is_ignored(tmp_path, pano):
    lib = Library(tmp_path)
    env = lib.add(pano)
    prepare(lib, env, estimator=BrokenEstimator())
    r = EnvironmentRenderer(lib.path(env), 320, 180)
    assert not r.has_depth
    assert np.array_equal(r.render(), r.render(t=np.array([0.2, 0, 0])))


def test_room_light_depends_on_location(envs):
    lib, env = envs
    r = EnvironmentRenderer(lib.path(env), 320, 180)
    here, moved = r.room_light(), r.room_light(np.array([0.25, 0, 0]))
    assert here.shape == (9, 3) and not np.allclose(here, moved)
    assert r.room_light(np.array([0.25, 0, 0])) is moved  # cached while the position is unchanged
