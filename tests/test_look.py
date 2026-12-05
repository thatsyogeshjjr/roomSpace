import numpy as np

from environment.projection import equirect_dirs
from host.compositing import decontaminate, light_wrap
from host.relight import irradiance, relight, sh_project
from host.sync import q_axis_angle, q_to_mat


def disc(h=120, w=160, r=40, soft=6):
    y, x = np.mgrid[0:h, 0:w]
    d = np.hypot(x - w / 2, y - h / 2)
    return np.clip((r - d) / soft + 0.5, 0, 1).astype(np.float32)


def test_decontaminate_removes_real_background_halo():
    alpha = disc()
    fg = np.zeros((120, 160, 3), np.uint8)
    fg[:] = (0, 220, 0)                      # real room: green
    fg[alpha >= 0.95] = (0, 0, 200)          # person: red
    ring = (alpha > 0.05) & (alpha < 0.95)
    fg[ring] = (0, 110, 100)                 # edge pixels mixed with the room
    out = decontaminate(fg, alpha)
    assert out[ring][:, 1].mean() < 20       # green halo gone
    assert out[ring][:, 2].mean() > 150      # edge now carries the person's colour
    assert np.array_equal(out[alpha >= 0.95], fg[alpha >= 0.95])


def bright_side_sh():
    d = equirect_dirs(64, 32)
    radiance = np.where(d[..., :1] > 0.3, 1.0, 0.05) * np.ones(3)  # window on the +X side of the room
    return sh_project(radiance, d, np.arcsin(d[..., 1]))


def test_sh_irradiance_points_at_the_light():
    sh = bright_side_sh()
    assert irradiance(sh, np.array([1.0, 0, 0]))[0] > 3 * irradiance(sh, np.array([-1.0, 0, 0]))[0]


def test_relight_follows_phone_rotation():
    sh = bright_side_sh()
    alpha = disc(r=50)
    fg = np.full((120, 160, 3), 128, np.uint8)
    left, right = (slice(55, 65), slice(40, 50)), (slice(55, 65), slice(110, 120))
    facing_fwd = relight(fg, alpha, np.eye(3), sh, 1.0)
    assert facing_fwd[right].mean() > facing_fwd[left].mean() + 10      # light from the right
    turned = relight(fg, alpha, q_to_mat(q_axis_angle([0, 1, 0], np.pi)), sh, 1.0)
    assert turned[left].mean() > turned[right].mean() + 10              # turn around: light swaps sides
    assert relight(fg, alpha, np.eye(3), sh, 0.0) is fg


def test_light_wrap_touches_only_the_edge():
    alpha = disc()
    img = np.zeros((120, 160, 3), np.uint8)
    bg = np.full((120, 160, 3), 255, np.uint8)
    out = light_wrap(img, alpha, bg, 0.5)
    assert out[60, 80].max() < 5 and out[60, 80 + 36].max() > 20
