import cv2
import numpy as np

from environment.projection import (FACES, correct, cubemap_to_equirect, equirect_coords, equirect_dirs,
                                    equirect_to_cubemap, face_dirs, perspective_rays)


def test_dirs_and_coords_are_inverse():
    d = equirect_dirs(64, 32)
    mx, my = equirect_coords(d, 64, 32)
    gx, gy = np.meshgrid(np.arange(64), np.arange(32))
    assert np.allclose(mx, gx, atol=1e-3) and np.allclose(my, gy, atol=1e-3)


def test_forward_is_minus_z_and_image_centre():
    mx, my = equirect_coords(np.array([[0, 0, -1.0]]), 1600, 800)
    assert abs(mx[0] - 799.5) < 1e-3 and abs(my[0] - 399.5) < 1e-3
    centre = perspective_rays(9, 9, 60)[4, 4]
    assert np.allclose(centre, [0, 0, -1])


def test_faces_point_along_their_axis():
    axes = {"px": [1, 0, 0], "nx": [-1, 0, 0], "py": [0, 1, 0], "ny": [0, -1, 0], "pz": [0, 0, 1], "nz": [0, 0, -1]}
    for f in FACES:
        assert np.allclose(face_dirs(f, 3)[1, 1], axes[f], atol=1e-6)


def test_cubemap_roundtrip_on_reference(pano):
    img = cv2.imread(str(pano))
    faces = equirect_to_cubemap(img, 400)
    assert set(faces) == set(FACES) and faces["pz"].shape == (400, 400, 3)
    back = cubemap_to_equirect(faces, 1600, 800)
    # ignore the poles where cubemap resolution per equirect pixel is lowest
    err = np.abs(back[100:700].astype(int) - img[100:700].astype(int)).mean()
    assert err < 6, err


def test_correct_is_restrained_and_balances():
    img = np.full((10, 10, 3), (60, 120, 160), np.uint8)
    out = correct(img)
    assert out.reshape(-1, 3).mean(0).std() < img.reshape(-1, 3).mean(0).std()
    assert np.array_equal(correct(img, white_balance=False, exposure=False), img)
