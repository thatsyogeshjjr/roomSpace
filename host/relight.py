"""Approximate relighting of the person by the virtual room (spec §10, "later version" items made cheap).

The room's light is the environment panorama seen from the virtual camera's position, reduced to
9 spherical-harmonic irradiance coefficients (Ramamoorthi & Hanrahan 2001). The person's surface
normals are approximated by "inflating" the matte (distance transform -> dome height -> gradient), then
rotated into the room by the current pose. Shading = irradiance(normal) relative to the irradiance
facing the camera, so turning the phone moves the light across the face (window side brighter, red
wall tints the cheek). It is perceptual, not physically exact.
"""
import cv2
import numpy as np

_A = np.array([np.pi] + [2 * np.pi / 3] * 3 + [np.pi / 4] * 5)  # cosine-lobe convolution per band
GAIN_LIMITS = (0.45, 1.8)
WORK_WIDTH = 96  # shading is low-frequency; the gain map is upsampled


def sh_basis(n):
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    return np.stack([np.full_like(x, 0.282095), 0.488603 * y, 0.488603 * z, 0.488603 * x,
                     1.092548 * x * y, 1.092548 * y * z, 0.315392 * (3 * z * z - 1),
                     1.092548 * x * z, 0.546274 * (x * x - y * y)], -1)


def sh_project(radiance, dirs, lat):
    """radiance (H, W, 3) linear, dirs (H, W, 3) unit, lat (H, W) -> (9, 3) radiance SH coefficients."""
    h, w = lat.shape
    d_omega = (2 * np.pi / w) * (np.pi / h) * np.cos(lat)
    basis = sh_basis(dirs) * d_omega[..., None]
    return np.einsum("hwk,hwc->kc", basis, radiance)


def irradiance(sh, normals):
    """Irradiance (..., 3) for unit normals (..., 3)."""
    return np.maximum(sh_basis(normals) @ (sh * _A[:, None]), 0)


def pseudo_normals(alpha):
    """Camera-space normals (+Z toward the camera) of the matte "inflated" into domes, (H, W, 3)."""
    hard = (alpha > 0.5).astype(np.uint8)
    dist = cv2.distanceTransform(hard, cv2.DIST_L2, 5)
    r = max(float(dist.max()), 1.0)
    height = np.sqrt(np.clip(r * r - (r - dist) ** 2, 0, None))  # dome: a disc of radius r -> hemisphere
    height = cv2.GaussianBlur(height, (0, 0), max(1.0, r * 0.08))
    gx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3) / 8
    n = np.stack([-gx, gy, np.ones_like(gx)], -1)  # image y points down, camera y up
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def relight(fg, alpha, cam_to_room, sh, strength=0.6):
    """Multiply the foreground by the room's directional irradiance; returns 8-bit BGR."""
    if strength <= 0 or sh is None:
        return fg
    f = WORK_WIDTH / fg.shape[1]
    a = cv2.resize(alpha, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    if (a > 0.5).sum() < 20:
        return fg
    n_room = pseudo_normals(a) @ cam_to_room.T
    e = irradiance(sh, n_room)
    e_front = irradiance(sh, cam_to_room @ np.array([0.0, 0.0, 1.0]))
    gain = e / max(float(e_front.mean()), 1e-6)  # directional shading + room colour, front-lit brightness kept
    gain = np.clip(1 + strength * (gain - 1), *GAIN_LIMITS) ** (1 / 2.2)  # linear-light gain applied to sRGB
    # 8-bit gain (x128) and a saturating scaled multiply: same result as float maths, several times faster
    gain = cv2.resize((gain * 128).astype(np.uint8), fg.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    return cv2.multiply(fg, gain, scale=1 / 128)
