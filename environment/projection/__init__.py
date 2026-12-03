"""Equirectangular <-> cubemap / perspective sampling with cv2.remap, plus panorama colour correction.

Axis convention (shared by every module): right-handed, +X right, +Y up, -Z forward (Three.js/OpenGL).
Equirect column u maps to longitude -pi..pi with the image centre looking down -Z; row v maps to
latitude +pi/2 (top) .. -pi/2 (bottom).
"""
import cv2
import numpy as np

FACES = ("px", "nx", "py", "ny", "pz", "nz")  # Three.js CubeTexture order


def equirect_coords(dirs, width, height):
    """Directions (...,3), any length, -> float32 pixel coords (map_x, map_y) in a width x height equirect."""
    x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
    lon = np.arctan2(x, -z)
    lat = np.arctan2(y, np.hypot(x, z))  # scale-invariant, so callers can skip normalising
    map_x = ((lon + np.pi) / (2 * np.pi) * width - 0.5).astype(np.float32)
    map_y = ((np.pi / 2 - lat) / np.pi * height - 0.5).astype(np.float32)
    return map_x, map_y


def equirect_dirs(width, height):
    """Unit direction for every pixel centre of a width x height equirect (H, W, 3)."""
    lon = (np.arange(width) + 0.5) / width * 2 * np.pi - np.pi
    lat = np.pi / 2 - (np.arange(height) + 0.5) / height * np.pi
    lon, lat = np.meshgrid(lon, lat)
    return np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), -np.cos(lat) * np.cos(lon)], -1).astype(np.float32)


def sample_equirect(img, dirs, interpolation=cv2.INTER_LINEAR):
    """Sample an equirect image along unit directions; longitude wraps seamlessly."""
    h, w = img.shape[:2]
    map_x, map_y = equirect_coords(dirs, w, h)
    # one wrapped column each side so bilinear lookups across the +-180 deg seam stay correct
    padded = np.concatenate([img[:, -1:], img, img[:, :1]], axis=1)
    return cv2.remap(padded, map_x + 1, map_y, interpolation, borderMode=cv2.BORDER_REPLICATE)


def face_dirs(face, size):
    """Unit directions for a cubemap face (OpenGL cubemap convention), (size, size, 3)."""
    a = (np.arange(size) + 0.5) / size * 2 - 1
    a, b = np.meshgrid(a, a)  # a: right, b: down
    one = np.ones_like(a)
    d = {
        "px": (one, -b, -a), "nx": (-one, -b, a),
        "py": (a, one, b), "ny": (a, -one, -b),
        "pz": (a, -b, one), "nz": (-a, -b, -one),
    }[face]
    d = np.stack(d, -1)
    return (d / np.linalg.norm(d, axis=-1, keepdims=True)).astype(np.float32)


def equirect_to_cubemap(img, size=None):
    size = size or img.shape[1] // 4
    return {f: sample_equirect(img, face_dirs(f, size)) for f in FACES}


def face_index(width, height):
    """Index into FACES of the cubemap face each equirect pixel falls on, (H, W) int."""
    d = equirect_dirs(width, height)
    major = np.argmax(np.abs(d), axis=-1)
    negative = np.take_along_axis(d, major[..., None], -1)[..., 0] <= 0
    return major * 2 + negative


def cubemap_to_equirect(faces, width, height):
    """Reproject six faces (images or float maps) into one equirect of width x height."""
    d = equirect_dirs(width, height)
    idx = face_index(width, height)
    sample = next(iter(faces.values()))
    size = sample.shape[0]
    out = np.zeros((height, width) + sample.shape[2:], sample.dtype)
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        # inverse of face_dirs: (a, b) in [-1, 1] for the face each direction hits
        uv = {
            "px": (-z / x, -y / x), "nx": (-z / x, y / x),
            "py": (x / y, z / y), "ny": (-x / y, z / y),
            "pz": (x / z, -y / z), "nz": (x / z, y / z),
        }
    sel = {f: idx == i for i, f in enumerate(FACES)}
    for f in FACES:
        a, b = uv[f]
        mx = np.nan_to_num((a + 1) / 2 * size - 0.5).astype(np.float32)
        my = np.nan_to_num((b + 1) / 2 * size - 0.5).astype(np.float32)
        warped = cv2.remap(faces[f], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out[sel[f]] = warped[sel[f]]
    return out


def perspective_rays(width, height, fov_deg):
    """Camera-space unit rays for a pinhole camera looking down -Z with horizontal FOV fov_deg."""
    f = (width / 2) / np.tan(np.radians(fov_deg) / 2)
    xs = (np.arange(width) + 0.5 - width / 2) / f
    ys = -(np.arange(height) + 0.5 - height / 2) / f
    xs, ys = np.meshgrid(xs, ys)
    d = np.stack([xs, ys, -np.ones_like(xs)], -1)
    return (d / np.linalg.norm(d, axis=-1, keepdims=True)).astype(np.float32)


def correct(img, white_balance=True, exposure=True, max_gain=1.4):
    """Restrained gray-world white balance and exposure correction for an 8-bit BGR image."""
    out = img.astype(np.float32)
    if white_balance:
        means = out.reshape(-1, 3).mean(0)
        gains = np.clip(means.mean() / np.maximum(means, 1e-3), 1 / max_gain, max_gain)
        out *= gains
    if exposure:
        lum = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
        gain = np.clip(118.0 / max(np.median(lum), 1.0), 1 / max_gain, max_gain)
        out *= gain
    return np.clip(out, 0, 255).astype(np.uint8)
