"""2.5D environment asset: UV sphere displaced by the depth radius, P = r(theta, phi) d(theta, phi) (spec §7.3)."""
import cv2
import numpy as np
import trimesh
from PIL import Image

from environment.depth import R_MAX
from environment.projection import perspective_rays, sample_equirect

# triangles spanning a radius jump bigger than this are dropped instead of stretched; the viewer shows
# the plain panorama sphere behind the mesh through those gaps (spec §9.3 fallback)
MAX_EDGE_RATIO = 1.6


def build_mesh(texture_bgr, radius=None, cols=256, rows=128, max_texture_width=2048):
    """radius: equirect float map of normalised radius (value * R_MAX), or None for a unit sphere."""
    lon = np.linspace(-np.pi, np.pi, cols + 1)
    lat = np.linspace(np.pi / 2, -np.pi / 2, rows + 1)
    lon, lat = np.meshgrid(lon, lat)
    dirs = np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), -np.cos(lat) * np.cos(lon)], -1)
    if radius is None:
        r = np.ones(lon.shape)
    else:
        h, w = radius.shape
        r = cv2.remap(radius.astype(np.float32),
                      ((lon + np.pi) / (2 * np.pi) * w - 0.5).astype(np.float32).clip(0, w - 1),
                      ((np.pi / 2 - lat) / np.pi * h - 0.5).astype(np.float32).clip(0, h - 1),
                      cv2.INTER_LINEAR) * R_MAX
    verts = (dirs * r[..., None]).reshape(-1, 3)
    uv = np.stack([np.linspace(0, 1, cols + 1)[None].repeat(rows + 1, 0),
                   1 - np.linspace(0, 1, rows + 1)[:, None].repeat(cols + 1, 1)], -1).reshape(-1, 2)

    idx = np.arange((rows + 1) * (cols + 1)).reshape(rows + 1, cols + 1)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    # wound to face inward: the camera sits at the origin looking at the inside of the sphere
    tris = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([b, d, c], -1).reshape(-1, 3)])
    rv = r.reshape(-1)[tris]
    tris = tris[rv.max(1) / np.maximum(rv.min(1), 1e-6) <= MAX_EDGE_RATIO]

    tex = texture_bgr
    if tex.shape[1] > max_texture_width:
        tex = cv2.resize(tex, (max_texture_width, max_texture_width // 2), interpolation=cv2.INTER_AREA)
    image = Image.fromarray(cv2.cvtColor(tex, cv2.COLOR_BGR2RGB))
    return trimesh.Trimesh(verts, tris, visual=trimesh.visual.TextureVisuals(uv=uv, image=image), process=False)


def export_glb(mesh, path, texture_bgr):
    """GLB with the depth mesh plus a plain far sphere ("fallback") showing through dropped triangles."""
    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name="depth", geom_name="depth")
    far = build_mesh(texture_bgr, None, cols=128, rows=64)
    far.apply_scale(R_MAX * 1.02)
    scene.add_geometry(far, node_name="fallback", geom_name="fallback")
    path.write_bytes(trimesh.exchange.gltf.export_glb(scene))


def preview(texture_bgr, yaw_deg=0.0, size=(640, 360), fov_deg=80):
    rays = perspective_rays(*size, fov_deg)
    y = np.radians(yaw_deg)
    rot = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]], np.float32)
    return sample_equirect(texture_bgr, rays @ rot.T)
