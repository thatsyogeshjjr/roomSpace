"""Live background: the selected environment seen from the tracked pose (spec §9.3, ADR-0004).

Rotation re-samples the corrected panorama with cv2.remap. Translation uses the packaged depth field:
for each output ray from t, two fixed-point steps of P = t + r(dir) * d find the surface it hits, and
the panorama is sampled in that direction. Rays that land behind foreground objects simply sample the
panorama, i.e. the panorama is the disocclusion fallback; nothing is inpainted.
"""
import json

import cv2
import numpy as np

from environment.depth import R_MAX, read_png16
from environment.projection import equirect_dirs, perspective_rays, sample_equirect
from host.relight import sh_project

DEPTH_SAMPLE_WIDTH = 512


class EnvironmentRenderer:
    def __init__(self, env_dir, width, height, fov_deg=70, render_scale=0.5):
        manifest = json.loads((env_dir / "manifest.json").read_text())
        settings = json.loads((env_dir / "settings.json").read_text())
        self.pano = cv2.imread(str(env_dir / "corrected_panorama.jpg"))
        if self.pano is None:
            raise FileNotFoundError(f"{env_dir} has no corrected panorama; prepare it first")
        self.radius = None
        if (manifest.get("depth") or {}).get("status") == "ok":
            d = read_png16(env_dir / "depth" / "equirect.png") * R_MAX
            self.radius = cv2.resize(d, (DEPTH_SAMPLE_WIDTH, DEPTH_SAMPLE_WIDTH // 2), interpolation=cv2.INTER_AREA)
        y = np.radians(settings.get("yaw_offset_deg", 0.0))
        p = np.radians(settings.get("default_pitch_deg", 0.0))
        ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
        rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
        self.base = ry @ rx  # environment heading/pitch alignment chosen by the user
        self.out_size = (width, height)
        if height > width:  # portrait phone: the configured FOV spans the long side, as on a landscape view
            fov_deg = np.degrees(2 * np.arctan(np.tan(np.radians(fov_deg) / 2) * width / height))
        self.rays = perspective_rays(max(int(width * render_scale), 16), max(int(height * render_scale), 9), fov_deg)
        self._light_dirs = equirect_dirs(64, 32)
        self._light_lat = np.arcsin(self._light_dirs[..., 1])
        self._light, self._light_key = None, None

    @property
    def has_depth(self):
        return self.radius is not None

    def _from(self, d, t):
        """Panorama lookup directions for rays d leaving position t (identity without depth/translation)."""
        if self.has_depth and np.linalg.norm(t) > 1e-6:
            t = np.asarray(t, np.float32)
            q = d
            for _ in range(2):
                # q need not be unit length: sampling only uses its direction
                q = t + sample_equirect(self.radius, q)[..., None] * d
            return q
        return d

    def cam_to_room(self, rot=np.eye(3)):
        return self.base @ rot

    def render(self, rot=np.eye(3), t=np.zeros(3)):
        d = self.rays @ self.cam_to_room(rot).T.astype(np.float32)
        img = sample_equirect(self.pano, self._from(d, t))
        return cv2.resize(img, self.out_size, interpolation=cv2.INTER_LINEAR)

    def room_light(self, t=np.zeros(3)):
        """SH irradiance of the room as seen from position t, so lighting follows the camera's location."""
        key = tuple(np.round(np.asarray(t, float), 2))
        if key != self._light_key:
            d = self._light_dirs
            lin = (sample_equirect(self.pano, self._from(d, t)).astype(np.float32) / 255) ** 2.2
            self._light, self._light_key = sh_project(lin, d, self._light_lat), key
        return self._light
