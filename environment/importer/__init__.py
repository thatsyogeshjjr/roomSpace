"""Environment library: validate, package, index and manage panoramas (spec §7.1, §7.4, §7.5, FR-01/02/11)."""
import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

SUPPORTED_EXT = {".jpg", ".jpeg", ".png"}
SUPPORTED_PROJECTIONS = {"equirectangular"}
MIN_SIZE = (512, 256)
ASPECT_TOLERANCE = 0.01
# renderer axis convention shared by projection, depth, geometry and the live renderer
AXIS_CONVENTION = "right-handed, +Y up, -Z forward (Three.js/OpenGL)"


class ImportFailed(Exception):
    def __init__(self, stage, message):
        super().__init__(f"{stage}: {message}")
        self.stage = stage


class Duplicate(ImportFailed):
    def __init__(self, env_id):
        super().__init__("duplicate", f"already imported as {env_id}")
        self.env_id = env_id


def validate(path, projection=None):
    """Check file, dimensions, colour mode and projection. Returns facts for the manifest."""
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED_EXT:
        raise ImportFailed("validate", f"unsupported file type {path.suffix!r}; use JPEG or PNG")
    data = path.read_bytes()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ImportFailed("validate", "file is not a readable image")
    h, w = img.shape[:2]
    channels = 1 if img.ndim == 2 else img.shape[2]
    if w < MIN_SIZE[0] or h < MIN_SIZE[1]:
        raise ImportFailed("validate", f"{w}x{h} is below the {MIN_SIZE[0]}x{MIN_SIZE[1]} minimum")
    two_to_one = abs(w / h - 2) <= 2 * ASPECT_TOLERANCE
    if projection is None:
        if not two_to_one:
            raise ImportFailed("projection", f"{w}x{h} is not 2:1; confirm the projection manually")
        projection = "equirectangular"
    if projection not in SUPPORTED_PROJECTIONS:
        raise ImportFailed("projection", f"projection {projection!r} is not supported in this release")
    return {
        "width": w,
        "height": h,
        "channels": channels,
        "bit_depth": img.dtype.itemsize * 8,
        "projection": projection,
        "projection_confirmed_by_user": not two_to_one or None,
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "environment"


class Library:
    """Directory of environment packages: <root>/<env-id>/manifest.json (+ assets)."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._index = self.root / "library.json"

    # --- index -------------------------------------------------------------------------------
    def _read_index(self):
        return json.loads(self._index.read_text()) if self._index.exists() else {"default": None}

    def _write_index(self, index):
        self._index.write_text(json.dumps(index, indent=2))

    def path(self, env_id):
        p = self.root / env_id
        if not (p / "manifest.json").exists():
            raise KeyError(env_id)
        return p

    def manifest(self, env_id):
        return json.loads((self.path(env_id) / "manifest.json").read_text())

    def write_manifest(self, env_id, manifest):
        (self.path(env_id) / "manifest.json").write_text(json.dumps(manifest, indent=2))

    def update_manifest(self, env_id, **fields):
        m = self.manifest(env_id)
        m.update(fields)
        self.write_manifest(env_id, m)
        return m

    def list(self):
        default = self._read_index()["default"]
        out = []
        for d in sorted(self.root.iterdir()):
            if (d / "manifest.json").exists():
                m = json.loads((d / "manifest.json").read_text())
                m["default"] = m["id"] == default
                out.append(m)
        return out

    # --- operations --------------------------------------------------------------------------
    def add(self, src, name=None, projection=None, yaw_offset_deg=0.0):
        src = Path(src)
        facts = validate(src, projection)
        for m in self.list():
            if m["source"]["sha256"] == facts["sha256"]:
                raise Duplicate(m["id"])
        name = name or src.stem
        env_id = f"{_slug(name)}-{facts['sha256'][:8]}"
        d = self.root / env_id
        d.mkdir()
        # original kept byte-for-byte; every generated asset can be rebuilt from it
        source_file = "source_panorama" + src.suffix.lower()
        shutil.copyfile(src, d / source_file)
        manifest = {
            "id": env_id,
            "name": name,
            "status": "imported",
            "error": None,
            "source": {"file": source_file, "original_name": src.name, **facts},
            "coordinate_convention": AXIS_CONVENTION,
            "capture_origin": [0.0, 0.0, 0.0],
            "scale_convention": "relative (normalised depth, not metres)",
            "depth": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        (d / "manifest.json").write_text(json.dumps(manifest, indent=2))
        settings = {"yaw_offset_deg": yaw_offset_deg, "default_pitch_deg": 0.0,
                    "white_balance": True, "exposure": True, "parallax_scale": None}
        (d / "settings.json").write_text(json.dumps(settings, indent=2))
        if self._read_index()["default"] is None:
            self.set_default(env_id)
        return env_id

    def settings(self, env_id):
        return json.loads((self.path(env_id) / "settings.json").read_text())

    def update_settings(self, env_id, **fields):
        s = self.settings(env_id)
        s.update(fields)
        (self.path(env_id) / "settings.json").write_text(json.dumps(s, indent=2))
        return s

    def rename(self, env_id, name):
        if not name.strip():
            raise ValueError("name must not be empty")
        return self.update_manifest(env_id, name=name.strip())

    def delete(self, env_id):
        shutil.rmtree(self.path(env_id))
        index = self._read_index()
        if index["default"] == env_id:
            remaining = [m["id"] for m in self.list()]
            index["default"] = remaining[0] if remaining else None
            self._write_index(index)

    def set_default(self, env_id):
        self.path(env_id)
        index = self._read_index()
        index["default"] = env_id
        self._write_index(index)

    def default(self):
        return self._read_index()["default"]
