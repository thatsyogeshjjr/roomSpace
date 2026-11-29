"""Configuration: config/default.json, overridden key-by-key by config/local.json if present."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _merge(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load(root=ROOT):
    cfg = json.loads((root / "config" / "default.json").read_text())
    local = root / "config" / "local.json"
    if local.exists():
        _merge(cfg, json.loads(local.read_text()))
    return cfg
