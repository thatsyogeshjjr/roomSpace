"""Model manifests (committed) and weights (downloaded into models/weights/, git-ignored)."""
import json
from pathlib import Path

DIR = Path(__file__).resolve().parent
WEIGHTS = DIR / "weights"


def manifest(model_id):
    return json.loads((DIR / f"{model_id}.json").read_text())


def manifests():
    return [json.loads(p.read_text()) for p in sorted(DIR.glob("*.json"))]


def weights_path(model_id):
    """Path to the downloaded weights, or None when not fetched yet."""
    p = WEIGHTS / manifest(model_id)["file"]
    return p if p.exists() else None
