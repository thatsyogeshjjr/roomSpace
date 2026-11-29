from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
# the user-supplied 1600x800 bedroom panorama (design doc Fig. 1)
PANO = next((ROOT / "img").glob("*.jpeg"))


@pytest.fixture
def pano():
    return PANO
