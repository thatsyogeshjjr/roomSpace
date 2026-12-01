"""Download model weights listed in models/*.json and verify their sha256: python -m models.fetch"""
import hashlib
import urllib.request

from models import WEIGHTS, manifests


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    WEIGHTS.mkdir(exist_ok=True)
    for m in manifests():
        dest = WEIGHTS / m["file"]
        if not dest.exists():
            print(f"downloading {m['id']} ({m['licence']}) ...")
            tmp = dest.with_suffix(".part")
            urllib.request.urlretrieve(m["url"], tmp)
            tmp.replace(dest)
        digest = sha256(dest)
        if digest != m["sha256"]:
            dest.unlink()
            raise SystemExit(f"{m['id']}: checksum mismatch ({digest}); file removed")
        print(f"{m['id']}: ok")


if __name__ == "__main__":
    main()
