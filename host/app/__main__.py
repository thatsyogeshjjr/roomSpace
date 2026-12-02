"""RoomSpace host: python -m host.app [--lan]"""
import argparse

from aiohttp import web

from environment.importer import Library
from environment.prepare import Jobs
from host import config
from host.app.server import make_app


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lan", action="store_true", help="listen on all interfaces so a phone on Wi-Fi can connect")
    ap.add_argument("--port", type=int)
    args = ap.parse_args()
    cfg = config.load()
    lib = Library(config.ROOT / cfg["environments_dir"])
    app = make_app(lib, Jobs(lib))
    host = "0.0.0.0" if args.lan else cfg["server"]["host"]
    port = args.port or cfg["server"]["port"]
    print(f"RoomSpace UI: http://127.0.0.1:{port}")
    web.run_app(app, host=host, port=port, print=None)


if __name__ == "__main__":
    main()
