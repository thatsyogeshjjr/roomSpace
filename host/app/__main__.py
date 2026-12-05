"""RoomSpace host: python -m host.app [--lan] [--webcam N]"""
import argparse

from aiohttp import web

from environment.importer import Library
from environment.prepare import Jobs
from host import config
from host.app.server import make_app
from host.ingest import LiveInputs, WebcamSource
from host.pipeline import Pipeline


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lan", action="store_true", help="accept the phone over Wi-Fi (UI stays local-only)")
    ap.add_argument("--port", type=int)
    ap.add_argument("--webcam", type=int, metavar="INDEX", help="use a local camera instead of the phone")
    args = ap.parse_args()
    cfg = config.load()
    lib = Library(config.ROOT / cfg["environments_dir"])
    inputs = LiveInputs(cfg)
    pipeline = Pipeline(cfg, lib, inputs).start()
    webcam = None
    if args.webcam is not None or cfg["video"]["source"] == "webcam":
        v = cfg["video"]
        idx = args.webcam if args.webcam is not None else v["webcam_index"]
        webcam = WebcamSource(inputs, idx, v["width"], v["height"]).start()

    async def on_cleanup(_):
        pipeline.stop()
        if webcam:
            webcam.stop()

    app = make_app(lib, Jobs(lib), pipeline, inputs)
    app.on_cleanup.append(on_cleanup)
    host = "0.0.0.0" if args.lan else cfg["server"]["host"]
    port = args.port or cfg["server"]["port"]
    vc = pipeline.output.status()
    print(f"RoomSpace UI:        http://127.0.0.1:{port}")
    print(f"Phone session token: {inputs.token}", flush=True)
    print(f"Virtual camera:      {'active (' + str(vc['device']) + ')' if vc['active'] else vc['error'] or 'disabled'}", flush=True)
    web.run_app(app, host=host, port=port, print=None)


if __name__ == "__main__":
    main()
