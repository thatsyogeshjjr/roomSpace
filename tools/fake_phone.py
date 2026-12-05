"""Simulated phone for testing without Android: streams an image (or a video file) plus a slowly
turning, slightly translating pose using the real wire protocol.

python -m tools.fake_phone --token TOKEN path/to/person.jpg [--url ws://127.0.0.1:8765] [--seconds 20]
"""
import argparse
import asyncio
import json
import math
import time

import aiohttp
import cv2


async def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", help="image or video file")
    ap.add_argument("--token", required=True)
    ap.add_argument("--url", default="ws://127.0.0.1:8765")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--fps", type=float, default=15)
    args = ap.parse_args()
    cap = cv2.VideoCapture(args.source)
    still = cv2.imread(args.source)
    async with aiohttp.ClientSession() as s, s.ws_connect(f"{args.url}/ws/phone?token={args.token}") as ws:
        await ws.send_str(json.dumps({"type": "hello", "device": "fake_phone", "pose_source": "arcore"}))
        start = time.monotonic()
        while (el := time.monotonic() - start) < args.seconds:
            frame = still
            if frame is None:
                ok, frame = cap.read()
                if not ok:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
            t = time.monotonic_ns()
            yaw = 0.5 * math.sin(el * 0.6)  # look left/right
            await ws.send_str(json.dumps({"type": "pose", "t": t, "q": [0, math.sin(yaw / 2), 0, math.cos(yaw / 2)],
                                          "p": [0.3 * math.sin(el * 0.9), 0, 0], "state": "tracking", "frame": "arcore"}))
            await ws.send_bytes(t.to_bytes(8, "little") + cv2.imencode(".jpg", frame)[1].tobytes())
            await asyncio.sleep(1 / args.fps)


if __name__ == "__main__":
    asyncio.run(main())
