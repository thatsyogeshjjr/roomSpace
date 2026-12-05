"""End-to-end CPU profile of the live pipeline (spec §14, P7): per-stage timings, sustained frame rate,
latency and memory, measured on the complete pipeline rather than inferred from components.

python -m tools.profile [--env ENV_ID] [--image person.jpg] [--seconds 10] [--vcam]
"""
import argparse
import os
import time

import cv2
import numpy as np

from environment.importer import Library
from host import config
from host.ingest import LiveInputs
from host.pipeline import Pipeline
from host.sync import q_axis_angle


def rss_mb():
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 2**20
    except ImportError:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--env", help="environment id (default: library default)")
    ap.add_argument("--image", help="camera stand-in image; default: synthetic frame")
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--vcam", action="store_true", help="also publish to the OBS virtual camera")
    args = ap.parse_args()
    cfg = config.load()
    cfg["output"]["virtual_camera"] = args.vcam
    lib = Library(config.ROOT / cfg["environments_dir"])
    inputs = LiveInputs(cfg)
    p = Pipeline(cfg, lib, inputs)
    if args.vcam:
        p.output.start()
    p.select(args.env or lib.default())
    frame = cv2.imread(args.image) if args.image else np.full((720, 1280, 3), 128, np.uint8)
    w, h = p.size
    stages, totals, lat = {}, [], []
    end = time.perf_counter() + args.seconds
    while time.perf_counter() < end:
        now = time.monotonic_ns()
        el = now / 1e9
        inputs.frames.push(now, frame)
        inputs.poses.add(now, q_axis_angle([0, 1, 0], 0.5 * np.sin(el)), [0.3 * np.sin(el * 0.9), 0, 0], "tracking", "arcore")
        t0 = time.perf_counter()
        p.step(now)
        totals.append(time.perf_counter() - t0)
        lat.append((time.monotonic_ns() - now) / 1e6)
        for k, v in p.timings.items():
            stages.setdefault(k, []).append(v)
    vcam = p.output.status()["active"]
    p.output.close()
    ms = np.array(totals) * 1000
    print(f"output {w}x{h}, environment {p.env_id}, depth={'yes' if p.renderer and p.renderer.has_depth else 'no'}, "
          f"segmentation={'on' if p.seg.available else 'off'}, vcam={'on' if vcam else 'off'}")
    print(f"frames: {len(ms)}  mean {ms.mean():.1f} ms  p95 {np.percentile(ms, 95):.1f} ms  "
          f"max sustainable {1000 / ms.mean():.1f} FPS (target {p.fps})")
    print(f"capture->output latency: mean {np.mean(lat):.1f} ms  p95 {np.percentile(lat, 95):.1f} ms")
    for k, v in stages.items():
        print(f"  {k:10s} mean {np.mean(v):6.1f} ms  p95 {np.percentile(v, 95):6.1f} ms")
    mem = rss_mb()
    print(f"memory (RSS): {mem:.0f} MB" if mem else "memory (RSS): n/a (pip install psutil)")


if __name__ == "__main__":
    main()
