# RoomSpace

Panorama-driven, pose-aware virtual background for video calls. Local-first, CPU-only baseline for
Windows 10/11 + an Android phone. Design: [docs/roomspace_system_design-1.pdf](docs/roomspace_system_design-1.pdf).

RoomSpace is an integration layer (spec §5): OpenCV, onnxruntime, MediaPipe, trimesh, Three.js, aiohttp,
pyvirtualcam/OBS and CameraX/ARCore do the real work.

## Layout

```
android-capture/   Android camera + pose sender
host/              live path: app, ingest, sync, segmentation, compositing, postfx, obs
environment/       offline path: importer, projection, depth, geometry, renderer
models/            model manifests (weights are fetched, not committed)
environments/      user environment packages
config/            default.json (+ optional local.json overrides)
tests/  docs/
```

## Setup

```
pip install -r requirements.txt
pytest -q
```
