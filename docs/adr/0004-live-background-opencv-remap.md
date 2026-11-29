# ADR-0004: Live background via OpenCV remap; Three.js for the interactive preview

Status: accepted (29 Nov 2026)

## Context
Spec §13 suggests a browser Three.js renderer. The compositor runs in Python/OpenCV, so every rendered
WebGL frame would have to be read back from the browser and shipped to Python (canvas → encode → socket →
decode), adding a frame of latency and CPU on a CPU-only baseline.

## Decision
- Live path: the background for each output frame is produced by `cv2.remap` of the corrected
  equirectangular panorama. Rotation comes from the pose; small translation uses the packaged depth
  field (two fixed-point steps of `P = r(d)·d`, spec §7.3). Disoccluded rays simply sample the panorama,
  which is the fallback the spec requires (§9.3).
- Preview / library UI: Three.js loads `scene/depth_mesh.glb` (or the plain sphere when depth is
  missing) with mouse yaw/pitch (P0) and a parallax slider.

## Consequences
No rendering engine is written: both paths are thin uses of OpenCV and Three.js. If a GPU path is added
later, the remap can be replaced by a native/WebGL renderer behind `host/render.py`.
