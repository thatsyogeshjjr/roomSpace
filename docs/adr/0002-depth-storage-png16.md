# ADR-0002: Store depth as 16-bit PNG instead of EXR

Status: accepted (29 Nov 2026)

## Context
Spec §7.4 shows `depth/*.exr` but allows the format to follow the runtime stack. OpenCV's EXR codec is
disabled by default in `opencv-python` builds (needs `OPENCV_IO_ENABLE_OPENEXR`) and the OpenEXR Python
bindings are not installed on the target machine.

## Decision
Depth is relative (spec §7.3), normalised to 0..1 and written as 16-bit PNG via `cv2.imwrite`
(65 536 levels — ample for a normalised field). Files: `depth/{px,nx,py,ny,pz,nz}.png` plus
`depth/equirect.png` (merged spherical field used by the live renderer and the mesh builder).

## Consequences
No extra dependency; values are never interpreted as metres. Switching to EXR later only touches
`environment/depth/__init__.py`.
