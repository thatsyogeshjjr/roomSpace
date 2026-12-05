# Dependencies and licences

Spec §5.4 / §16: every capability comes from an existing project. Code and model-weight licences are
listed separately — check both again before redistributing an installer.

| Capability (spec §5.3) | Dependency | Code licence | Weights / notes |
|---|---|---|---|
| Panorama projection, image transforms, mask refinement, post-FX | OpenCV (`opencv-python`) | Apache-2.0 | — |
| Arrays | NumPy | BSD-3 | — |
| Depth inference runtime | onnxruntime (CPU EP) | MIT | — |
| Depth model | Depth Anything V2 **Small** (ONNX export, `onnx-community/depth-anything-v2-small`) | Apache-2.0 | Small is Apache-2.0; Base/Large are CC-BY-NC-4.0 — do **not** swap in without review |
| Person matting (default) | MODNet via onnxruntime (`Xenova/modnet` ONNX export) | Apache-2.0 | MODNet weights Apache-2.0; RVM was rejected because it is GPL-3.0 |
| Optional iGPU inference | OpenVINO (runs MODNet on Intel Iris Xe; CPU onnxruntime path used without it) | Apache-2.0 | — |
| Face detection (head guard) | YuNet `face_detection_yunet_2023mar.onnx` via OpenCV `FaceDetectorYN` | MIT | opencv_zoo; keeps the face (and learnt hair) in the matte |
| Person segmentation (fallback) | MediaPipe Tasks `ImageSegmenter` | Apache-2.0 | `selfie_segmenter.tflite`, Apache-2.0 (model card) |
| Depth mesh / GLB export | trimesh | MIT | replaces Open3D (not needed for a displaced sphere; see ADR-0003) |
| Image I/O | Pillow | MIT-CMU (HPND) | — |
| Local web server, WebSockets | aiohttp | Apache-2.0 | — |
| 3D preview renderer | Three.js (vendored in `environment/renderer/vendor`) | MIT | — |
| Virtual camera | OBS Studio Virtual Camera via pyvirtualcam | OBS: GPL-2.0 (used as a separate installed app); pyvirtualcam: GPL-2.0 | install OBS separately |
| Android camera | CameraX | Apache-2.0 | — |
| Android pose (optional) | ARCore SDK | proprietary Google SDK terms | optional path only (spec §8.2) |
| Android WebSocket | OkHttp | Apache-2.0 | — |
| Tests | pytest | MIT | — |

Custom (RoomSpace-owned) modules are listed in `docs/adr/0001-integration-boundaries.md`.
