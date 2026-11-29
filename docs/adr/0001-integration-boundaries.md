# ADR-0001: RoomSpace owns only integration code

Status: accepted (29 Nov 2026)

## Decision
Per spec §5, RoomSpace-owned code is limited to:

| Module | Why it is ours |
|---|---|
| `environment/importer` | environment library: validation, packaging, indexing, jobs |
| `environment/projection` | thin calls to `cv2.remap` with RoomSpace's axis convention |
| `environment/depth` | onnxruntime adapter + per-face normalisation / seam merge |
| `environment/geometry` | builds the §7.3 displaced sphere with trimesh |
| `environment/renderer` | Three.js page: library UI, preview, controls |
| `host/ingest`, `host/sync` | wire protocol, timestamped buffers, pose frame conversion |
| `host/segmentation` | MediaPipe adapter + OpenCV mask clean-up |
| `host/compositing`, `host/postfx` | compositions of OpenCV/numpy operations, configuration |
| `host/obs` | pyvirtualcam output + status |
| `android-capture` | CameraX/ARCore wiring and WebSocket sender |

No VIO, feature matching, depth/segmentation networks, rendering engine, codec or camera driver is
written here. New algorithmic code requires a new ADR listing the alternatives considered.
