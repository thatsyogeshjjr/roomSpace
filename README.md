# RoomSpace

Panorama-driven, pose-aware virtual background for video calls. Local-first, CPU-only baseline for
Windows 10/11 + an Android phone. Design: [docs/roomspace_system_design-1.pdf](docs/roomspace_system_design-1.pdf).

RoomSpace is an integration layer (spec §5, [ADR-0001](docs/adr/0001-integration-boundaries.md)):
OpenCV, onnxruntime + Depth Anything V2 Small, MediaPipe, trimesh, Three.js, aiohttp, pyvirtualcam/OBS and
CameraX/ARCore do the real work. Dependencies and licences: [docs/dependencies.md](docs/dependencies.md).

```
Android phone ──camera + pose (WebSocket)──▶ host ── render room from pose ──┐
                                              │                              ▼
environments/<id>  ◀── import + cubemap + depth + GLB (offline job)   segment person → colour match
                                                                       → composite → post-FX
                                                                       → OBS Virtual Camera + preview
```

## Setup (Windows)

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m models.fetch        # Depth Anything V2 Small, MODNet matting, MediaPipe fallback (Apache-2.0), YuNet face detector (MIT)
.venv\Scripts\python -m pytest -q
```

Use a venv: mediapipe needs numpy 2 and `opencv-contrib-python`, which conflict with many base
Anaconda installs. Install [OBS Studio](https://obsproject.com) (26.1+) for the virtual camera.

## Run

```
.venv\Scripts\python -m host.app            # UI on http://127.0.0.1:8765, prints the phone session token
.venv\Scripts\python -m host.app --webcam 0 # no phone: use a local camera (rotation stays neutral)
.venv\Scripts\python -m host.app --lan      # accept the phone over Wi-Fi (control UI stays local-only)
```

1. Drop a 2:1 equirectangular JPEG/PNG onto the page (or click the drop zone). It is validated, the
   original is preserved, and preparation (colour correction → cubemap → depth → GLB + preview) runs in
   the background. Non-2:1 images ask you to confirm the projection; set the heading with *yaw*.
2. *View* previews the environment in Three.js (drag to look, WASD to move within the parallax limit)
   and selects it for the live output. *Default* picks the one loaded at start-up.
3. Phone: build `android-capture` (below), connect, enter the host URL and the session token, *Start*.
4. Check the live preview and tracking state, press *Recenter phone view* while holding the phone where
   the call should face.
5. In Zoom/Teams/WhatsApp/browser, choose **OBS Virtual Camera**. RoomSpace drives that device itself,
   so do not also press *Start Virtual Camera* inside OBS. Some apps need a restart to list it.

### Android sender

Testers: see [docs/TESTERS.md](docs/TESTERS.md). To build the signed tester APK:

```
cd android-capture
set JAVA_HOME=C:\Program Files\Android\Android Studio\jbr
gradlew assembleRelease                     # signed when keystore.properties exists (see below)
copy app\build\outputs\apk\release\app-release.apk ..\dist\RoomSpaceCapture-0.2.apk
adb reverse tcp:8765 tcp:8765               # USB: the phone then uses ws://127.0.0.1:8765
```

`android-capture/keystore.properties` (git-ignored) holds `storeFile`, `storePassword`, `keyAlias`,
`keyPassword` for `keystore/roomspace-testers.jks` (git-ignored). Keep both safe: updates to installed
tester builds must be signed with the same key. Without the file, `assembleRelease` produces an unsigned APK.

Front (selfie) camera: CameraX + rotation-vector orientation, the host turns the view 180° so the room
behind you moves correctly. Back camera: ARCore (rotation + translation parallax) on supported phones,
otherwise the same orientation-only path. Translation is never integrated from the IMU.

### Tools

- `python -m tools.fake_phone --token TOKEN person.jpg` — stream an image/video + a moving pose over the
  real phone protocol (testing without a phone).
- `python -m tools.profile --image person.jpg [--vcam]` — end-to-end CPU profile (stage timings, FPS,
  latency).

## How the person is blended into the room

- **Matting:** MODNet (soft, hair-level alpha) on a worker thread, on the Intel iGPU via OpenVINO when
  present (~25-45 ms, 384 px input; falls back to CPU onnxruntime at 288 px). Freshness is judged by when
  the PC received a frame, not its capture time, so Wi-Fi delay never blanks the person; a matte that
  suddenly loses most of the person (a model miss) is discarded for up to ~0.5 s and the last good frame
  stays up. Each matte is composited with the exact
  frame it was computed from, the matte shrinks instantly when you move, its edge is choked slightly and
  edge colours are rebuilt from the person's interior, so the real room does not show around you. With no
  fresh matte the person is hidden rather than shown with the real background.
- **Nobody in view:** when the matte finds no one (you stepped out), the output freezes on the last
  frame you were in, until you are back.
- **Face never cut off:** a face detector (YuNet) forces the face into the matte. Upload a photo of
  yourself under *Person* in the Live output panel (saved as `person_reference.jpg`, git-ignored) and the
  host also learns your head/hair silhouette and colours, restoring hair the model drops wherever the
  colour looks like your hair and unlike the room next to you.
- **Room lighting:** the room around the virtual camera (from its current position) becomes spherical-
  harmonic light; the person's shape (from the matte) is shaded by it, so turning toward the window lights
  that side of your face and a red wall tints it.
- **One lens:** background depth-of-field blur, foreground softened to the room's sharpness, light wrap at
  the edges, then shared post-FX (lens blur, grain, optional pixelation/compression, rare events).
  Movement in the camera image (you or the phone) pushes pixelation and blur up for ~0.5 s, like a call's
  encoder smearing fast motion (`postfx.motion_pixelation`, `postfx.motion_blur`).
- **Output size:** with a phone connected the virtual camera takes the phone's frame size (portrait stays
  portrait; `video.match_phone`).

All of these are sliders in the *Live output* panel and keys under `look` / `postfx` in the config.

## Configuration

`config/default.json`; put overrides in `config/local.json` (git-ignored). Main knobs: `video` (size,
fps; `match_phone` makes the output the phone's frame size), `render.render_scale` (background render
resolution), `render.max_translation` / `parallax_scale` / `movement_scale`, `segmentation` (`device`,
input sizes, `mask_hold_ms`, `face_guard`, `reference_photo`), `look.*`, `colour.strength`, `postfx.*`
(seeded event model, spec §11.2; `pixelation`, `compression`, `motion_pixelation`, `motion_blur`),
`output.virtual_camera`.

## Environment package (spec §7.4)

```
environments/<id>/
  manifest.json          source checksum, projection, dimensions, depth model, settings, axes, origin, times
  settings.json          yaw/pitch alignment, correction switches
  source_panorama.<ext>  original, byte-for-byte
  corrected_panorama.jpg
  cubemap/{px,nx,py,ny,pz,nz}.png
  depth/{px,...,nz}.png  depth/equirect.png   16-bit normalised radius (ADR-0002)
  scene/depth_mesh.glb   scene/preview.jpg
```

## Status against the development phases (spec §17)

| Phase | State | Evidence |
|---|---|---|
| P0 panorama viewer | done | supplied bedroom panorama imports and renders in Three.js with mouse yaw/pitch |
| P1 depth-aware environment | done | per-face Depth Anything V2 Small, seam scale alignment, displaced GLB with fallback sphere; `tests/test_render.py` checks bounded parallax |
| P2 environment library | done | import/duplicate/rename/delete/default/reprocess, background jobs, API tests |
| P3 Android tracking | tester APK built, not phone-tested | signed release APK (front/back camera, ARCore optional); protocol, token, clock sync and pose handling tested with a simulated phone |
| P4 person compositing | done | MODNet matting paired with its frame, decontaminated edges, YuNet face guard + reference-photo head model, freeze when nobody is in view; verified on a sample portrait |
| P5 lighting + post-FX | done | LUT colour/exposure/black-level match; seeded blur/grain/compression/dip events with bypass |
| P6 virtual camera | output verified | pyvirtualcam opens *OBS Virtual Camera*; selection inside a conferencing app still needs a manual check |
| P7 optimisation | done for dev machine | `tools.profile`: ~57 ms/frame at 720p with MODNet on the Iris Xe + relighting (≈17 FPS sustainable, worst case); CPU-only fallback ≈15 FPS. At a phone's full frame size (e.g. 820×1024) ≈80 ms/frame, so the overload ladder steps in sooner |

## Limitations

- Depth is relative and single-view (spec §18): the nadir face of stitched panoramas (floor seen straight
  down, often blurred by stitching) gets unreliable depth. Translation is clamped small for this reason.
- The post-FX layer is a stylistic texture. It does not measure or simulate network conditions.
- ARCore is optional and proprietary (spec §6); phone and camera clock alignment assumes the device
  reports camera and sensor timestamps on the same clock (true for most devices).
- Hair restored from the reference photo is colour-gated: short grey hair against a light wall can stay
  partly see-through. The face itself is always kept.
- Matching the phone's size restarts the OBS virtual camera; the conferencing app may blink once, and a
  portrait phone gives a portrait feed (some apps pillarbox it).

## Privacy and security (spec §16)

Video and pose stay on this machine; nothing is recorded or uploaded. The optional reference photo is
stored only as `person_reference.jpg` in the project folder (git-ignored); delete it to forget it. The host binds to 127.0.0.1 by
default; with `--lan` only the token-gated `/ws/phone` endpoint is reachable from the network.
