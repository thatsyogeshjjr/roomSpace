# RoomSpace Capture 0.2: tester guide

You get `RoomSpaceCapture-0.2.apk` (Android 8.0+, ~4 MB). The phone is the camera and motion sensor;
the RoomSpace host on a Windows PC builds the video and exposes it as **OBS Virtual Camera**.

## Install

1. Copy the APK to the phone and open it (allow "install unknown apps" for your file manager or browser
   when Android asks), or from a PC: `adb install -r RoomSpaceCapture-0.2.apk`.
2. Android may warn that the app is from an unknown developer: it is signed with the RoomSpace tester key
   (certificate SHA-256 `e5bd768f087e26050e17502a6da6914ed473634dda2819a7f3d3e36b9e56dc3d`).
3. Grant the camera permission on first Start.

## Connect to the PC

The person running the host starts it and opens `http://127.0.0.1:8765` on the PC.

- **Wi-Fi (same network):** host runs `python -m host.app --lan`. In the app enter
  `ws://<PC IP address>:8765` (find it with `ipconfig`). Allow Python through Windows Firewall when asked
  (private networks only).
- **USB:** host runs `python -m host.app`, then `adb reverse tcp:8765 tcp:8765`; in the app keep
  `ws://127.0.0.1:8765`.

Enter the **session token** shown in the *Live output* panel (it changes every time the host restarts).

## Use

1. Choose **Front camera** if you face the phone (normal video call), or **Back camera** if someone films
   you. Back camera + **ARCore** (on supported phones) also gives movement parallax; otherwise only turning
   the phone moves the room.
2. Press **Start**. The status line shows `host: N frames, tracking …`.
3. Hold the phone where the call should face and press **Recenter phone view** on the PC.
4. In Zoom/Teams/WhatsApp Desktop/browser pick **OBS Virtual Camera** (do not also start OBS's own virtual
   camera). Restart the call app if it does not list it.

The app stops streaming when it goes to the background or the screen turns off.

## What to report

Phone model + Android version, front/back/ARCore, Wi-Fi or USB, and for problems: the app's status line,
the PC's *Live output* status (FPS, matting, degrade level) and a screenshot of the preview. Especially
useful: edges where the real room shows around you, flicker, lighting that looks wrong when you turn,
lag between moving the phone and the room moving.
