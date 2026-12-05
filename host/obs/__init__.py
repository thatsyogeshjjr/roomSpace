"""Virtual-camera output through OBS Studio's Virtual Camera via pyvirtualcam (spec §12, FR-10).

If OBS (or its virtual camera) is unavailable the pipeline keeps running with the on-screen preview,
and the status says so plainly: it never claims a virtual camera is active when it is not (spec §15).
"""


class VirtualCameraOutput:
    def __init__(self, width, height, fps, backend="obs", camera_factory=None):
        self.size, self.fps, self.backend = (width, height), fps, backend
        self._factory = camera_factory
        self._cam = None
        self.error = None
        self.device = None

    def start(self):
        try:
            if self._factory is None:
                import pyvirtualcam
                self._cam = pyvirtualcam.Camera(*self.size, self.fps, fmt=pyvirtualcam.PixelFormat.BGR,
                                                backend=self.backend)
            else:
                self._cam = self._factory(*self.size, self.fps)
            self.device = getattr(self._cam, "device", "virtual camera")
            self.error = None
        except Exception as e:  # noqa: BLE001 - missing OBS must not stop the preview
            self._cam = None
            self.error = f"virtual camera unavailable: {e}"
        return self.active

    @property
    def active(self):
        return self._cam is not None

    def send(self, bgr):
        if self._cam is None:
            return
        try:
            self._cam.send(bgr)
        except Exception as e:  # noqa: BLE001 - e.g. OBS closed mid-call
            self.error = f"virtual camera stopped: {e}"
            self.close()

    def close(self):
        if self._cam is not None:
            try:
                self._cam.close()
            finally:
                self._cam = None

    def status(self):
        return {"active": self.active, "device": self.device if self.active else None, "error": self.error}
