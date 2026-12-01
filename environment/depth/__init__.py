"""Depth Anything V2 Small via onnxruntime (CPU), applied per cubemap face (spec §7.2 steps 5-7, §7.3).

The model predicts relative inverse depth. Each face is scale-aligned by its median, the faces are
reprojected into one equirect field, median-filtered (edge preserving), then turned into a normalised
radius. Stored value v in [0, 1] means radius = v * R_MAX, with the median surface at radius 1.
"""
import cv2
import numpy as np

import models
from environment.projection import FACES, cubemap_to_equirect, face_index

MODEL_ID = "depth_anything_v2_small"
R_MAX = 3.0
R_MIN = 0.2


class DepthUnavailable(Exception):
    pass


class DepthEstimator:
    def __init__(self, model_id=MODEL_ID):
        path = models.weights_path(model_id)
        if path is None:
            raise DepthUnavailable(f"{model_id} weights not found; run: python -m models.fetch")
        import onnxruntime as ort
        self.spec = models.manifest(model_id)
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def disparity(self, bgr):
        inp = self.spec["input"]
        size = inp["size"]
        rgb = cv2.cvtColor(cv2.resize(bgr, (size, size), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
        x = (rgb.astype(np.float32) / 255 - inp["mean"]) / inp["std"]
        out = self.session.run(None, {inp["name"]: x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
        return cv2.resize(out, bgr.shape[1::-1], interpolation=cv2.INTER_LINEAR)


def seam_alignment(faces, width, height):
    """Per-face scale making positive disparities agree across cubemap seams (spec §18 risk 2).

    Solved in log space, log s_a + log x_a = log s_b + log x_b, by least squares over neighbouring
    equirect pixels that come from different faces; pz is the gauge (s=1). Scale-only on purpose: a
    free per-face shift can drive a whole face to ~0 disparity, i.e. infinitely far.
    """
    eq = np.log(np.maximum(cubemap_to_equirect(faces, width, height), 1e-6))
    idx = face_index(width, height)
    pairs = [(idx, np.roll(idx, -1, 1), eq, np.roll(eq, -1, 1)),        # horizontal, wraps at +-180
             (idx[:-1], idx[1:], eq[:-1], eq[1:])]                      # vertical
    rows, rhs = [], []
    for ia, ib, xa, xb in pairs:
        m = ia != ib
        a = np.zeros((m.sum(), 6))
        r = np.arange(m.sum())
        a[r, ia[m]] += 1
        a[r, ib[m]] -= 1
        rows.append(a)
        rhs.append(xb[m] - xa[m])
    gauge = np.zeros((1, 6))
    gauge[0, FACES.index("pz")] = 1e3
    rows.append(gauge)
    rhs.append([0.0])
    log_s = np.linalg.lstsq(np.concatenate(rows), np.concatenate(rhs), rcond=None)[0]
    return {f: float(np.exp(log_s[i])) for i, f in enumerate(FACES)}


def faces_to_radius(disparities, width, height):
    """Per-face disparity maps -> (per-face normalised radius, equirect normalised radius) as float32."""
    aligned = {f: np.maximum(d.astype(np.float32), 1e-6) for f, d in disparities.items()}
    for f, s in seam_alignment(aligned, width, height).items():
        aligned[f] = aligned[f] * s
    ref = np.median(np.concatenate([a.ravel() for a in aligned.values()]))
    aligned = {f: a / ref for f, a in aligned.items()}  # median surface -> radius 1
    to_r = lambda d: np.clip(1.0 / d, R_MIN, R_MAX) / R_MAX
    eq = cubemap_to_equirect(aligned, width, height)
    # median on 16-bit keeps foreground/background edges instead of smearing them (spec §7.2 step 7)
    eq16 = cv2.medianBlur((np.clip(to_r(eq), 0, 1) * 65535).astype(np.uint16), 5)
    return {f: to_r(d) for f, d in aligned.items()}, eq16.astype(np.float32) / 65535


def estimate(faces, width, height, estimator=None):
    estimator = estimator or DepthEstimator()
    return faces_to_radius({f: estimator.disparity(faces[f]) for f in FACES}, width, height)


def write_png16(path, v):
    cv2.imwrite(str(path), (np.clip(v, 0, 1) * 65535).astype(np.uint16))


def read_png16(path):
    v = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if v is None or v.dtype != np.uint16:
        raise ValueError(f"{path} is not a 16-bit depth map")
    return v.astype(np.float32) / 65535
