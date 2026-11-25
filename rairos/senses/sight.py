"""Sight: camera capture + vision detectors.

Camera backends (chosen automatically with ``camera: auto``):
    picamera2  - the official Raspberry Pi camera stack (apt install python3-picamera2)
    opencv     - any USB / V4L2 webcam through cv2.VideoCapture
    sim        - synthetic frames with a moving coloured ball (no hardware)

Detectors (each publishes on the bus):
    motion  -> "sight.motion"  {"area": float, "boxes": [(x, y, w, h), ...]}
    face    -> "sight.face"    {"faces": [(x, y, w, h), ...], "center": (cx, cy)}  (normalised -1..1)
    color   -> "sight.color"   {"name": str, "center": (cx, cy), "radius": px, "area": px}
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.module import Module

log = logging.getLogger("rairos.sight")

Box = Tuple[int, int, int, int]


# ----------------------------------------------------------------------------
# Cameras
# ----------------------------------------------------------------------------
class Camera:
    def __init__(self, width: int = 640, height: int = 480):
        self.width, self.height = width, height

    def open(self) -> None: ...
    def read(self) -> Optional[np.ndarray]:
        """Return a BGR uint8 frame (H, W, 3) or None."""
        raise NotImplementedError
    def close(self) -> None: ...


class PiCamera(Camera):
    def open(self) -> None:
        from picamera2 import Picamera2  # apt install python3-picamera2

        self.cam = Picamera2()
        cfg = self.cam.create_video_configuration(main={"size": (self.width, self.height), "format": "BGR888"})
        self.cam.configure(cfg)
        self.cam.start()

    def read(self):
        # Picamera2's "BGR888" is laid out as RGB in memory -> swap to BGR for OpenCV
        return self.cam.capture_array()[:, :, ::-1].copy()

    def close(self):
        self.cam.stop()


class OpenCVCamera(Camera):
    def __init__(self, width=640, height=480, index: int = 0):
        super().__init__(width, height)
        self.index = index

    def open(self):
        import cv2

        self.cap = cv2.VideoCapture(self.index)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera index {self.index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def close(self):
        self.cap.release()


class SimCamera(Camera):
    """Synthetic scene: a red ball bouncing over a grey background."""

    def __init__(self, width=320, height=240, ball_color=(0, 0, 220)):
        super().__init__(width, height)
        self.ball_color = ball_color
        self.t0 = time.monotonic()

    def read(self):
        t = time.monotonic() - self.t0
        img = np.full((self.height, self.width, 3), 90, np.uint8)
        cx = int(self.width * (0.5 + 0.35 * np.sin(t * 1.3)))
        cy = int(self.height * (0.5 + 0.30 * np.cos(t * 0.9)))
        r = max(6, self.height // 12)
        yy, xx = np.ogrid[: self.height, : self.width]
        img[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = self.ball_color
        return img


def make_camera(kind: str = "auto", width: int = 640, height: int = 480, index: int = 0) -> Camera:
    order = {"auto": ["picamera2", "opencv", "sim"]}.get(kind, [kind])
    last: Exception | None = None
    for k in order:
        cam = {"picamera2": lambda: PiCamera(width, height),
               "opencv": lambda: OpenCVCamera(width, height, index),
               "sim": lambda: SimCamera(min(width, 320), min(height, 240))}[k]()
        try:
            cam.open()
            if k != "sim" and cam.read() is None:
                raise RuntimeError("camera returned no frame")
            log.info("camera backend: %s", k)
            return cam
        except Exception as exc:  # noqa: BLE001
            last = exc
            log.debug("camera %s unavailable: %s", k, exc)
    raise RuntimeError(f"no camera available ({last})")


# ----------------------------------------------------------------------------
# Detectors
# ----------------------------------------------------------------------------
def _normalise(cx: float, cy: float, w: int, h: int) -> Tuple[float, float]:
    """Pixel -> (-1..1, -1..1) with +x right, +y up. Handy for head tracking."""
    return (2.0 * cx / w - 1.0, 1.0 - 2.0 * cy / h)


class Detector:
    topic = "sight.detect"

    def process(self, frame: np.ndarray) -> Optional[Dict[str, Any]]:
        raise NotImplementedError


class MotionDetector(Detector):
    topic = "sight.motion"

    def __init__(self, threshold: int = 25, min_area: float = 0.002, blur: int = 21):
        self.threshold, self.min_area, self.blur = threshold, min_area, blur | 1
        self.prev: Optional[np.ndarray] = None

    def process(self, frame):
        import cv2

        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (self.blur, self.blur), 0)
        if self.prev is None or self.prev.shape != gray.shape:
            self.prev = gray
            return None
        diff = cv2.absdiff(self.prev, gray)
        self.prev = gray
        _, mask = cv2.threshold(diff, self.threshold, 255, cv2.THRESH_BINARY)
        mask = cv2.dilate(mask, None, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = gray.shape
        min_px = self.min_area * w * h
        boxes = [tuple(int(v) for v in cv2.boundingRect(c)) for c in contours if cv2.contourArea(c) >= min_px]
        if not boxes:
            return None
        area = float(mask.mean() / 255.0)
        return {"area": area, "boxes": boxes}


class FaceDetector(Detector):
    """Haar-cascade face detection (ships with OpenCV, fast enough on a Pi 4/5)."""

    topic = "sight.face"

    def __init__(self, scale: float = 1.2, min_neighbors: int = 5, min_size: int = 40):
        import cv2

        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(path)
        if self.cascade.empty():
            raise RuntimeError(f"could not load {path}")
        self.scale, self.min_neighbors, self.min_size = scale, min_neighbors, min_size

    def process(self, frame):
        import cv2

        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        faces = self.cascade.detectMultiScale(gray, self.scale, self.min_neighbors,
                                              minSize=(self.min_size, self.min_size))
        if len(faces) == 0:
            return None
        faces = [tuple(int(v) for v in f) for f in faces]
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])  # biggest = closest
        hgt, wid = frame.shape[:2]
        return {"faces": faces, "center": _normalise(x + w / 2, y + h / 2, wid, hgt)}


COLOR_RANGES: Dict[str, List[Tuple[Sequence[int], Sequence[int]]]] = {
    # HSV ranges (OpenCV hue is 0..179). Red wraps around, so it has two ranges.
    "red": [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (179, 255, 255))],
    "green": [((40, 70, 50), (85, 255, 255))],
    "blue": [((95, 120, 50), (130, 255, 255))],
    "yellow": [((20, 120, 100), (35, 255, 255))],
}


class ColorDetector(Detector):
    """Tracks the largest blob of a named colour (or custom HSV range)."""

    topic = "sight.color"

    def __init__(self, color: str = "red", ranges=None, min_radius: int = 5):
        self.color = color
        self.ranges = ranges or COLOR_RANGES[color]
        self.min_radius = min_radius

    def process(self, frame):
        import cv2

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = None
        for lo, hi in self.ranges:
            m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
            mask = m if mask is None else cv2.bitwise_or(mask, m)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        c = max(contours, key=cv2.contourArea)
        (x, y), radius = cv2.minEnclosingCircle(c)
        if radius < self.min_radius:
            return None
        h, w = frame.shape[:2]
        return {"name": self.color, "center": _normalise(x, y, w, h), "pixel": (int(x), int(y)),
                "radius": float(radius), "area": float(cv2.contourArea(c))}


def make_detector(spec: Any) -> Detector:
    """``"motion"``, ``"face"``, ``"color:blue"`` or ``{"type": "color", "color": "green"}``."""
    if isinstance(spec, str):
        kind, _, arg = spec.partition(":")
        spec = {"type": kind, **({"color": arg} if arg else {})}
    spec = dict(spec)
    kind = spec.pop("type")
    cls = {"motion": MotionDetector, "face": FaceDetector, "color": ColorDetector}[kind]
    return cls(**spec)


# ----------------------------------------------------------------------------
# The Sight module
# ----------------------------------------------------------------------------
class Sight(Module):
    """Captures frames and runs detectors.

    Config: camera (auto|picamera2|opencv|sim), width, height, index, rate_hz,
            detectors (list of specs), publish_frames (bool).
    """

    name = "sight"
    rate_hz = 15.0

    def __init__(self, bus=None, config=None, camera: Optional[Camera] = None, **kw):
        super().__init__(bus, config, **kw)
        self.camera = camera
        self.detectors: List[Detector] = []
        self.frame: Optional[np.ndarray] = None
        self.frame_count = 0

    def add_detector(self, det: Detector | str) -> Detector:
        det = make_detector(det) if not isinstance(det, Detector) else det
        self.detectors.append(det)
        return det

    def setup(self):
        if self.camera is None:
            self.camera = make_camera(self.config.get("camera", "auto"),
                                      self.config.get("width", 640), self.config.get("height", 480),
                                      self.config.get("index", 0))
        else:
            self.camera.open()
        for spec in self.config.get("detectors", []):
            self.add_detector(spec)

    def step(self, dt):
        frame = self.camera.read()
        if frame is None:
            return
        self.frame = frame
        self.frame_count += 1
        if self.config.get("publish_frames"):
            self.publish("sight.frame", frame)
        for det in self.detectors:
            result = det.process(frame)
            if result is not None:
                self.publish(det.topic, result)

    def teardown(self):
        if self.camera:
            self.camera.close()

    def snapshot(self, path: str) -> bool:
        """Save the latest frame as an image file."""
        if self.frame is None:
            return False
        import cv2

        return bool(cv2.imwrite(path, self.frame))
