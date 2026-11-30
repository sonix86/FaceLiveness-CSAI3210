"""Read camera frames and extract the same face crop for capture and inference."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np


@dataclass(frozen=True)
class FaceCrop:
    image: np.ndarray
    box: tuple[int, int, int, int]


class FaceDetector:
    def __init__(self):
        cascade = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self.classifier = cv2.CascadeClassifier(str(cascade))
        if self.classifier.empty():
            raise OSError(f"Could not load OpenCV's face detector from {cascade}")

    def crop_face(self, frame: np.ndarray) -> FaceCrop | None:
        height, width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if max(height, width) > 720:
            scale = 720 / max(height, width)
            gray = cv2.resize(
                gray, (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        gray = cv2.equalizeHist(gray)
        rectangles = self.classifier.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(32, 32)
        )
        if len(rectangles) == 0:
            return None

        x, y, face_width, face_height = max(
            rectangles, key=lambda rect: int(rect[2]) * int(rect[3])
        )
        scale_x, scale_y = width / gray.shape[1], height / gray.shape[0]
        center_x = (x + face_width / 2) * scale_x
        center_y = (y + face_height / 2) * scale_y
        side = min(height, width, round(1.35 * max(face_width * scale_x, face_height * scale_y)))
        left = min(max(0, round(center_x - side / 2)), width - side)
        top = min(max(0, round(center_y - side / 2)), height - side)
        right, bottom = left + side, top + side
        return FaceCrop(frame[top:bottom, left:right].copy(), (left, top, right, bottom))


def camera_source(value: str) -> int | str:
    value = value.strip()
    if value.isdecimal():
        return int(value)

    url = urlsplit(value)
    if url.scheme in {"http", "https", "rtsp", "rtsps"} and url.hostname:
        return value
    raise ValueError("Camera source must be a nonnegative camera index or an HTTP(S)/RTSP URL.")


@contextmanager
def preview_camera(source: str, window: str, backend: str = "auto"):
    source = camera_source(source)
    if backend == "dshow" and not isinstance(source, int):
        raise ValueError("DirectShow requires a camera device index. Use --backend auto for a stream URL.")
    api = cv2.CAP_DSHOW if backend == "dshow" else cv2.CAP_ANY
    camera = cv2.VideoCapture(source, api)
    try:
        if not camera.isOpened():
            raise OSError("Could not open the selected camera source.")
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        try:
            yield camera
        finally:
            cv2.destroyAllWindows()
    finally:
        camera.release()


def read_frame(camera) -> np.ndarray:
    ok, frame = camera.read()
    if not ok or frame is None or frame.size == 0:
        raise OSError("The selected camera stopped returning frames.")
    return frame


def show_preview(
    window: str,
    frame: np.ndarray,
    face: FaceCrop | None,
    status: str,
    controls: str,
    color: tuple[int, int, int] = (220, 220, 220),
) -> int:
    display = frame.copy()
    if face is not None:
        left, top, right, bottom = face.box
        cv2.rectangle(display, (left, top), (right - 1, bottom - 1), color, 2)

    width = display.shape[1]
    scale = max(0.45, min(1.4, width / 600))
    margin = round(10 * scale)
    status_y = round(29 * scale)
    controls_y = round(49 * scale)
    cv2.rectangle(display, (0, 0), (width - 1, controls_y + margin), (25, 25, 25), -1)
    cv2.putText(display, status, (margin, status_y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, 2, cv2.LINE_AA)
    cv2.putText(display, controls, (margin, controls_y), cv2.FONT_HERSHEY_SIMPLEX,
                0.53 * scale, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.imshow(window, display)
    key = cv2.waitKey(1) & 0xFF
    try:
        visible = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE)
    except cv2.error:
        return ord("q")
    if visible < 1:
        return ord("q")
    return key
