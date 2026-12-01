"""Read camera frames and extract the same face crop for capture and inference."""

from contextlib import contextmanager
from dataclasses import dataclass
from math import ceil, floor, isfinite
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np


MODEL_PATH = Path(__file__).resolve().parent / "assets" / "face_detection_yunet_2023mar.onnx"
DETECTION_EDGE = 640
CROP_MARGIN = 1.35
Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class FaceCrop:
    image: np.ndarray
    box: Box
    face_box: Box | None = None


class FaceDetector:
    def __init__(self):
        if not MODEL_PATH.is_file():
            raise OSError(
                f"YuNet face detection requires {MODEL_PATH}. "
                "Restore the model file or extract the complete application folder again."
            )
        try:
            if str(MODEL_PATH).isascii():
                self.detector = cv2.FaceDetectorYN.create(str(MODEL_PATH), "", (320, 320), 0.8)
            else:
                model = np.frombuffer(MODEL_PATH.read_bytes(), dtype=np.uint8)
                self.detector = cv2.FaceDetectorYN.create("onnx", model, (), (320, 320), 0.8)
        except (AttributeError, OSError, TypeError, cv2.error) as error:
            raise OSError(
                f"Could not load the YuNet model from {MODEL_PATH}. "
                "Verify the ONNX file and OpenCV installation."
            ) from error

    def crop_face(self, frame: np.ndarray) -> FaceCrop | None:
        faces = self.crop_faces(frame)
        return faces[0] if faces else None

    def crop_faces(self, frame: np.ndarray) -> list[FaceCrop]:
        if frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
            return []

        height, width = frame.shape[:2]
        detection_frame = frame
        if max(height, width) > DETECTION_EDGE:
            scale = DETECTION_EDGE / max(height, width)
            detection_frame = cv2.resize(
                frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )

        detection_height, detection_width = detection_frame.shape[:2]
        self.detector.setInputSize((detection_width, detection_height))
        _, detections = self.detector.detect(detection_frame)
        if detections is None:
            return []

        scale_x, scale_y = width / detection_width, height / detection_height
        boxes = []
        for detection in detections:
            x, y, face_width, face_height = map(float, detection[:4])
            if (not all(isfinite(value) for value in (x, y, face_width, face_height))
                    or face_width <= 0 or face_height <= 0):
                continue
            left = max(0, floor(x * scale_x))
            top = max(0, floor(y * scale_y))
            right = min(width, ceil((x + face_width) * scale_x))
            bottom = min(height, ceil((y + face_height) * scale_y))
            if right > left and bottom > top:
                boxes.append((left, top, right, bottom))

        boxes.sort(key=lambda box: (box[2] - box[0]) * (box[3] - box[1]), reverse=True)
        return [_make_crop(frame, box) for box in boxes]


def _make_crop(frame: np.ndarray, face_box: Box) -> FaceCrop:
    height, width = frame.shape[:2]
    left, top, right, bottom = face_box
    center_x, center_y = (left + right) / 2, (top + bottom) / 2
    side = min(height, width, round(CROP_MARGIN * max(right - left, bottom - top)))
    crop_left = min(max(0, round(center_x - side / 2)), width - side)
    crop_top = min(max(0, round(center_y - side / 2)), height - side)
    crop_right, crop_bottom = crop_left + side, crop_top + side
    crop = frame[crop_top:crop_bottom, crop_left:crop_right].copy()
    return FaceCrop(crop, (crop_left, crop_top, crop_right, crop_bottom), face_box)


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
