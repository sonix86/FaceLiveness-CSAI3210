"""Approximate hair coverage of the eye and middle-face zones."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


Box = tuple[int, int, int, int]
_MODEL_PATH = Path(__file__).with_name("assets") / "hair_segmenter.tflite"
# Zones are fractions of the tight detector box, which excludes most of the hairline.
_EYES = ((0.12, 0.24, 0.48, 0.45), (0.52, 0.24, 0.88, 0.45))
_NOSE = (0.33, 0.50, 0.67, 0.65)


@dataclass(frozen=True)
class HairObservation:
    eye_zone_covered: bool | None = None
    nose_zone_covered: bool | None = None

    @property
    def label(self) -> str:
        if self.eye_zone_covered and self.nose_zone_covered:
            return "eyes_and_nose"
        if self.eye_zone_covered:
            return "eyes"
        if self.nose_zone_covered:
            return "nose"
        if self.eye_zone_covered is None or self.nose_zone_covered is None:
            return "unknown"
        return "none"


class HairObserver:
    def __init__(self, model_path: Path = _MODEL_PATH):
        self._path = Path(model_path)
        self._segmenter = None
        self._closed = False
        self.warning = None if self._path.is_file() else f"Hair model is missing: {self._path.name}"

    @property
    def available(self) -> bool:
        """Whether the model can be attempted or is already loaded."""
        return not self._closed and self.warning is None

    def close(self) -> None:
        self._closed = True
        self._release()

    def _release(self) -> None:
        if self._segmenter is not None:
            try:
                self._segmenter.close()
            except (RuntimeError, ValueError) as error:
                if self.warning is None:
                    self.warning = f"Could not close the hair segmenter: {error}"
            finally:
                self._segmenter = None

    def _load(self) -> bool:
        if self._segmenter is not None:
            return True
        try:
            import mediapipe as mp

            vision = mp.tasks.vision
            self._mp = mp
            self._segmenter = vision.ImageSegmenter.create_from_options(
                vision.ImageSegmenterOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_buffer=self._path.read_bytes()),
                    running_mode=vision.RunningMode.IMAGE,
                    output_category_mask=False,
                    output_confidence_masks=True,
                )
            )
        except (ImportError, AttributeError, OSError, RuntimeError, ValueError) as error:
            self.warning = f"Hair segmentation unavailable: {error}"
            return False
        return True

    def observe(self, frame_bgr: np.ndarray, face_boxes: list[Box]) -> list[HairObservation]:
        """Measure each unpadded detector box in the same order it was supplied."""
        unknown = [HairObservation()] * len(face_boxes)
        if (
            not face_boxes
            or not self.available
            or not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.ndim != 3
            or frame_bgr.shape[2] != 3
            or frame_bgr.dtype != np.uint8
            or not frame_bgr.size
        ):
            return unknown

        height, width = frame_bgr.shape[:2]
        for index, (left, top, right, bottom) in enumerate(face_boxes):
            box = (max(0, left), max(0, top), min(width, right), min(height, bottom))
            x1, y1, x2, y2 = box
            if min(x2 - x1, y2 - y1) < 40 or not _face_detail(frame_bgr[y1:y2, x1:x2]):
                continue
            if not self._load():
                break
            try:
                unknown[index] = self._observe_box(frame_bgr, box)
            except (cv2.error, RuntimeError, ValueError) as error:
                self.warning = f"Hair segmentation stopped: {error}"
                self._release()
                break
        return unknown

    def _observe_box(self, frame_bgr: np.ndarray, box: Box) -> HairObservation:
        left, top, right, bottom = box
        height, width = frame_bgr.shape[:2]
        side = min(width, height, round(1.9 * max(right - left, bottom - top)))
        crop_left = min(max(0, (left + right - side) // 2), width - side)
        crop_top = min(max(0, (top + bottom - side) // 2), height - side)
        crop = frame_bgr[crop_top:crop_top + side, crop_left:crop_left + side]
        if side > 384:
            crop = cv2.resize(crop, (384, 384), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._segmenter.segment(image)
        masks = result.confidence_masks
        if masks is None or len(masks) != 2:
            return HairObservation()

        # The dedicated MediaPipe hair model returns class 0 background, class 1 hair.
        hair = masks[1].numpy_view().squeeze()
        if hair.ndim != 2 or not hair.size or not np.isfinite(hair).all():
            return HairObservation()
        scale_x, scale_y = hair.shape[1] / side, hair.shape[0] / side
        mask_box = (
            (left - crop_left) * scale_x, (top - crop_top) * scale_y,
            (right - crop_left) * scale_x, (bottom - crop_top) * scale_y,
        )
        left_eye, right_eye = (_zone_covered(hair, mask_box, zone, 0.23) for zone in _EYES)
        if left_eye is True or right_eye is True:
            eyes = True
        elif left_eye is None or right_eye is None:
            eyes = None
        else:
            eyes = False
        return HairObservation(eyes, _zone_covered(hair, mask_box, _NOSE, 0.19))


def _face_detail(face: np.ndarray) -> bool:
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    return bool(gray.std() >= 8 and cv2.Laplacian(gray, cv2.CV_32F).var() >= 8)


def _zone_covered(hair: np.ndarray, box: tuple, zone: tuple, minimum: float) -> bool | None:
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    x1, y1, x2, y2 = zone
    region = hair[round(top + y1 * height):round(top + y2 * height),
                  round(left + x1 * width):round(left + x2 * width)]
    if region.size < 32:
        return None

    strong = np.uint8(region >= 0.72)
    if np.count_nonzero(strong) >= max(12, minimum * region.size):
        _, _, stats, _ = cv2.connectedComponentsWithStats(strong, connectivity=8)
        if np.max(stats[1:, cv2.CC_STAT_AREA]) >= max(12, 0.65 * minimum * region.size):
            return True
    if np.count_nonzero(region >= 0.48) < 0.12 * region.size:
        return False
    return None
