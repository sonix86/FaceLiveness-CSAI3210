"""Associate a face with a visible screen/print, using the original full frame.

The COCO detector describes objects only. It is not an anti-spoofing model.
A rectangle alone is weak evidence (doors and windows are rectangles).
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .camera import Box, box_area


OBJECT_MODEL = Path(__file__).with_name("assets") / "ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
SURFACE_CLASSES = {72: "screen", 73: "screen", 77: "screen", 84: "print"}


@dataclass(frozen=True)
class PresentationEvidence:
    border: bool = False
    surface: str = ""

    @property
    def confirmed(self) -> bool:
        return self.border and bool(self.surface)


@dataclass(frozen=True)
class Surface:
    box: tuple[float, float, float, float]
    kind: str
    score: float


class PresentationObserver:
    def __init__(self, model_path: Path = OBJECT_MODEL):
        self.warning = None
        self.model = None
        try:
            import torch
            from torchvision.models.detection import ssdlite320_mobilenet_v3_large

            state = torch.load(model_path, map_location="cpu", weights_only=True)
            self.model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None,
                                                     num_classes=91).eval()
            self.model.load_state_dict(state)
        except (OSError, RuntimeError, ValueError, ImportError) as error:
            self.model = None
            self.warning = f"Screen/print object detection unavailable: {error}"

    def observe(self, frame: np.ndarray, boxes: list[Box]) -> list[PresentationEvidence]:
        if not boxes:
            return []
        outlines = presentation_outlines(frame)
        # Current-frame boxes prevent a moved phone's cached location covering
        # a real face after it is removed from the scene.
        surfaces = self._surfaces(frame) if outlines else []
        evidence = associate_surfaces(boxes, outlines, surfaces)
        regions = []
        height, width = frame.shape[:2]
        for box, item in zip(boxes, evidence, strict=True):
            if not item.border or item.confirmed or self.model is None:
                continue
            for outline in outlines:
                if not associate_surfaces([box], [outline], [])[0].border:
                    continue
                x, y, w, h = cv2.boundingRect(outline)
                pad = round(.15 * max(w, h))
                region = (max(0, x - pad), max(0, y - pad), min(width, x + w + pad), min(height, y + h + pad))
                if region not in regions:
                    regions.append(region)
                break
        # A large/tilted display can be missed in the full scene. Use its
        # enclosing rectangle as an object proposal, retaining its bezel.
        for x1, y1, x2, y2 in regions[:4]:
            for surface in self._surfaces(frame[y1:y2, x1:x2]):
                sx1, sy1, sx2, sy2 = surface.box
                surfaces.append(Surface((sx1 + x1, sy1 + y1, sx2 + x1, sy2 + y1),
                                        surface.kind, surface.score))
        return associate_surfaces(boxes, outlines, surfaces) if regions else evidence

    def _surfaces(self, frame: np.ndarray) -> list[Surface]:
        if self.model is None:
            return []
        import torch

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255)
        try:
            with torch.inference_mode():
                output = self.model([tensor])[0]
        except (RuntimeError, ValueError) as error:
            self.warning = f"Screen/print object detection failed: {error}"
            return []
        return [Surface(tuple(box.tolist()), SURFACE_CLASSES[int(label)], float(score))
                for box, label, score in zip(output["boxes"], output["labels"], output["scores"])
                if int(label) in SURFACE_CLASSES and float(score) >= 0.25]


def associate_surfaces(boxes: list[Box], outlines: list[np.ndarray],
                       surfaces: list[Surface]) -> list[PresentationEvidence]:
    evidence = []
    for box in boxes:
        x1, y1, x2, y2 = box
        area = box_area(box)
        surrounding = []
        for outline in outlines:
            if not 2.0 * area <= cv2.contourArea(outline) <= 35 * area:
                continue
            margin = max(2.0, min(x2 - x1, y2 - y1) * 0.035)
            if all(cv2.pointPolygonTest(outline, (float(x), float(y)), True) >= margin
                   for x, y in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))):
                surrounding.append(outline)
        kind = ""
        for surface in sorted(surfaces, key=lambda item: -item.score):
            if not _inside(box, surface.box):
                continue
            sx1, sy1, sx2, sy2 = surface.box
            sw, sh = sx2 - sx1, sy2 - sy1
            for outline in surrounding:
                # Both the face and its rectangle must belong to the same object.
                ox, oy, ow, oh = cv2.boundingRect(outline)
                if (_inside((ox, oy, ox + ow, oy + oh),
                            (sx1 - .12 * sw, sy1 - .12 * sh, sx2 + .12 * sw, sy2 + .12 * sh))
                        and .35 * sw * sh <= cv2.contourArea(outline) <= 1.25 * sw * sh):
                    kind = surface.kind
                    break
            if kind:
                break
        evidence.append(PresentationEvidence(bool(surrounding), kind))
    return evidence


def _inside(inner, outer) -> bool:
    return (outer[0] <= inner[0] and outer[1] <= inner[1]
            and inner[2] <= outer[2] and inner[3] <= outer[3])


def presentation_outlines(frame: np.ndarray) -> list[np.ndarray]:
    """Find three/four visible sides, including a screen cut off by the frame."""
    height, width = frame.shape[:2]
    scale = min(1.0, 640 / max(height, width))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if scale < 1:
        gray = cv2.resize(gray, (round(width * scale), round(height * scale)),
                          interpolation=cv2.INTER_AREA)
    height, width = gray.shape
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 40, 110)
    masks = [edges, cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))]
    masks.extend(cv2.threshold(gray, value, 255, cv2.THRESH_BINARY)[1]
                 for value in (70, 110, 155, 200))
    outlines = []
    for mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if not 1000 <= area <= .90 * width * height:
                continue
            outline = cv2.approxPolyDP(contour, .025 * cv2.arcLength(contour, True), True)
            if len(outline) != 4 or not cv2.isContourConvex(outline):
                continue
            corners = outline.reshape(4, 2).astype(np.float32)
            sides = np.roll(corners, -1, axis=0) - corners
            lengths = np.linalg.norm(sides, axis=1)
            if lengths.min() < 24:
                continue
            cosines = np.sum(sides * np.roll(sides, -1, axis=0), axis=1) / (lengths * np.roll(lengths, -1))
            if np.max(np.abs(cosines)) > .48:
                continue
            touching = ((corners[:, 0] < 2).sum() >= 2,
                        (corners[:, 1] < 2).sum() >= 2,
                        (corners[:, 0] >= width - 2).sum() >= 2,
                        (corners[:, 1] >= height - 2).sum() >= 2)
            if sum(touching) > 1:
                continue
            candidate = corners / scale
            if any(np.mean(np.abs(np.sort(candidate, axis=0) - np.sort(old, axis=0))) < 6 / scale
                   for old in outlines):
                continue
            outlines.append(candidate)
    return outlines


def has_presentation_border(frame: np.ndarray, face_boxes: list[Box]) -> list[bool]:
    if not face_boxes:
        return []
    return [item.border for item in associate_surfaces(face_boxes, presentation_outlines(frame), [])]
