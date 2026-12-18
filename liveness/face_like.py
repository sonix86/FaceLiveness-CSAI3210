"""Find a simple drawn face on a strongly colored, rounded object."""

from math import pi

import cv2
import numpy as np

from .camera import Box


def illustrated_faces(frame: np.ndarray) -> list[Box]:
    height, width = frame.shape[:2]
    scale = min(1.0, 480 / max(height, width))
    size = max(1, round(width * scale)), max(1, round(height * scale))
    image = cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if scale < 1 else frame
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturated = cv2.inRange(hsv, (0, 120, 60), (93, 255, 255)) | cv2.inRange(hsv, (166, 120, 60), (179, 255, 255))
    mask = cv2.morphologyEx(saturated, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    results = []
    for contour in contours:
        left, top, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if (min(w, h) < 48 or not 0.53 <= w / h <= 1.95 or area < 0.55 * w * h
                or 4 * pi * area < 0.46 * perimeter ** 2 or w * h > 0.80 * mask.size):
            continue
        region = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(region, [contour - np.array([left, top])], -1, 255, cv2.FILLED)
        surface = saturated[top:top + h, left:left + w][region != 0]
        if np.count_nonzero(surface) < 0.62 * surface.size:
            continue
        values = hsv[top:top + h, left:left + w, 2]
        bright = values[(region != 0) & (saturated[top:top + h, left:left + w] != 0)]
        if not bright.size:
            continue
        inner = cv2.erode(region, np.ones((max(3, round(min(w, h) * 0.07)),) * 2, dtype=np.uint8))
        marks = np.uint8((values < min(112, 0.62 * np.median(bright))) & (inner != 0))
        if _face_marks(marks):
            sx, sy = width / image.shape[1], height / image.shape[0]
            results.append((round(left * sx), round(top * sy), round((left + w) * sx), round((top + h) * sy)))
    return results


def _face_marks(marks: np.ndarray) -> bool:
    h, w = marks.shape
    _, _, stats, centers = cv2.connectedComponentsWithStats(marks, connectivity=8)
    dots = []
    for (_, _, part_w, part_h, area), (x, y) in zip(stats[1:], centers[1:]):
        if 0.001 <= area / marks.size <= 0.10 and part_h >= 2:
            dots.append((x / w, y / h, part_w / w, part_h / h))
    eyes = sorted((dot for dot in dots if 0.19 <= dot[1] <= 0.58 and dot[2] <= 0.23 and dot[3] <= 0.24))
    for index, left in enumerate(eyes):
        for right in eyes[index + 1:]:
            if not 0.19 <= right[0] - left[0] <= 0.64 or abs(right[1] - left[1]) > 0.12:
                continue
            center = (left[0] + right[0]) / 2
            level = (left[1] + right[1]) / 2
            if any(abs(x - center) < 0.17 and 0.13 <= y - level <= 0.46 and mouth_width >= 0.08
                   for x, y, mouth_width, _ in dots):
                return True
    return False
