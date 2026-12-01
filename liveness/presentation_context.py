"""Find a visible rectangular outline around a face, such as a device or print edge."""

import cv2
import numpy as np


def has_presentation_border(
    frame: np.ndarray, face_boxes: list[tuple[int, int, int, int]],
) -> list[bool]:
    if not face_boxes:
        return []

    height, width = frame.shape[:2]
    scale = min(1.0, 480 / max(height, width))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if scale < 1:
        gray = cv2.resize(gray, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    height, width = gray.shape
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 45, 120)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [tuple(value * scale for value in box) for box in face_boxes]
    hits = [False] * len(boxes)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 1000 or area > 0.75 * width * height:
            continue
        outline = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
        if len(outline) != 4 or not cv2.isContourConvex(outline):
            continue
        corners = outline.reshape(4, 2)
        if (corners.min(axis=0) < 3).any() or (corners.max(axis=0) >= (width - 3, height - 3)).any():
            continue
        sides = np.roll(corners, -1, axis=0) - corners
        lengths = np.linalg.norm(sides, axis=1)
        if lengths.min() < 24:
            continue
        cosines = np.sum(sides * np.roll(sides, -1, axis=0), axis=1) / (lengths * np.roll(lengths, -1))
        if np.max(np.abs(cosines)) > 0.35:
            continue
        for index, (x1, y1, x2, y2) in enumerate(boxes):
            face_area = (x2 - x1) * (y2 - y1)
            if hits[index] or not 1.6 * face_area <= area <= 7.0 * face_area:
                continue
            face_corners = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
            hits[index] = all(cv2.pointPolygonTest(outline, point, True) > 2 for point in face_corners)
        if all(hits):
            break
    return hits
