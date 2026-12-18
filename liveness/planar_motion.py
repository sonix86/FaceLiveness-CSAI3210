"""Weak evidence of a moving flat image, used only with a visible boundary.

Global movement is never proof of liveness. No movement supplies no evidence.
"""

import cv2
import numpy as np

from .camera import Box


def gray_view(frame: np.ndarray) -> tuple[np.ndarray, float]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    scale = min(1.0, 640 / max(gray.shape))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return gray, scale


def moves_as_plane(before: np.ndarray, after: np.ndarray, face: Box) -> bool:
    if before.shape != after.shape:
        return False
    x1, y1, x2, y2 = face
    fw, fh = x2 - x1, y2 - y1
    if min(fw, fh) < 45:
        return False
    height, width = before.shape
    mask = np.zeros_like(before)
    left, top = max(0, int(x1 - .45 * fw)), max(0, int(y1 - .40 * fh))
    right, bottom = min(width, int(x2 + .45 * fw)), min(height, int(y2 + .40 * fh))
    mask[top:bottom, left:right] = 255
    points = cv2.goodFeaturesToTrack(before, maxCorners=160, qualityLevel=.025,
                                    minDistance=5, mask=mask, blockSize=5)
    if points is None or len(points) < 35:
        return False
    following, status, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None,
                                                  winSize=(19, 19), maxLevel=3)
    if following is None:
        return False
    returning, back_status, _ = cv2.calcOpticalFlowPyrLK(after, before, following, None,
                                                       winSize=(19, 19), maxLevel=3)
    if returning is None:
        return False
    valid = ((status.ravel() == 1) & (back_status.ravel() == 1)
             & (np.linalg.norm(returning[:, 0] - points[:, 0], axis=1) < .65))
    source, target = points[valid, 0], following[valid, 0]
    inner = ((source[:, 0] >= x1) & (source[:, 0] <= x2)
             & (source[:, 1] >= y1) & (source[:, 1] <= y2))
    if inner.sum() < 16 or (~inner).sum() < 16:
        return False
    # Fit the surround, then test independent points on the face. Fitting only
    # the face would also explain a real person translating without turning.
    outer = source[~inner]
    if np.ptp(outer[:, 0]) < fw or np.ptp(outer[:, 1]) < fh:
        return False
    transform, inliers = cv2.findHomography(outer, target[~inner], cv2.RANSAC, 1.0)
    if transform is None or inliers.mean() < .88 or not np.isfinite(transform).all():
        return False
    projected = cv2.perspectiveTransform(source.reshape(-1, 1, 2), transform)[:, 0]
    residual = np.linalg.norm(projected - target, axis=1)
    movement = np.linalg.norm(target - source, axis=1)
    return bool(np.median(movement) >= 1.5 and np.quantile(residual[inner], .90) < .85
                and np.quantile(residual[~inner], .90) < .85)
