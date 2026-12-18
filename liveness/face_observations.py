"""Approximate visual observations from an unmirrored BGR frame.

Direction labels use the frame's left and right. Gaze is an iris-position
estimate relative to the eyes. Hand overlap is image-plane overlap and
blink denotes a frame with both eyelids closed.
"""

from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import numpy as np


Box = tuple[int, int, int, int]
_ASSETS = Path(__file__).with_name("assets")
_FACE_OVAL = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379,
    378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
    162, 21, 54, 103, 67, 109,
)
_EYES = ((33, 133, 159, 145, 468), (362, 263, 386, 374, 473))
_FINGERS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))


@dataclass(frozen=True)
class FaceObservation:
    head_direction: str = "unknown"
    gaze_direction: str = "unknown"
    expression: str = "unknown"
    hand_overlap: bool = False
    pose: tuple[float, float] | None = None
    motion_shape: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class _FaceFeatures:
    mesh: np.ndarray
    pose: tuple[float, float] | None
    scores: dict[str, float]


class FaceObserver:
    def __init__(self, assets: Path = _ASSETS, max_faces: int = 4):
        self._face = None
        self._roi_face = None
        self._roi_face_attempted = False
        self._face_asset = None
        self._hand = None
        self._warnings = []
        self._timestamp = -1
        try:
            import mediapipe as mp

            self._mp = mp
            self._vision = vision = mp.tasks.vision
        except (ImportError, AttributeError, OSError, RuntimeError) as error:
            self._warnings.append(f"MediaPipe unavailable: {error}")
            return

        try:
            self._face_asset = (assets / "face_landmarker.task").read_bytes()
            self._face = self._create_face_model(vision.RunningMode.VIDEO, max_faces)
        except (OSError, RuntimeError, ValueError) as error:
            self._warnings.append(f"Face landmarks unavailable: {error}")

        try:
            self._hand = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(
                        model_asset_buffer=(assets / "hand_landmarker.task").read_bytes(),
                    ),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=2,
                    min_hand_detection_confidence=0.55,
                    min_hand_presence_confidence=0.55,
                )
            )
        except (OSError, RuntimeError, ValueError) as error:
            self._warnings.append(f"Hand landmarks unavailable: {error}")

    def _create_face_model(self, mode, num_faces: int):
        vision = self._vision
        return vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=self._mp.tasks.BaseOptions(model_asset_buffer=self._face_asset),
                running_mode=mode,
                num_faces=num_faces,
                min_face_detection_confidence=0.55,
                min_face_presence_confidence=0.60,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
        )

    @property
    def warning(self) -> str | None:
        return " ".join(self._warnings) or None

    @property
    def face_available(self) -> bool:
        return self._face is not None or self._roi_face is not None

    @property
    def hand_available(self) -> bool:
        return self._hand is not None

    def close(self) -> None:
        self._close_model("_face")
        self._close_model("_roi_face")
        self._close_model("_hand")
        self._face_asset = None

    def _close_model(self, attribute: str) -> None:
        model = getattr(self, attribute)
        setattr(self, attribute, None)
        if model is not None:
            try:
                model.close()
            except (RuntimeError, ValueError) as error:
                self._warnings.append(f"Could not close MediaPipe landmarker: {error}")

    def observe(self, frame_bgr: np.ndarray, face_boxes: list[Box]) -> list[FaceObservation]:
        """Return one observation per (left, top, right, bottom) box, in order."""
        unknown = [FaceObservation()] * len(face_boxes)
        if (
            not face_boxes
            or not (self.face_available or self.hand_available)
            or not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.ndim != 3
            or frame_bgr.shape[2] != 3
            or frame_bgr.dtype != np.uint8
            or frame_bgr.size == 0
        ):
            return unknown

        height, width = frame_bgr.shape[:2]
        scale = min(1.0, 960 / max(height, width))
        analysis = frame_bgr
        if scale < 1.0:
            analysis = cv2.resize(
                frame_bgr,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        analysis_height, analysis_width = analysis.shape[:2]
        boxes = [
            (
                int(np.clip(round(left * analysis_width / width), 0, analysis_width)),
                int(np.clip(round(top * analysis_height / height), 0, analysis_height)),
                int(np.clip(round(right * analysis_width / width), 0, analysis_width)),
                int(np.clip(round(bottom * analysis_height / height), 0, analysis_height)),
            )
            for left, top, right, bottom in face_boxes
        ]

        rgb = cv2.cvtColor(analysis, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        self._timestamp = max(self._timestamp + 1, time.monotonic_ns() // 1_000_000)
        faces = self._detect("_face", mp_image)
        hands = self._detect("_hand", mp_image)
        if faces is None and hands is None and self._face_asset is None:
            return unknown

        hands_mask = _hand_mask(hands, analysis_width, analysis_height)
        gray = cv2.cvtColor(analysis, cv2.COLOR_BGR2GRAY)
        features = _face_features(faces, analysis_width, analysis_height)
        matches = _match_faces(boxes, [face.mesh for face in features])

        observations = []
        for index, box in enumerate(boxes):
            match = matches.get(index)
            face = features[match] if match is not None else self._detect_face_roi(rgb, boxes, index)
            mesh = face.mesh if face is not None else None
            hand_overlap = _covers_face(hands_mask, box, mesh)
            if face is None or not _clear_face(gray, face.mesh):
                observations.append(FaceObservation(hand_overlap=hand_overlap))
                continue

            head = _direction(*face.pose, 14, 16) if face.pose is not None else "unknown"
            if hand_overlap:
                observations.append(FaceObservation(head_direction=head, hand_overlap=True, pose=face.pose))
                continue

            eyes = [_eye_measurements(face.mesh, landmarks) for landmarks in _EYES]
            expression = _expression(face.mesh, eyes, face.scores)
            gaze = _gaze(eyes, face.pose) if expression != "blink" else "unknown"
            observations.append(FaceObservation(head, gaze, expression, False, face.pose,
                                                _motion_shape(face.mesh, eyes)))

        return observations

    def _detect_face_roi(
        self, rgb: np.ndarray, boxes: list[Box], index: int
    ) -> _FaceFeatures | None:
        left, top, right, bottom = boxes[index]
        box_width, box_height = right - left, bottom - top
        if self._face_asset is None or min(box_width, box_height) < 27:
            return None

        # Keep the per-box detector stateless so it never tracks a neighbouring crop.
        if self._roi_face is None and not self._roi_face_attempted:
            self._roi_face_attempted = True
            try:
                self._roi_face = self._create_face_model(self._vision.RunningMode.IMAGE, 1)
            except (OSError, RuntimeError, ValueError) as error:
                self._warnings.append(f"Face landmark crop fallback unavailable: {error}")
        if self._roi_face is None:
            return None

        height, width = rgb.shape[:2]
        side = min(width, height, round(1.9 * max(box_width, box_height)))
        x = min(max(0, (left + right - side) // 2), width - side)
        y = min(max(0, (top + bottom - side) // 2), height - side)
        crop = rgb[y:y + side, x:x + side]
        if side < 192:
            crop = cv2.resize(crop, (192, 192), interpolation=cv2.INTER_LINEAR)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop))
        try:
            response = self._roi_face.detect(image)
        except (RuntimeError, ValueError) as error:
            self._warnings.append(f"Face landmark crop fallback stopped: {error}")
            self._close_model("_roi_face")
            return None

        detected = _face_features(response, side, side, (x, y))
        if detected and _match_faces(boxes, [detected[0].mesh]).get(index) == 0:
            return detected[0]
        return None

    def _detect(self, attribute: str, mp_image):
        model = getattr(self, attribute)
        if model is None:
            return None
        try:
            return model.detect_for_video(mp_image, self._timestamp)
        except (RuntimeError, ValueError) as error:
            label = "Face" if attribute == "_face" else "Hand"
            self._warnings.append(f"{label} landmark detection stopped: {error}")
            self._close_model(attribute)
            return None


def _landmark_pixels(landmarks, width: int, height: int, minimum: int) -> np.ndarray | None:
    if len(landmarks) < minimum:
        return None
    points = np.asarray([(point.x, point.y) for point in landmarks], dtype=np.float32)
    if not np.isfinite(points).all() or np.max(np.abs(points)) > 3:
        return None
    return points * np.float32([width, height])


def _face_features(result, width: int, height: int, offset: tuple[int, int] = (0, 0)) -> list[_FaceFeatures]:
    if result is None:
        return []
    origin = np.asarray(offset, dtype=np.float32)
    matrices = result.facial_transformation_matrixes
    blendshapes = result.face_blendshapes
    features = []
    for index, landmarks in enumerate(result.face_landmarks):
        points = _landmark_pixels(landmarks, width, height, 468)
        if points is None:
            continue
        pose = _head_angles(matrices[index]) if index < len(matrices) else None
        scores = (
            {shape.category_name: shape.score for shape in blendshapes[index]}
            if index < len(blendshapes) else {}
        )
        features.append(_FaceFeatures(points + origin, pose, scores))
    return features


def _match_faces(boxes: list[Box], meshes: list[np.ndarray]) -> dict[int, int]:
    candidates = []
    for mesh_index, mesh in enumerate(meshes):
        outline = mesh[list(_FACE_OVAL)]
        left, top = outline.min(axis=0)
        right, bottom = outline.max(axis=0)
        area = (right - left) * (bottom - top)
        for box_index, (bx1, by1, bx2, by2) in enumerate(boxes):
            intersection = max(0.0, min(right, bx2) - max(left, bx1)) * max(
                0.0, min(bottom, by2) - max(top, by1)
            )
            union = area + (bx2 - bx1) * (by2 - by1) - intersection
            if union > 0 and intersection / union >= 0.18:
                candidates.append((intersection / union, box_index, mesh_index))

    matches = {}
    assigned = set()
    for _, box_index, mesh_index in sorted(candidates, key=lambda item: -item[0]):
        if box_index not in matches and mesh_index not in assigned:
            matches[box_index] = mesh_index
            assigned.add(mesh_index)
    return matches


def _clear_face(gray: np.ndarray, mesh: np.ndarray) -> bool:
    x, y, width, height = cv2.boundingRect(mesh[list(_FACE_OVAL)])
    if min(width, height) < 34:
        return False
    frame_height, frame_width = gray.shape
    roi = gray[max(0, y):min(frame_height, y + height), max(0, x):min(frame_width, x + width)]
    return (
        roi.size >= 0.80 * width * height
        and roi.std() >= 8
        and cv2.Laplacian(roi, cv2.CV_32F).var() >= 8
    )


def _head_angles(matrix) -> tuple[float, float] | None:
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        return None
    # MediaPipe's canonical model faces +Z, in a right-handed camera space with +Y up.
    forward = matrix[:3, 2]
    norm = np.linalg.norm(forward)
    if norm < 1e-6 or forward[2] / norm < 0.12:
        return None
    yaw = np.degrees(np.arctan2(forward[0], forward[2]))
    pitch = np.degrees(np.arctan2(forward[1], np.hypot(forward[0], forward[2])))
    return float(yaw), float(pitch)


def _direction(x: float, up: float, horizontal_limit: float, vertical_limit: float) -> str:
    horizontal, vertical = abs(x) / horizontal_limit, abs(up) / vertical_limit
    if max(horizontal, vertical) < 1:
        return "forward"
    if horizontal >= vertical:
        return "right" if x > 0 else "left"
    return "up" if up > 0 else "down"


def _eye_measurements(mesh: np.ndarray, eye: tuple[int, int, int, int, int]):
    left_corner, right_corner, upper, lower, iris = eye
    left, right = mesh[left_corner], mesh[right_corner]
    axis = right - left
    width = np.linalg.norm(axis)
    if width < 8:
        return None
    along = axis / width
    down = np.array([-along[1], along[0]])
    lids = mesh[lower] - mesh[upper]
    opening = float(lids @ down)
    ratio = opening / width
    if iris + 4 >= len(mesh) or not 0.13 <= ratio <= 0.56:
        return ratio, None

    pupil = mesh[iris]
    ring = mesh[iris + 1:iris + 5]
    diameter = float(np.ptp(ring @ along)) / width
    target_x = float((pupil - (left + right) / 2) @ along) / width
    target_y = float((pupil - (mesh[upper] + mesh[lower]) / 2) @ down) / opening
    if not 0.14 <= diameter <= 0.65 or abs(target_x) > 0.45 or abs(target_y) > 0.65:
        return ratio, None
    return ratio, (target_x, target_y)


def _gaze(eyes: list, pose: tuple[float, float] | None) -> str:
    if pose is None or abs(pose[0]) > 32 or abs(pose[1]) > 26:
        return "unknown"
    if any(eye is None or eye[1] is None for eye in eyes):
        return "unknown"
    (left_x, left_y), (right_x, right_y) = (eye[1] for eye in eyes)
    if abs(left_x - right_x) > 0.18 or abs(left_y - right_y) > 0.38:
        return "unknown"
    return _direction((left_x + right_x) / 2, -(left_y + right_y) / 2, 0.10, 0.21)


def _expression(mesh: np.ndarray, eyes: list, scores: dict[str, float]) -> str:
    both_eyes_closed = all(eye is not None and 0 <= eye[0] < 0.105 for eye in eyes)
    if min(scores.get("eyeBlinkLeft", 0), scores.get("eyeBlinkRight", 0)) >= 0.58 or both_eyes_closed:
        return "blink"
    mouth_width = np.linalg.norm(mesh[61] - mesh[291])
    if mouth_width < 8 or any(eye is None for eye in eyes):
        return "unknown"
    mouth_opening = np.linalg.norm(mesh[13] - mesh[14]) / mouth_width
    if scores.get("jawOpen", 0) >= 0.42 or mouth_opening >= 0.29:
        return "mouth_open"
    return "neutral"


def _motion_shape(mesh: np.ndarray, eyes: list) -> tuple[float, float, float] | None:
    if any(eye is None for eye in eyes):
        return None
    mouth_width = np.linalg.norm(mesh[61] - mesh[291])
    if mouth_width < 12 or any(not 0 <= eye[0] <= 0.7 for eye in eyes):
        return None
    jaw = float(np.linalg.norm(mesh[13] - mesh[14]) / mouth_width)
    return eyes[0][0], eyes[1][0], jaw


def _hand_mask(result, width: int, height: int) -> np.ndarray | None:
    if result is None or not result.hand_landmarks:
        return None
    mask = np.zeros((height, width), dtype=np.uint8)
    for hand in result.hand_landmarks:
        points = _landmark_pixels(hand, width, height, 21)
        if points is None:
            continue
        palm_width = np.linalg.norm(points[5] - points[17])
        if palm_width < 5:
            continue
        pixels = np.rint(points).astype(np.int32)
        palm = cv2.convexHull(pixels[[0, 1, 2, 5, 9, 13, 17]])
        cv2.fillConvexPoly(mask, palm, 255)
        thickness = max(2, round(0.18 * palm_width))
        for finger in _FINGERS:
            cv2.polylines(mask, [pixels[list(finger)]], False, 255, thickness)
    return mask


def _covers_face(hand_mask: np.ndarray | None, box: Box, mesh: np.ndarray | None) -> bool:
    if hand_mask is None:
        return False
    left, top, right, bottom = box
    if right <= left or bottom <= top:
        return False
    hand_roi = hand_mask[top:bottom, left:right]
    if not cv2.countNonZero(hand_roi):
        return False

    area = np.zeros_like(hand_roi)
    if mesh is not None:
        outline = np.rint(mesh[list(_FACE_OVAL)] - np.float32([left, top])).astype(np.int32)
        cv2.fillConvexPoly(area, cv2.convexHull(outline), 255)
    else:
        height, width = area.shape
        cv2.ellipse(area, (width // 2, height // 2), (round(0.38 * width), round(0.43 * height)),
                    0, 0, 360, 255, cv2.FILLED)
    intersection = cv2.countNonZero(cv2.bitwise_and(area, hand_roi))
    return intersection >= max(14, 0.013 * cv2.countNonZero(area))
