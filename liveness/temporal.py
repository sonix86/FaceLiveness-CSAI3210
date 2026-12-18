"""Combine a short window of per-face liveness scores with passive facial motion."""

from collections import deque
from dataclasses import dataclass, field
import math
from statistics import median

import cv2
import numpy as np

from .camera import Box, FaceCrop, box_iou
from .face_observations import FaceObservation
from .planar_motion import gray_view, moves_as_plane
from .presentation_context import PresentationEvidence


SCORE_WINDOW = 0.95
TRACK_GAP = 2.4
SURFACE_WINDOW = 2.4
MIN_DECISION_EDGE = 34
MOTION_BONUS = 0.035


@dataclass(frozen=True)
class Decision:
    label: str
    score: float | None = None
    detail: str = ""


@dataclass
class _Track:
    box: Box
    signature: np.ndarray
    seen: float
    scores: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=12))
    motion_ref: tuple[float, FaceObservation] | None = None
    motion_until: float = -math.inf
    last_live: tuple[float, float] | None = None
    surface_hits: deque[float] = field(default_factory=lambda: deque(maxlen=12))
    surface_until: float = -math.inf
    surface_detail: str = ""
    previous_view: tuple[float, np.ndarray, Box] | None = None

    def observe_motion(self, observation: FaceObservation, now: float) -> bool:
        if observation.pose is None or observation.motion_shape is None:
            self.motion_ref = None
            self.motion_until = -math.inf
            return False

        if self.motion_ref is not None:
            before, previous = self.motion_ref
            elapsed = now - before
            if elapsed < 0.09:
                return now < self.motion_until
            if (elapsed <= 0.55 and max(abs(a - b) for a, b in zip(observation.pose, previous.pose)) <= 9
                    and abs(observation.pose[0]) < 38):
                left, right, jaw = [new - old for new, old in zip(observation.motion_shape, previous.motion_shape)]
                blink = left * right > 0 and min(abs(left), abs(right)) >= 0.072
                mouth_moved = abs(jaw) >= 0.15 and max(abs(left), abs(right)) < 0.08
                if blink or mouth_moved:
                    self.motion_until = now + 0.75
        self.motion_ref = now, observation
        return now < self.motion_until


class TemporalLiveness:
    def __init__(self, threshold: float):
        self.threshold = threshold
        self._tracks: list[_Track] = []

    def update(self, faces: list[FaceCrop], scores: list[float], observations: list[FaceObservation],
               borders: list[bool | PresentationEvidence], now: float,
               frame: np.ndarray | None = None) -> list[Decision]:
        boxes = [face.face_box or face.box for face in faces]
        signatures = [_signature(face.image) for face in faces]
        matches = self._match(boxes, signatures, now)
        view, scale = gray_view(frame) if frame is not None and faces else (None, 1.0)
        active = []
        decisions = []
        for index, (face, box, signature, score, observation, border) in enumerate(zip(
            faces, boxes, signatures, scores, observations, borders, strict=True,
        )):
            track = matches.get(index)
            if track is None:
                track = _Track(box, signature, now)
            track.box, track.signature, track.seen = box, signature, now
            active.append(track)
            evidence = border if isinstance(border, PresentationEvidence) else PresentationEvidence(border)
            planar = False
            if view is not None:
                if evidence.border and track.previous_view is not None:
                    before, old_view, old_box = track.previous_view
                    if .08 <= now - before <= 1.5:
                        planar = moves_as_plane(old_view, view, old_box)
                track.previous_view = now, view, tuple(round(value * scale) for value in box)
            decisions.append(self._decide(track, face, score, observation, evidence, planar, now))
        self._tracks = active
        return decisions

    def _match(self, boxes: list[Box], signatures: list[np.ndarray], now: float) -> dict[int, _Track]:
        options = []
        for index, (box, signature) in enumerate(zip(boxes, signatures, strict=True)):
            for old, track in enumerate(self._tracks):
                overlap = box_iou(box, track.box)
                if now - track.seen > TRACK_GAP or overlap < 0.22:
                    continue
                difference = np.mean(np.abs(signature - track.signature))
                if difference <= 0.16:
                    options.append((float(overlap - difference), index, old))
        matches = {}
        used = set()
        for _, index, old in sorted(options, reverse=True):
            if index not in matches and old not in used:
                matches[index] = self._tracks[old]
                used.add(old)
        return matches

    def _decide(self, track: _Track, face: FaceCrop, score: float, observation: FaceObservation,
                evidence: PresentationEvidence, planar: bool, now: float) -> Decision:
        left, top, right, bottom = track.box
        edge = min(right - left, bottom - top)
        border = evidence.border
        while track.surface_hits and now - track.surface_hits[0] > SURFACE_WINDOW:
            track.surface_hits.popleft()
        surface = evidence.confirmed or (border and planar)
        if surface:
            track.surface_hits.append(now)
            track.scores.clear()
            track.motion_ref = None
            track.motion_until = -math.inf
            track.last_live = None
            detail = "Face on screen or print" if evidence.confirmed else "Face moves with flat image"
            if len(track.surface_hits) >= 2 and now - track.surface_hits[0] >= .15:
                track.surface_until = now + .60
                track.surface_detail = detail
            if now > track.surface_until:
                return Decision("CHECKING", detail="Checking image surface")
        if now <= track.surface_until:
            # Do not display the crop model's raw score as if it were the fused
            # decision probability. It can be high for a photographed portrait.
            return Decision("FAKE", detail=track.surface_detail)
        if edge < MIN_DECISION_EDGE or not math.isfinite(score) or not 0 <= score <= 1:
            track.scores.clear()
            track.motion_ref = None
            track.motion_until = -math.inf
            track.last_live = None
            return Decision("UNCERTAIN", detail="Face too small" if edge < MIN_DECISION_EDGE else "Insufficient evidence")

        # Retain one recent previous observation when CPU inference takes longer
        # than the smoothing window. Otherwise slow cameras stay CHECKING forever.
        while len(track.scores) > 1 and now - track.scores[0][0] > SCORE_WINDOW:
            track.scores.popleft()
        # A strong contradictory frame clears earlier evidence immediately.
        if score < self.threshold - 0.18 and track.scores and track.scores[-1][1] > self.threshold:
            track.scores.clear()
            track.motion_ref = None
            track.motion_until = -math.inf
            track.last_live = None
        track.scores.append((now, score))
        motion = track.observe_motion(observation, now)
        if len(track.scores) < 2 or now - track.scores[0][0] < 0.15:
            return Decision("CHECKING")

        smoothed = float(median(value for _, value in track.scores))
        motion_detail = "Facial motion observed" if motion else ""
        angle = observation.pose
        yaw = angle[0] if angle is not None else None
        if smoothed > self.threshold and score > self.threshold - (0.0 if border else 0.07):
            if score > self.threshold and yaw is not None and not border:
                track.last_live = now, yaw
            return Decision("REAL", smoothed, motion_detail)
        if motion and not border and min(smoothed, score) > self.threshold - MOTION_BONUS:
            return Decision("REAL", smoothed, motion_detail)
        profile = face.profile or (yaw is not None and abs(yaw) >= 26)
        if (profile and yaw is not None and track.last_live is not None and not border
                and now - track.last_live[0] < 1.2 and abs(yaw - track.last_live[1]) >= 14
                and min(smoothed, score) > self.threshold - 0.11):
            return Decision("REAL", smoothed, "Continuous head turn")
        if smoothed > self.threshold:
            return Decision("CHECKING")
        weak = profile or edge < 50 or face.detection_score < 0.80
        if weak and not border and (profile or smoothed > self.threshold - 0.12):
            detail = "Profile needs more detail" if profile else "Face needs more detail"
            return Decision("UNCERTAIN", smoothed, motion_detail or detail)
        return Decision("FAKE", smoothed, motion_detail)


def _signature(crop: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    pixels = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return pixels - pixels.mean()
