"""Show liveness scores and separate observations for faces in a live camera view."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image

from . import APP_VERSION, BASE_CHECKPOINT, DISTANCE_CHECKPOINT, LIVE_CHECKPOINT
from .accessories import AccessoryObserver
from .camera import FaceDetector, box_iou, preview_camera, read_frame
from .face_like import illustrated_faces
from .face_observations import FaceObservation, FaceObserver
from .hair_occlusion import HairObservation, HairObserver
from .model import LivenessPredictor, predict_live_crops
from .presentation_context import PresentationObserver, has_presentation_border
from .temporal import TemporalLiveness


LABEL_COLORS = {
    "REAL": (136, 231, 150),
    "FAKE": (115, 181, 255),
    "CHECKING": (181, 202, 217),
    "UNCERTAIN": (181, 202, 217),
    "FACE-LIKE IMAGE": (220, 184, 125),
}
HAIR_LABELS = {
    "eyes_and_nose": "Hair over eyes and nose",
    "eyes": "Hair over eyes",
    "nose": "Hair over nose",
}
PANEL_COLOR = (25, 27, 31)
TEXT_COLOR = (225, 231, 237)
SUBTLE_COLOR = (185, 196, 207)
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass(frozen=True)
class FaceResult:
    box: tuple[int, int, int, int]
    label: str
    score: float | None
    observation: FaceObservation
    accessories: tuple[str, ...]
    hair: HairObservation
    possible_border: bool
    detail: str = ""


def classify_faces(
    frame: np.ndarray,
    detector: FaceDetector,
    predictor: LivenessPredictor,
    observer: FaceObserver,
    accessory_observer: AccessoryObserver,
    hair_observer: HairObserver,
    temporal: TemporalLiveness,
    now: float,
    distance_predictor: LivenessPredictor | None = None,
    presentation_observer: PresentationObserver | None = None,
) -> list[FaceResult]:
    drawings = illustrated_faces(frame)
    drawings_results = [FaceResult(box, "FACE-LIKE IMAGE", None, FaceObservation(), (), HairObservation(), False)
                        for box in drawings]
    faces = [face for face in detector.crop_faces(frame)
             if not any(_on_illustration(face.face_box or face.box, drawing) for drawing in drawings)]
    if not faces:
        temporal.update([], [], [], [], now)
        return drawings_results

    faces.sort(key=lambda face: face.face_box or face.box)
    boxes = [face.face_box or face.box for face in faces]
    images = [Image.fromarray(cv2.cvtColor(face.image, cv2.COLOR_BGR2RGB)) for face in faces]
    scores = predict_live_crops(images, predictor, distance_predictor)
    observations = observer.observe(frame, boxes)
    tight_crops = [frame[top:bottom, left:right] for left, top, right, bottom in boxes]
    accessories = accessory_observer.observe(tight_crops)
    hair = hair_observer.observe(frame, boxes)
    evidence = (presentation_observer.observe(frame, boxes) if presentation_observer is not None
                else has_presentation_border(frame, boxes))
    borders = [item if isinstance(item, bool) else item.border for item in evidence]
    decisions = temporal.update(faces, scores, observations, evidence, now, frame)
    people = [FaceResult(box, decision.label, decision.score, observation, items, hair_cover, border, decision.detail)
              for box, decision, observation, items, hair_cover, border in zip(
                  boxes, decisions, observations, accessories, hair, borders, strict=True)]
    return sorted([*people, *drawings_results], key=lambda result: result.box)


def _on_illustration(face: tuple[int, int, int, int], drawing: tuple[int, int, int, int]) -> bool:
    left, top, right, bottom = face
    center_x, center_y = (left + right) / 2, (top + bottom) / 2
    return (drawing[0] <= center_x <= drawing[2] and drawing[1] <= center_y <= drawing[3]
            and box_iou(face, drawing) >= 0.12)


def observation_lines(
    result: FaceResult, hand_available: bool, accessory_available: bool,
) -> tuple[str, ...]:
    if result.label == "FACE-LIKE IMAGE":
        return ("Drawn face pattern",)
    observation = result.observation
    eyes_covered = "sunglasses" in result.accessories or result.hair.eye_zone_covered is True
    gaze = "unknown" if eyes_covered else observation.gaze_direction
    expression = observation.expression
    if (eyes_covered and expression == "blink") or ("mask" in result.accessories and expression == "mouth_open"):
        expression = "unknown"

    if not hand_available:
        hand = "Hand overlap unavailable"
    elif observation.hand_overlap:
        hand = "Hand overlap detected"
    else:
        hand = "No hand overlap detected"
    if result.accessories:
        accessories = "Accessories " + ", ".join(result.accessories)
    else:
        accessories = "No accessory detected" if accessory_available else "Accessories unavailable"
    lines = (
        f"Head {observation.head_direction}   Gaze {gaze}",
        f"Expression {expression.replace('_', ' ')}",
        hand,
        accessories,
    )
    hair = HAIR_LABELS.get(result.hair.label)
    if hair:
        lines = (*lines, hair)
    if result.possible_border:
        lines = (*lines, "Possible border")
    return (*lines, result.detail) if result.detail else lines


def score_label(result: FaceResult) -> str:
    if result.score is None:
        return result.label
    return f"{result.label}  score {result.score:.3f}"


def draw_face_label(
    display: np.ndarray, frame_size: tuple[int, int], number: int, result: FaceResult, scale: float,
) -> None:
    width, height = frame_size
    left, top, right, bottom = result.box
    color = LABEL_COLORS[result.label]
    cv2.rectangle(display, (left, top), (right - 1, bottom - 1), color, max(1, round(2 * scale)))

    label = f"{number}  {score_label(result)}"
    font_size = 0.53 * scale
    (text_width, text_height), baseline = cv2.getTextSize(label, FONT, font_size, 1)
    padding = max(2, round(5 * scale))
    if text_width + 2 * padding > width:
        label = f"{number}  {result.label}"
        (text_width, text_height), baseline = cv2.getTextSize(label, FONT, font_size, 1)
    badge_width = text_width + 2 * padding
    badge_height = text_height + baseline + 2 * padding
    x = max(0, min(left, width - badge_width))
    if top >= badge_height:
        y = top - badge_height
    else:
        y = max(0, min(bottom, height - badge_height))
    cv2.rectangle(display, (x, y),
                  (min(width - 1, x + badge_width - 1), min(height - 1, y + badge_height - 1)),
                  color, -1)
    cv2.putText(display, label, (x + padding, y + padding + text_height), FONT, font_size,
                PANEL_COLOR, 1, cv2.LINE_AA)


def render_demo(
    frame: np.ndarray, results: list[FaceResult], hand_available: bool, accessory_available: bool, warning: bool,
) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = max(0.66, min(1.5, max(height, width) / 850))
    panel_width = round(300 * scale)
    line_height = round(21 * scale)
    margin = round(14 * scale)
    header_height = 3 * line_height + margin
    row_height = 8 * line_height + margin
    extra_height = max(0, header_height + len(results) * row_height + margin - height)
    display = cv2.copyMakeBorder(frame, 0, extra_height, 0, panel_width, cv2.BORDER_CONSTANT,
                                 value=PANEL_COLOR)

    panel_x = width + margin
    text_y = margin + round(12 * scale)
    faces = sum(result.label != "FACE-LIKE IMAGE" for result in results)
    if faces:
        status = "1 face in view" if faces == 1 else f"{faces} faces in view"
    else:
        status = "Face-like image" if results else "No face detected"
    cv2.putText(display, status, (panel_x, text_y), FONT, 0.71 * scale, TEXT_COLOR,
                max(1, round(2 * scale)), cv2.LINE_AA)
    cv2.putText(display, "Q or Esc to quit", (panel_x, text_y + line_height), FONT,
                0.56 * scale, SUBTLE_COLOR, 1, cv2.LINE_AA)
    if warning:
        cv2.putText(display, "Observation details limited", (panel_x, text_y + 2 * line_height),
                    FONT, 0.56 * scale, SUBTLE_COLOR, 1, cv2.LINE_AA)

    for number, result in enumerate(results, start=1):
        draw_face_label(display, (width, height), number, result, scale)
        y = text_y + header_height + (number - 1) * row_height
        color = LABEL_COLORS[result.label]
        cv2.putText(display, f"{number}  {score_label(result)}", (panel_x, y), FONT,
                    0.64 * scale, color, max(1, round(2 * scale)), cv2.LINE_AA)
        for line in observation_lines(result, hand_available, accessory_available):
            y += line_height
            cv2.putText(display, line, (panel_x, y), FONT, 0.56 * scale, TEXT_COLOR,
                        1, cv2.LINE_AA)
    return display


def show_demo(window: str, display: np.ndarray) -> int:
    cv2.imshow(window, display)
    key = cv2.waitKey(1) & 0xFF
    try:
        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            return ord("q")
    except cv2.error:
        return ord("q")
    return key


def run_demo(args: argparse.Namespace) -> None:
    cv2.setNumThreads(min(cv2.getNumThreads(), 4))
    detector = FaceDetector()
    predictor = LivenessPredictor(args.checkpoint, device=args.device)
    distance_checkpoint = args.distance_checkpoint
    if distance_checkpoint is None and args.checkpoint.name == LIVE_CHECKPOINT.name:
        beside = args.checkpoint.with_name(DISTANCE_CHECKPOINT.name)
        if beside.is_file():
            distance_checkpoint = beside
    distance_predictor = (LivenessPredictor(distance_checkpoint, device=args.device)
                          if distance_checkpoint else None)
    temporal = TemporalLiveness(predictor.threshold)
    presentation_observer = PresentationObserver()
    window = f"CSAI-3210 - Face Liveness v{APP_VERSION}"
    previous_warnings = ()

    with ExitStack() as resources:
        observer = FaceObserver()
        resources.callback(observer.close)
        accessory_observer = AccessoryObserver()
        resources.callback(accessory_observer.close)
        hair_observer = HairObserver()
        resources.callback(hair_observer.close)
        camera = resources.enter_context(preview_camera(args.source, window, args.backend))
        while True:
            frame = read_frame(camera)
            results = classify_faces(frame, detector, predictor, observer, accessory_observer, hair_observer,
                                     temporal, time.monotonic(), distance_predictor, presentation_observer)
            warnings = tuple(filter(None, (observer.warning, accessory_observer.warning, hair_observer.warning,
                                            presentation_observer.warning)))
            if warnings and warnings != previous_warnings:
                print("Face observations: " + " | ".join(warnings), file=sys.stderr, flush=True)
            previous_warnings = warnings
            display = render_demo(
                frame, results, observer.hand_available, accessory_observer.available, bool(warnings),
            )
            if show_demo(window, display) in (ord("q"), ord("Q"), 27):
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0", help="Camera index or HTTP(S)/RTSP stream URL")
    parser.add_argument("--backend", choices=("auto", "dshow"), default="auto",
                        help="Use DirectShow for a Windows virtual camera when needed")
    parser.add_argument("--checkpoint", type=Path,
                        default=LIVE_CHECKPOINT if LIVE_CHECKPOINT.is_file() else BASE_CHECKPOINT)
    parser.add_argument("--distance-checkpoint", type=Path, help="Optional checkpoint for small faces.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    try:
        run_demo(args)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"demo: {error}\n")


if __name__ == "__main__":
    main()
