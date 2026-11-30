"""Show face liveness scores from a local camera or phone video stream."""

import argparse
from pathlib import Path

import cv2
from PIL import Image

from .camera import FaceDetector, preview_camera, read_frame, show_preview
from .model import LivenessPredictor


LIVE_COLOR = (100, 230, 120)
FAKE_COLOR = (70, 160, 255)
NEUTRAL_COLOR = (205, 205, 205)


def run_demo(args: argparse.Namespace):
    detector = FaceDetector()
    predictor = LivenessPredictor(args.checkpoint, device=args.device)
    window = "CSAI-3210 - Face Liveness"
    controls = "Q or Esc to quit"

    with preview_camera(args.source, window, args.backend) as camera:
        while True:
            frame = read_frame(camera)
            face = detector.crop_face(frame)
            if face is not None:
                image = Image.fromarray(cv2.cvtColor(face.image, cv2.COLOR_BGR2RGB))
                score = predictor.predict_real(image)
                is_live = score > predictor.threshold
                label = "REAL" if is_live else "FAKE"
                color = LIVE_COLOR if is_live else FAKE_COLOR
                status = f"{label} | real score {score:.3f}"
            else:
                color = NEUTRAL_COLOR
                status = "No face detected"

            key = show_preview(window, frame, face, status, controls, color)
            if key in (ord("q"), ord("Q"), 27):
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0", help="Camera index or HTTP(S)/RTSP stream URL")
    parser.add_argument("--backend", choices=("auto", "dshow"), default="auto",
                        help="Use DirectShow for a Windows virtual camera when needed")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/best.pt"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    try:
        run_demo(args)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"demo: {error}\n")


if __name__ == "__main__":
    main()
