"""Import spaced face crops from prerecorded clips of a consenting subject."""

import argparse
import math
from pathlib import Path

import cv2

from .camera import FaceDetector
from .collect import read_capture_manifest, save_capture, subject_id
from .data import PRESENTATIONS, manifest_lock


ROTATIONS = {
    0: None,
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def import_clip(
    path: Path,
    detector: FaceDetector,
    manifest: Path,
    rows: list[dict[str, str]],
    args: argparse.Namespace,
) -> int:
    capture = cv2.VideoCapture(str(path))
    saved = 0
    timestamp = None
    next_sample = 0.0
    rotate = ROTATIONS[args.rotate]

    try:
        if not capture.isOpened():
            raise OSError(f"Could not open {path.name}. Export it as an H.264 MP4 and retry.")

        capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_period = 1 / fps if math.isfinite(fps) and fps > 0 else None

        while saved < args.count:
            ok, frame = capture.read()
            if not ok or frame is None or frame.size == 0:
                break

            reported = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if math.isfinite(reported) and reported >= 0 and (timestamp is None or reported > timestamp):
                timestamp = reported
            elif timestamp is None:
                timestamp = 0.0
            elif frame_period is not None:
                timestamp += frame_period
            else:
                raise OSError(f"Could not read frame timing from {path.name}. Export it as an H.264 MP4 and retry.")

            if timestamp + 1e-6 < next_sample:
                continue
            next_sample = timestamp + args.interval
            if rotate is not None:
                frame = cv2.rotate(frame, rotate)
            face = detector.crop_face(frame)
            if face is not None:
                save_capture(manifest, rows, face.image, args.subject, args.presentation)
                saved += 1
    finally:
        capture.release()

    if timestamp is None:
        raise OSError(f"No video frames could be decoded from {path.name}. Export it as an H.264 MP4 and retry.")
    return saved


def import_videos(args: argparse.Namespace) -> None:
    paths = [path.resolve() for path in args.video]
    for path in paths:
        if not path.is_file():
            raise OSError(f"Video file does not exist: {path}")
    if len(set(paths)) != len(paths):
        raise ValueError("Each video file may appear only once per import.")

    manifest = args.manifest.resolve()
    manifest.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    empty = []

    with manifest_lock(manifest):
        rows = read_capture_manifest(manifest)
        detector = FaceDetector()
        for path in paths:
            count = import_clip(path, detector, manifest, rows, args)
            print(f"Imported {count} crops from {path.name}.")
            total += count
            if count == 0:
                empty.append(path.name)

    print(f"Saved {total} new crops to {manifest}.")
    if empty:
        names = ", ".join(empty)
        raise ValueError(
            f"No faces were detected in sampled frames from {names}. "
            "Check that the clip is upright and shows a frontal face. Use --rotate for sideways clips."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", required=True, type=subject_id, help="Pseudonymous subject ID")
    parser.add_argument("--presentation", required=True, choices=PRESENTATIONS)
    parser.add_argument("--video", required=True, nargs="+", type=Path, help="Local MP4 or MOV clips")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds of video between sampled frames")
    parser.add_argument("--count", type=int, default=20, help="Maximum saved crops per clip")
    parser.add_argument("--rotate", type=int, choices=ROTATIONS.keys(), default=0,
                        help="Extra clockwise rotation in degrees after any automatic orientation")
    args = parser.parse_args()

    if args.count <= 0:
        parser.error("--count must be positive")
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be a finite, positive number")

    try:
        import_videos(args)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"import_video: {error}\n")


if __name__ == "__main__":
    main()
