"""Record labeled face crops from a consenting subject with visible preview."""

import argparse
import csv
import math
import time
from pathlib import Path
from uuid import uuid4

import cv2

from .camera import FaceDetector, preview_camera, read_frame, show_preview
from .data import MANIFEST_FIELDS, PRESENTATIONS, manifest_lock, read_manifest


def subject_id(value: str) -> str:
    subject = value.strip()
    if not subject or any(character in subject for character in ("\n", "\r", "\x00")):
        raise argparse.ArgumentTypeError("must be a non-empty, single-line pseudonym")
    return subject


def read_capture_manifest(manifest: Path) -> list[dict[str, str]]:
    if not manifest.exists():
        return []

    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != MANIFEST_FIELDS:
            raise ValueError("The manifest must have path,subject,presentation,split columns.")
        rows = list(reader)

    if rows:
        records = read_manifest(manifest, require_splits=False)
        if any(record.split for record in records):
            raise ValueError("The manifest already has assigned splits. Collect into a new manifest.")
    return rows


def save_capture(manifest: Path, rows: list[dict[str, str]], crop, subject: str, presentation: str):
    ok, encoded = cv2.imencode(".png", crop)
    if not ok:
        raise OSError("Could not encode the face crop.")

    image_dir = (manifest.parent / "images").resolve()
    if not image_dir.is_relative_to(manifest.parent):
        raise ValueError("The images directory resolves outside the manifest folder.")
    image_dir.mkdir(exist_ok=True)
    image_path = image_dir / f"{uuid4().hex}.png"
    row = {
        "path": image_path.relative_to(manifest.parent).as_posix(),
        "subject": subject,
        "presentation": presentation,
        "split": "",
    }
    tmp_manifest = manifest.with_name(f".{manifest.name}.{uuid4().hex}.tmp")
    image_created = False
    try:
        with image_path.open("xb") as image:
            image_created = True
            image.write(encoded.tobytes())

        with tmp_manifest.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
            writer.writerow(row)
        tmp_manifest.replace(manifest)
    except Exception:
        tmp_manifest.unlink(missing_ok=True)
        if image_created:
            image_path.unlink(missing_ok=True)
        raise

    rows.append(row)


def collect(args: argparse.Namespace) -> int:
    manifest = args.manifest.resolve()
    manifest.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    next_capture = None
    detector = FaceDetector()
    window = "CSAI-3210 - Dataset Capture"

    with manifest_lock(manifest):
        rows = read_capture_manifest(manifest)
        with preview_camera(args.source, window, args.backend) as camera:
            while count < args.count:
                frame = read_frame(camera)
                faces = detector.crop_faces(frame)
                face = faces[0] if len(faces) == 1 else None
                now = time.monotonic()

                if next_capture is not None and now >= next_capture and face is not None:
                    save_capture(manifest, rows, face.image, args.subject, args.presentation)
                    count += 1
                    next_capture = time.monotonic() + args.interval

                status = f"{args.presentation} | {count}/{args.count} saved"
                if len(faces) > 1:
                    status += " | Keep one face in view"
                elif not faces:
                    status += " | No face detected"
                controls = "Space to start | Q or Esc to quit" if next_capture is None else "Q or Esc to quit"
                key = show_preview(window, frame, face, status, controls)
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key == ord(" ") and next_capture is None:
                    next_capture = time.monotonic()

    print(f"Saved {count} new crops to {manifest}.")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0", help="Camera index or HTTP(S)/RTSP stream URL")
    parser.add_argument("--backend", choices=("auto", "dshow"), default="auto",
                        help="Use DirectShow for a Windows virtual camera when needed")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--subject", required=True, type=subject_id, help="Pseudonymous subject ID")
    parser.add_argument("--presentation", required=True, choices=PRESENTATIONS)
    parser.add_argument("--count", type=int, default=25)
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between saved crops")
    args = parser.parse_args()

    if args.count <= 0:
        parser.error("--count must be positive")
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be a finite, positive number")

    try:
        collect(args)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"collect: {error}\n")


if __name__ == "__main__":
    main()
