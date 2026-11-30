"""Read and validate the dataset manifest used throughout the assignment."""

import csv
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath


FAKE = 0
REAL = 1
PRESENTATIONS = ("real", "print", "screen", "replay")
SPLITS = ("train", "val", "test")
MANIFEST_FIELDS = ("path", "subject", "presentation", "split")


@dataclass(frozen=True)
class Record:
    path: Path
    subject: str
    presentation: str
    split: str

    @property
    def label(self) -> int:
        return REAL if self.presentation == "real" else FAKE


@contextmanager
def manifest_lock(manifest: Path) -> Iterator[None]:
    """Serialize collecting and splitting while the manifest may be modified."""
    lock_path = manifest.with_name(f".{manifest.name}.collect.lock")
    try:
        handle = lock_path.open("x")
    except FileExistsError as error:
        raise FileExistsError(
            "The manifest is busy. Finish the other collect or prepare session before retrying."
        ) from error

    try:
        handle.close()
        yield
    finally:
        lock_path.unlink(missing_ok=True)


def read_manifest(path: str | Path, require_splits: bool = True) -> list[Record]:
    """Read a private manifest, rejecting ambiguous or invalid dataset entries."""
    manifest = Path(path).resolve()
    records = []
    seen_paths = set()
    with manifest.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != MANIFEST_FIELDS:
            raise ValueError("Manifest header must be path,subject,presentation,split.")

        for row in reader:
            location = f"{manifest.name}, line {reader.line_num}"
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{location}: expected four CSV fields.")

            raw_path = row["path"].strip()
            subject = row["subject"].strip()
            presentation = row["presentation"].strip()
            split = row["split"].strip()
            relative = Path(raw_path.replace("\\", "/"))
            if (
                not raw_path
                or relative.is_absolute()
                or PureWindowsPath(raw_path).drive
                or ".." in relative.parts
            ):
                raise ValueError(f"{location}: supply a path inside the manifest folder.")
            if not subject:
                raise ValueError(f"{location}: supply an ID for the person depicted.")
            if presentation not in PRESENTATIONS:
                choices = ", ".join(PRESENTATIONS)
                raise ValueError(f"{location}: presentation must be one of {choices}.")
            if split and split not in SPLITS:
                choices = ", ".join(SPLITS)
                raise ValueError(f"{location}: split must be empty or one of {choices}.")

            image_path = (manifest.parent / relative).resolve()
            if not image_path.is_relative_to(manifest.parent):
                raise ValueError(f"{location}: the path resolves outside the manifest folder.")
            if not image_path.is_file():
                raise ValueError(f"{location}: image file does not exist ({raw_path}).")
            if image_path in seen_paths:
                raise ValueError(f"{location}: duplicate image path ({raw_path}).")

            seen_paths.add(image_path)
            records.append(Record(image_path, subject, presentation, split))

    if not records:
        raise ValueError("The manifest is empty. Collect and list images first.")
    _validate_splits(records, require_splits)
    return records


def _validate_splits(records: list[Record], require_splits: bool) -> None:
    splits = {record.split for record in records}
    if splits == {""}:
        if require_splits:
            raise ValueError("The manifest has no splits. Run python -m liveness.prepare first.")
        return
    if "" in splits:
        raise ValueError("Fill every split manually, or clear all split values and run prepare.")

    subject_splits = {}
    for record in records:
        prior = subject_splits.setdefault(record.subject, record.split)
        if prior != record.split:
            raise ValueError(
                f"Subject {record.subject!r} appears in both {prior} and {record.split}. "
                "Keep every image of that person in one split."
            )

    stats = summarize(records)
    for split in SPLITS:
        counts = stats.get(split)
        if counts is None:
            raise ValueError(f"Add a subject to the {split} split.")
        if not counts["real"] or not sum(counts[kind] for kind in PRESENTATIONS[1:]):
            raise ValueError(
                f"The {split} split needs both REAL and FAKE images. "
                "Collect the missing class or move entire subjects between splits."
            )


def summarize(records: list[Record]) -> dict[str, dict[str, int]]:
    """Count distinct subjects and images per presentation in each split."""
    stats = {}
    subjects = defaultdict(set)
    for record in records:
        if record.split not in stats:
            stats[record.split] = {"subjects": 0, **dict.fromkeys(PRESENTATIONS, 0)}
        stats[record.split][record.presentation] += 1
        subjects[record.split].add(record.subject)

    for split, identities in subjects.items():
        stats[split]["subjects"] = len(identities)
    return stats
