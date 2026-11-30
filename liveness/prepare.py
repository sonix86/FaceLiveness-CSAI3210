"""Assign train, validation, and test splits by the person depicted."""

import argparse
import csv
import os
import random
import sys
import tempfile
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from .data import MANIFEST_FIELDS, PRESENTATIONS, SPLITS, Record, manifest_lock, read_manifest, summarize


def _assign_splits(records: list[Record], seed: int) -> list[Record]:
    presentations = defaultdict(set)
    for record in records:
        presentations[record.subject].add(record.presentation)

    subjects = sorted(presentations)
    if len(subjects) < len(SPLITS):
        raise ValueError("Collect data from at least three consenting people for subject-disjoint splits.")

    real_subjects = {subject for subject in subjects if "real" in presentations[subject]}
    fake_subjects = {subject for subject in subjects if presentations[subject] - {"real"}}
    if min(len(real_subjects), len(fake_subjects)) < len(SPLITS):
        raise ValueError(
            "Each split needs both classes. Collect REAL images of at least three people "
            "and FAKE images depicting at least three people."
        )

    rng = random.Random(seed)
    holdout_size = max(1, round(len(subjects) * 0.2))
    targets = {"train": len(subjects) - 2 * holdout_size, "val": holdout_size, "test": holdout_size}
    reserve_order = sorted(SPLITS, key=targets.get)
    groups = [
        sorted(real_subjects & fake_subjects),
        sorted(real_subjects - fake_subjects),
        sorted(fake_subjects - real_subjects),
    ]

    best_assignment = {}
    best_score = (float("inf"), float("inf"))
    for _ in range(256):
        mixed, real_only, fake_only = [group.copy() for group in groups]
        for group in (mixed, real_only, fake_only):
            rng.shuffle(group)

        members = {split: [] for split in SPLITS}
        coverage = {split: set() for split in SPLITS}
        for split in reserve_order:
            reserved = [mixed.pop()] if mixed else [real_only.pop(), fake_only.pop()]
            members[split].extend(reserved)
            for subject in reserved:
                coverage[split].update(presentations[subject])

        remaining = mixed + real_only + fake_only
        rng.shuffle(remaining)
        for subject in remaining:
            priority = list(SPLITS)
            rng.shuffle(priority)
            split = max(
                priority,
                key=lambda name: (
                    len(presentations[subject] - coverage[name]),
                    targets[name] - len(members[name]),
                ),
            )
            members[split].append(subject)
            coverage[split].update(presentations[subject])

        score = (
            sum(len(PRESENTATIONS) - len(coverage[split]) for split in SPLITS),
            sum(abs(len(members[split]) - targets[split]) for split in SPLITS),
        )
        if score < best_score:
            best_score = score
            best_assignment = {
                subject: split for split, split_subjects in members.items() for subject in split_subjects
            }
        if score == (0, 0):
            break

    return [replace(record, split=best_assignment[record.subject]) for record in records]


def _write_manifest(manifest: Path, records: list[Record]) -> None:
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=manifest.parent, prefix=".manifest-", suffix=".tmp",
            mode="w", encoding="utf-8", newline="", delete=False,
        ) as target:
            temporary_path = Path(target.name)
            writer = csv.writer(target)
            writer.writerow(MANIFEST_FIELDS)
            for record in records:
                relative_path = record.path.relative_to(manifest.parent).as_posix()
                writer.writerow((relative_path, record.subject, record.presentation, record.split))
        os.replace(temporary_path, manifest)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _print_summary(records: list[Record]) -> None:
    stats = summarize(records)
    for split in SPLITS:
        counts = stats[split]
        classes = ", ".join(f"{kind}={counts[kind]}" for kind in PRESENTATIONS)
        print(f"{split}: {counts['subjects']} subjects, {classes}")
        absent = [kind for kind in PRESENTATIONS if counts[kind] == 0]
        if absent:
            print(
                f"Warning: {split} lacks {', '.join(absent)}. "
                "Collect these presentations for subjects in this split.",
                file=sys.stderr,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--seed", type=int, default=3210)
    args = parser.parse_args()

    manifest = args.manifest.resolve()
    try:
        with manifest_lock(manifest):
            records = read_manifest(manifest, require_splits=False)
            if records[0].split:
                print("Existing subject-disjoint splits validated.")
            else:
                records = _assign_splits(records, args.seed)
                _write_manifest(manifest, records)
        _print_summary(records)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
