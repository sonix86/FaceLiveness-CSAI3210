import argparse
import csv
import hashlib
import json
from pathlib import Path

from torch.utils.data import DataLoader

from .data import read_manifest
from .images import FaceDataset, score_images
from .metrics import binary_report
from .model import LivenessPredictor


def evaluate(args: argparse.Namespace) -> None:
    predictor = LivenessPredictor(args.checkpoint, args.device)
    checkpoint = predictor.metadata
    manifest_signature = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if manifest_signature != checkpoint["manifest_sha256"]:
        raise ValueError("This manifest differs from the one used for training. Use the original manifest and holdout.")

    records = [record for record in read_manifest(args.manifest) if record.split == "test"]
    loader = DataLoader(FaceDataset(records), batch_size=32, pin_memory=predictor.device.type == "cuda")
    scores, _ = score_images(predictor.model, loader, predictor.device)
    test = binary_report([record.label for record in records], scores, predictor.threshold)

    by_presentation = {name: {"total": 0, "incorrect": 0} for name in ("real", "print", "screen", "replay")}
    errors = []
    manifest_dir = args.manifest.resolve().parent
    for record, score in zip(records, scores, strict=True):
        predicted = int(score > predictor.threshold)
        counts = by_presentation[record.presentation]
        counts["total"] += 1
        if predicted != record.label:
            counts["incorrect"] += 1
            errors.append({
                "path": record.path.relative_to(manifest_dir).as_posix(),
                "subject": record.subject,
                "presentation": record.presentation,
                "expected": "REAL" if record.label else "FAKE",
                "predicted": "REAL" if predicted else "FAKE",
                "score_real": score,
            })
    test["by_presentation"] = by_presentation
    evaluation = {
        "data": checkpoint["data"],
        "training": checkpoint["training"],
        "operating_point": checkpoint["operating_point"],
        "test": test,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evaluation, indent=2) + "\n", encoding="utf-8")
    errors_path = args.output.with_name(f"{args.output.stem}_errors.csv")
    with errors_path.open("w", encoding="utf-8", newline="") as handle:
        fields = ["path", "subject", "presentation", "expected", "predicted", "score_real"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(errors)

    matrix = test["matrix"]
    print("Actual rows, predicted columns:     FAKE     REAL")
    print(f"FAKE                          {matrix['fake_as_fake']:>9} {matrix['fake_as_real']:>8}")
    print(f"REAL                          {matrix['real_as_fake']:>9} {matrix['real_as_real']:>8}")
    print(f"Fake acceptance: {test['fake_accept_rate']:.1%}")
    print(f"Live rejection:  {test['real_reject_rate']:.1%}")
    print(f"Metrics: {args.output}; private error list: {errors_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score held-out subjects using the fixed validation threshold.")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("runs/evaluation.json"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    try:
        evaluate(args)
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"Evaluation stopped: {error}") from error


if __name__ == "__main__":
    main()
