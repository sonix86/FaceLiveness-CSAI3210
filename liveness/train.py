import argparse
import hashlib
import math
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import read_manifest, summarize
from .images import FaceDataset, score_images
from .metrics import binary_report, choose_threshold
from .model import BACKBONE, CHECKPOINT_VERSION, IMAGE_SIZE, WEIGHTS, build_model, select_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train passive face liveness with ImageNet transfer learning.")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--output", type=Path, default=Path("runs/best.pt"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=3210)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--head-epochs", type=int, default=5)
    parser.add_argument("--finetune-epochs", type=int, default=5)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--finetune-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-max-fake-accept-rate", type=float, default=0.05)
    parser.add_argument("--robust-augment", action="store_true",
                        help="Augment training crops with mild affine, lighting and occlusion variations.")
    parser.add_argument("--distance-augment", action="store_true",
                        help="Train with downsampled crops to simulate lower face detail at distance.")
    args = parser.parse_args()
    if args.batch_size < 1 or args.head_epochs < 1 or args.finetune_epochs < 0:
        parser.error("Use a positive batch size and head epoch count, and a nonnegative fine-tuning epoch count.")
    if not all(math.isfinite(lr) and lr > 0 for lr in (args.head_lr, args.finetune_lr)):
        parser.error("Learning rates must be finite and positive.")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("Weight decay must be finite and nonnegative.")
    if not 0 <= args.val_max_fake_accept_rate <= 1:
        parser.error("Maximum validation fake acceptance rate must be between 0 and 1.")
    if not 0 <= args.seed < 2**32:
        parser.error("Seed must be in [0, 2**32).")
    return args


def fit_stage(model, loader, val_loader, criterion, device, epochs, learning_rate, weight_decay, stage, best):
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    for epoch in range(1, epochs + 1):
        model.train()
        # Keep pretrained running statistics stable even during late-block fine-tuning.
        for module in model.features.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

        loss_sum = torch.zeros((), device=device)
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device=device, dtype=torch.float32, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images).flatten(), targets)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(images)

        _, val_loss = score_images(model, val_loader, device)
        train_loss = loss_sum.item() / len(loader.dataset)
        print(f"{stage} {epoch:2d}/{epochs}: train BCE={train_loss:.4f}, balanced val BCE={val_loss:.4f}", flush=True)
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise ValueError("Training loss became non-finite. Check the learning rates and inputs.")
        if best is None or val_loss < best["loss"]:
            best = {
                "loss": val_loss,
                "stage": stage,
                "epoch": epoch,
                "state": {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()},
            }
    return best


def save_checkpoint(checkpoint: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        torch.save(checkpoint, temp_path)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def train(args: argparse.Namespace) -> None:
    manifest_signature = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    records = read_manifest(args.manifest)
    train_records = [record for record in records if record.split == "train"]
    val_records = [record for record in records if record.split == "val"]
    data = summarize(records)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = select_device(args.device)
    pin_memory = device.type == "cuda"
    print(f"Training on {device} with {len(train_records)} train and {len(val_records)} validation crops.", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    train_loader = DataLoader(FaceDataset(train_records, training=True, robust_augment=args.robust_augment,
                                         distance_augment=args.distance_augment),
                              batch_size=args.batch_size,
                              shuffle=True, pin_memory=pin_memory)
    val_loader = DataLoader(FaceDataset(val_records), batch_size=args.batch_size, pin_memory=pin_memory)
    fake_count = sum(record.label == 0 for record in train_records)
    real_count = len(train_records) - fake_count
    positive_weight = fake_count / real_count
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight, device=device))

    model = build_model(pretrained=True).to(device)
    model.features.requires_grad_(False)
    best = fit_stage(model, train_loader, val_loader, criterion, device, args.head_epochs,
                     args.head_lr, args.weight_decay, "head", None)

    if args.finetune_epochs:
        model.load_state_dict(best["state"])
        model.features[-2:].requires_grad_(True)
        best = fit_stage(model, train_loader, val_loader, criterion, device, args.finetune_epochs,
                         args.finetune_lr, args.weight_decay, "fine-tuning", best)

    model.load_state_dict(best["state"])
    val_scores, _ = score_images(model, val_loader, device)
    val_labels = [record.label for record in val_records]
    threshold = choose_threshold(val_labels, val_scores, args.val_max_fake_accept_rate)
    validation = binary_report(val_labels, val_scores, threshold)
    frozen = "Head stage: all feature modules. BatchNorm running statistics stay fixed."
    trainable = "Head stage: classifier, including the new one-logit output."
    if args.finetune_epochs:
        frozen += " Fine-tuning: all but the last two feature modules."
        trainable += " Fine-tuning: classifier and last two feature modules."
    training = {
        "backbone": BACKBONE,
        "pretrained_weights": WEIGHTS.name,
        "frozen": frozen,
        "trainable": trainable,
        "image_size": IMAGE_SIZE,
        "batch_size": args.batch_size,
        "head_epochs": args.head_epochs,
        "finetune_epochs": args.finetune_epochs,
        "head_lr": args.head_lr,
        "finetune_lr": args.finetune_lr,
        "seed": args.seed,
        "weight_decay": args.weight_decay,
        "positive_weight": positive_weight,
        "robust_augment": args.robust_augment,
        "distance_augment": args.distance_augment,
        "selected_stage": best["stage"],
        "selected_epoch": best["epoch"],
        "selected_val_loss": best["loss"],
    }
    operating_point = {
        "threshold": threshold,
        "val_max_fake_accept_rate": args.val_max_fake_accept_rate,
        "validation": validation,
    }
    if hashlib.sha256(args.manifest.read_bytes()).hexdigest() != manifest_signature:
        raise ValueError("The manifest changed during training. Run training again with the finalized manifest.")
    save_checkpoint({
        "version": CHECKPOINT_VERSION,
        "model_state": best["state"],
        "threshold": threshold,
        "manifest_sha256": manifest_signature,
        "data": data,
        "training": training,
        "operating_point": operating_point,
    }, args.output)
    print(f"Saved {args.output} using {best['stage']} epoch {best['epoch']}.")
    print(f"Validation threshold {threshold:.6g}: fake acceptance {validation['fake_accept_rate']:.1%}, "
          f"live rejection {validation['real_reject_rate']:.1%}.")
    if validation["matrix"]["real_as_real"] == 0:
        print("No live validation crop passed the chosen threshold. Review training/validation data before the demo.")


def main() -> None:
    args = parse_args()
    try:
        train(args)
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"Training stopped: {error}") from error


if __name__ == "__main__":
    main()
