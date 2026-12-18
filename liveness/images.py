import cv2
import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .model import IMAGE_SIZE, image_transform


class FaceDataset(Dataset):
    def __init__(self, records: list, training: bool = False, robust_augment: bool = False,
                 distance_augment: bool = False):
        self.records = records
        self.transform = image_transform(training)
        if training and robust_augment:
            self.transform = transforms.Compose([
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
                transforms.RandomApply([
                    transforms.RandomAffine(10, translate=(0.035, 0.035), scale=(0.94, 1.06),
                                            interpolation=transforms.InterpolationMode.BILINEAR, fill=114),
                ], p=0.35),
                transforms.RandomApply([
                    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
                ], p=0.35),
                self.transform,
                transforms.RandomErasing(p=0.2, scale=(0.025, 0.10), ratio=(0.3, 2.5)),
            ])
        if training and distance_augment:
            self.transform = transforms.Compose([transforms.RandomApply([_random_distance], p=0.55), self.transform])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        try:
            with Image.open(record.path) as image:
                tensor = self.transform(image.convert("RGB"))
        except OSError as error:
            raise ValueError(f"Unable to read image {record.path}: {error}") from error
        return tensor, float(record.label)


def resize_details(image: Image.Image, pixels: int) -> Image.Image:
    """Reduce available visual detail while retaining the original crop field of view."""
    width, height = image.size
    scale = min(1.0, pixels / max(width, height))
    if scale == 1.0:
        return image
    smaller = cv2.resize(np.asarray(image), (max(1, round(width * scale)), max(1, round(height * scale))),
                         interpolation=cv2.INTER_AREA)
    return Image.fromarray(smaller)


def _random_distance(image: Image.Image) -> Image.Image:
    return resize_details(image, torch.randint(28, 113, ()).item())


@torch.inference_mode()
def score_images(model, loader, device: torch.device) -> tuple[list[float], float]:
    model.eval()
    scores = []
    total_loss = torch.zeros(2, dtype=torch.float64, device=device)
    totals = torch.zeros(2, dtype=torch.int64, device=device)
    for images, targets in loader:
        targets = targets.to(device=device, dtype=torch.float32, non_blocking=True)
        logits = model(images.to(device, non_blocking=True)).flatten()
        losses = functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        scores.extend(logits.sigmoid().cpu().tolist())
        for label in (0, 1):
            is_label = targets == label
            total_loss[label] += losses[is_label].sum()
            totals[label] += is_label.sum()
    if (totals == 0).any():
        raise ValueError("Scoring requires both FAKE and REAL examples.")
    return scores, (total_loss / totals).mean().item()
