from collections.abc import Sequence
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


BACKBONE = "MobileNetV3 Small"
WEIGHTS = MobileNet_V3_Small_Weights.IMAGENET1K_V1
IMAGE_SIZE = 224
CHECKPOINT_VERSION = 1
INFERENCE_BATCH_SIZE = 16
DISTANCE_CROP_EDGE = 112


def select_device(device: str) -> torch.device:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment. Use --device cpu or install CUDA-enabled PyTorch.")
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    return torch.device(device)


def build_model(pretrained: bool) -> nn.Module:
    model = mobilenet_v3_small(weights=WEIGHTS if pretrained else None)
    last_layer = model.classifier[-1]
    model.classifier[-1] = nn.Linear(last_layer.in_features, 1)
    return model


def image_transform(training: bool = False) -> transforms.Compose:
    steps = []
    if training:
        steps.append(transforms.RandomHorizontalFlip())
    steps.extend([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    return transforms.Compose(steps)


class LivenessPredictor:
    def __init__(self, checkpoint: str | Path, device: str = "auto"):
        self.device = select_device(device)
        self.metadata = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if self.metadata.get("version") != CHECKPOINT_VERSION:
            raise ValueError("Unsupported checkpoint. Train a model with this project's train command.")
        self.threshold = float(self.metadata["threshold"])
        if not 0 <= self.threshold <= 1:
            raise ValueError("Invalid decision threshold in the checkpoint.")
        self.model = build_model(pretrained=False)
        self.model.load_state_dict(self.metadata["model_state"])
        self.model.to(self.device).eval()
        self.transform = image_transform()

    def predict_real(self, image_rgb: Image.Image) -> float:
        return self.predict_real_batch([image_rgb])[0]

    @torch.inference_mode()
    def predict_real_batch(self, images_rgb: Sequence[Image.Image]) -> list[float]:
        """Score images in input order while bounding memory for large groups."""
        scores = []
        for offset in range(0, len(images_rgb), INFERENCE_BATCH_SIZE):
            images = images_rgb[offset:offset + INFERENCE_BATCH_SIZE]
            tensors = [self.transform(image.convert("RGB")) for image in images]
            batch = torch.stack(tensors).to(self.device)
            scores.extend(self.model(batch).flatten().sigmoid().cpu().tolist())
        return scores


def predict_live_crops(images: list[Image.Image], standard: LivenessPredictor,
                       distant: LivenessPredictor | None) -> list[float]:
    if distant is None:
        return standard.predict_real_batch(images)

    near, far = [], []
    for index, image in enumerate(images):
        (far if max(image.size) <= DISTANCE_CROP_EDGE else near).append(index)
    result = [0.0] * len(images)
    for index, score in zip(near, standard.predict_real_batch([images[i] for i in near]), strict=True):
        result[index] = score
    offset = standard.threshold - distant.threshold
    for index, score in zip(far, distant.predict_real_batch([images[i] for i in far]), strict=True):
        # Put both model-specific decision boundaries on the same score scale for tracking.
        result[index] = min(1.0, max(0.0, score + offset)) if 0 <= score <= 1 else score
    return result
