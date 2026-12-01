"""Official torchvision ResNet18 ImageNet-1K feature extraction on CPU.

This is a general visual baseline, not a dog identity model or a generative VLM.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / ".cache" / "weights" / "resnet18-f37072fd.pth"


def open_rgb(image: str | Path | Image.Image) -> Image.Image:
    if isinstance(image, Image.Image):
        return ImageOps.exif_transpose(image).convert("RGB")
    with Image.open(image) as source:
        if source.width * source.height > 30_000_000:
            raise ValueError("Image exceeds the 30-megapixel limit")
        return ImageOps.exif_transpose(source).convert("RGB")


def pixel_hash(image: Image.Image) -> str:
    """Hash decoded pixels so re-saved files cannot match themselves by filename."""
    rgb = open_rgb(image)
    h = hashlib.sha256()
    h.update(f"{rgb.width}x{rgb.height}:RGB:".encode())
    h.update(rgb.tobytes())
    return h.hexdigest()


class ResNet18Encoder:
    name = "torchvision ResNet18 · ImageNet-1K V1"
    revision = "IMAGENET1K_V1 / f37072fd"
    dimensions = 512

    def __init__(self, weights_path: str | Path = DEFAULT_WEIGHTS, threads: int = 4):
        self.weights_path = Path(weights_path)
        if not self.weights_path.is_file():
            raise FileNotFoundError("Pretrained weights missing. Run python -m dog_backend.download first.")
        import torch
        from torchvision.models import ResNet18_Weights, resnet18

        torch.set_num_threads(max(1, threads))
        self.torch = torch
        self.transform = ResNet18_Weights.IMAGENET1K_V1.transforms()
        model = resnet18(weights=None)
        model.load_state_dict(torch.load(self.weights_path, map_location="cpu", weights_only=True))
        model.fc = torch.nn.Identity()
        self.model = model.eval()

    def encode(self, images: Iterable[str | Path | Image.Image], batch_size: int = 24) -> np.ndarray:
        images = list(images)
        if not images:
            return np.empty((0, self.dimensions), dtype=np.float32)
        vectors = []
        for start in range(0, len(images), batch_size):
            batch = self.torch.stack([self.transform(open_rgb(image)) for image in images[start:start + batch_size]])
            with self.torch.inference_mode():
                features = self.model(batch)
                features = self.torch.nn.functional.normalize(features, p=2, dim=1)
            vectors.append(features.cpu().numpy().astype(np.float32))
        return np.concatenate(vectors)
