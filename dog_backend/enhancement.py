"""Optional public pretrained dog detector and visual-embedding comparison.

No network requests happen at import or inference time. The detector recognizes
COCO dogs, not dog faces or identities. MobileNet is a general ImageNet encoder.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .encoder import open_rgb

WEIGHTS = Path(__file__).resolve().parent / ".cache" / "weights"
MOBILE_PATH = WEIGHTS / "mobilenet_v3_large-5c1a4163.pth"
DETECTOR_PATH = WEIGHTS / "ssdlite320_mobilenet_v3_large_coco-a79551df.pth"


class MobileNetV3Encoder:
    name = "torchvision MobileNetV3 Large / ImageNet-1K V2"
    dimensions = 960

    def __init__(self, weights_path=MOBILE_PATH):
        if not Path(weights_path).is_file():
            raise FileNotFoundError("Run python -m dog_backend.compare --download first")
        import torch
        from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

        torch.set_num_threads(4)
        self.torch = torch
        self.transform = MobileNet_V3_Large_Weights.IMAGENET1K_V2.transforms()
        self.model = mobilenet_v3_large(weights=None)
        self.model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        self.model.classifier = torch.nn.Identity()
        self.model.eval()

    def encode(self, images, batch_size=24):
        images = list(images)
        if not images:
            return np.empty((0, self.dimensions), dtype=np.float32)
        vectors = []
        for start in range(0, len(images), batch_size):
            batch = self.torch.stack([self.transform(open_rgb(x)) for x in images[start:start+batch_size]])
            with self.torch.inference_mode():
                features = self.torch.nn.functional.normalize(self.model(batch), p=2, dim=1)
            vectors.append(features.cpu().numpy().astype(np.float32))
        return np.concatenate(vectors)


class DogDetector:
    """Detect complete dogs using the COCO class index from the weight metadata."""
    def __init__(self, weights_path=DETECTOR_PATH):
        if not Path(weights_path).is_file():
            raise FileNotFoundError("Optional dog detector is missing. Run python -m dog_backend.compare --download")
        import torch
        from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights, ssdlite320_mobilenet_v3_large

        torch.set_num_threads(4)
        self.torch = torch
        metadata = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
        self.dog_label = metadata.meta["categories"].index("dog")
        self.transform = metadata.transforms()
        self.model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
        self.model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        self.model.eval()

    def detect(self, image, threshold=0.35):
        if not 0 <= threshold <= 1:
            raise ValueError("Detection threshold must be between zero and one")
        rgb = open_rgb(image)
        with self.torch.inference_mode():
            prediction = self.model([self.transform(rgb)])[0]
        boxes = []
        for box, score, label in zip(prediction["boxes"], prediction["scores"], prediction["labels"]):
            if int(label) != self.dog_label or float(score) < threshold:
                continue
            x1, y1, x2, y2 = box.cpu().tolist()
            dx, dy = (x2-x1)*0.08, (y2-y1)*0.08
            bounds = [max(0, int(x1-dx)), max(0, int(y1-dy)), min(rgb.width, int(x2+dx+1)), min(rgb.height, int(y2+dy+1))]
            if bounds[2] > bounds[0] and bounds[3] > bounds[1]:
                boxes.append({"box": bounds, "score": round(float(score), 6), "label": "dog"})
        return boxes

    def crop(self, image, threshold=0.35):
        rgb = open_rgb(image)
        boxes = self.detect(rgb, threshold)
        return (rgb.crop(boxes[0]["box"]) if boxes else None), boxes
