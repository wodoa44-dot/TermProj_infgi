"""Run the original pretrained CubiCasa5K network on a floorplan image.

The 44-channel architecture and checkpoint are unchanged. This wrapper adds
CPU execution, bounded input resolution, semantic mask decoding, and polygon
export. Polygon coordinates always refer to the supplied image in pixels.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as functional

ROOT = Path(__file__).resolve().parent
VENDOR_ROOT = ROOT / "vendor" / "CubiCasa5k"
WEIGHTS_PATH = ROOT / "weights" / "model_best_val_loss_var.pkl"
ROOM_NAMES = ["Background", "Outdoor", "Wall", "Kitchen", "Living room",
              "Bedroom", "Bathroom", "Hallway", "Railing", "Storage",
              "Garage", "Other room"]
ICON_NAMES = ["Empty", "Window", "Door", "Closet", "Electrical appliance",
              "Toilet", "Sink", "Sauna bench", "Fireplace", "Bathtub", "Chimney"]


@lru_cache(maxsize=2)
def load_model(weights_path: str = str(WEIGHTS_PATH), device: str = "cpu"):
    """Load the authors' complete state dictionary into their architecture."""
    if not Path(weights_path).is_file():
        raise FileNotFoundError("Run floorplan_backend/download_assets.py first")
    if str(VENDOR_ROOT) not in sys.path:
        sys.path.insert(0, str(VENDOR_ROOT))
    from floortrans.models.hg_furukawa_original import hg_furukawa_original

    # The final checkpoint replaces every weight; the unrelated pose-estimation
    # initialization used during original training is deliberately unnecessary.
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    model = hg_furukawa_original(n_classes=44)
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device).eval()
    return model


def predict_masks(image_path, max_side=768, device="cpu"):
    """Return room and icon masks at original image resolution, with timing."""
    if max_side < 128 or max_side > 2048:
        raise ValueError("max_side must be between 128 and 2048 pixels")
    image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    width, height = image.size
    ratio = min(1.0, float(max_side) / max(width, height))
    resized_width = max(64, int(round(width * ratio)))
    resized_height = max(64, int(round(height * ratio)))
    resized = image.resize((resized_width, resized_height), Image.Resampling.BILINEAR)

    # Match upstream RGB normalization: float image values in [-1, 1].
    pixels = np.array(resized, dtype=np.float32)
    tensor = torch.from_numpy(pixels.transpose(2, 0, 1).copy()).unsqueeze(0)
    tensor = (2.0 * tensor / 255.0 - 1.0).to(device)
    load_started = time.perf_counter()
    model = load_model(device=device)
    load_seconds = time.perf_counter() - load_started
    inference_started = time.perf_counter()
    with torch.inference_mode():
        prediction = model(tensor)
        # The first 21 channels are junction heatmaps; remaining channels are
        # room and icon logits. Resize logits before taking their class argmax.
        room_logits = functional.interpolate(prediction[:, 21:33], size=(height, width),
                                             mode="bilinear", align_corners=False)
        icon_logits = functional.interpolate(prediction[:, 33:44], size=(height, width),
                                             mode="bilinear", align_corners=False)
        room_probability = room_logits.softmax(dim=1)
        icon_probability = icon_logits.softmax(dim=1)
        room_confidence, room_mask = room_probability.max(dim=1)
        icon_confidence, icon_mask = icon_probability.max(dim=1)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    seconds = time.perf_counter() - inference_started
    metadata = {
        "device": device,
        "torchVersion": torch.__version__,
        "threads": torch.get_num_threads(),
        "inputSize": {"width": resized_width, "height": resized_height},
        "outputSize": {"width": width, "height": height},
        "modelLoadSeconds": round(load_seconds, 3),
        "inferenceSeconds": round(seconds, 3),
        "testTimeAugmentation": False,
    }
    return {
        "image": image,
        "room_mask": room_mask[0].cpu().numpy().astype(np.uint8),
        "icon_mask": icon_mask[0].cpu().numpy().astype(np.uint8),
        "room_confidence": room_confidence[0].cpu().numpy(),
        "icon_confidence": icon_confidence[0].cpu().numpy(),
        "inference": metadata,
    }


def polygons_from_mask(mask, class_id, label, confidence=None, minimum_area=40):
    """Vectorize connected semantic regions while retaining interior holes."""
    binary = np.uint8(mask == class_id)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    regions = []
    for index, contour in enumerate(contours):
        if hierarchy[0][index][3] != -1:
            continue
        area = float(cv2.contourArea(contour))
        if area < minimum_area:
            continue
        epsilon = max(0.75, 0.002 * cv2.arcLength(contour, True))
        simplified = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        if len(simplified) < 3:
            continue
        holes = []
        child = hierarchy[0][index][2]
        while child != -1:
            hole = cv2.approxPolyDP(contours[child], epsilon, True).reshape(-1, 2)
            if len(hole) >= 3:
                holes.append(hole.tolist())
            child = hierarchy[0][child][0]
        region = {"name": label, "classId": int(class_id),
                  "polygon": simplified.tolist(), "holes": holes,
                  "areaPixels": round(area, 1)}
        if confidence is not None:
            region_mask = np.zeros(mask.shape, np.uint8)
            cv2.drawContours(region_mask, contours, index, 1, -1)
            selected = (region_mask > 0) & (mask == class_id)
            if selected.any():
                region["meanModelProbability"] = round(float(confidence[selected].mean()), 4)
        regions.append(region)
    return sorted(regions, key=lambda region: region["areaPixels"], reverse=True)


def build_sample(result, sample_id="uploaded", image_url=None, name=None):
    """Create the frontend/API contract without inferring physical scale."""
    width, height = result["image"].size
    rooms, walls, doors, windows, fixtures = [], [], [], [], []
    for class_id in (3, 4, 5, 6, 7, 9, 10, 11):
        regions = polygons_from_mask(result["room_mask"], class_id, ROOM_NAMES[class_id],
                                     result["room_confidence"], max(80, width * height * 0.0005))
        rooms.extend(regions)
    for index, room in enumerate(rooms):
        room["id"] = f"room-{index + 1}"
    for class_id in (2, 8):
        walls.extend(polygons_from_mask(result["room_mask"], class_id, ROOM_NAMES[class_id],
                                        result["room_confidence"], 25))
    for class_id, destination in ((1, windows), (2, doors)):
        destination.extend(polygons_from_mask(result["icon_mask"], class_id, ICON_NAMES[class_id],
                                              result["icon_confidence"], 12))
    for class_id in range(3, 11):
        fixtures.extend(polygons_from_mask(result["icon_mask"], class_id, ICON_NAMES[class_id],
                                           result["icon_confidence"], 20))
    return {
        "id": sample_id,
        "name": name or "Uploaded floorplan",
        "image": image_url,
        "imageSize": {"width": width, "height": height},
        "rooms": rooms, "walls": walls, "doors": doors,
        "windows": windows, "fixtures": fixtures,
        "coordinateSystem": "image pixels; origin at top-left",
        "scaleStatus": "User calibration required",
        "geometrySource": "Original CubiCasa5K pretrained semantic predictions",
        "inference": result["inference"],
    }


def model_metadata(status="live"):
    """Expose model provenance for the UI and API response."""
    return {
        "name": "CubiCasa5K pretrained hourglass",
        "architecture": "hg_furukawa_original",
        "status": status,
        "source": "https://github.com/CubiCasa/CubiCasa5k",
        "checkpoint": "model_best_val_loss_var.pkl",
        "outputChannels": {"junctionHeatmaps": 21, "rooms": 12, "icons": 11},
        "note": "Semantic polygons are model predictions. Calibrate scale before measuring furniture.",
    }


def analyze_floorplan(image_path, max_side=768, device="cpu", sample_id="uploaded", image_url=None):
    """Public backend entry point for one uploaded floorplan."""
    result = predict_masks(image_path, max_side=max_side, device=device)
    return {"model": model_metadata(),
            "sample": build_sample(result, sample_id=sample_id, image_url=image_url)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-side", type=int, default=768)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    output = analyze_floorplan(args.image, max_side=args.max_side, device=args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2))
    print(json.dumps(output["sample"]["inference"], indent=2))


if __name__ == "__main__":
    main()
