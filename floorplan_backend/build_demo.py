"""Produce actual pretrained demo predictions and SVG-ground-truth metrics.

The first three official test-split images are used, without selecting samples
based on model performance. The reported values describe this small subset,
not the full CubiCasa5K benchmark. No fine-tuning is performed.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

try:
    from .inference import (ROOT, VENDOR_ROOT, ROOM_NAMES, ICON_NAMES,
                            predict_masks, build_sample, model_metadata)
except ImportError:
    from inference import (ROOT, VENDOR_ROOT, ROOM_NAMES, ICON_NAMES,
                           predict_masks, build_sample, model_metadata)


def confusion_matrix(ground_truth, predicted, classes):
    """Count true/predicted semantic class pairs for every image pixel."""
    valid = (ground_truth >= 0) & (ground_truth < classes)
    values = classes * ground_truth[valid].astype(np.int64) + predicted[valid]
    return np.bincount(values, minlength=classes * classes).reshape(classes, classes)


def segmentation_metrics(matrix, names):
    """Report pixel accuracy and mean IoU over classes present in either map."""
    intersection = np.diag(matrix).astype(float)
    union = matrix.sum(axis=0) + matrix.sum(axis=1) - intersection
    present = union > 0
    ious = np.divide(intersection, union, out=np.zeros_like(intersection), where=present)
    non_background = present.copy()
    non_background[0] = False
    return {
        "pixelAccuracy": round(float(intersection.sum() / max(1, matrix.sum())), 6),
        "meanIoU": round(float(ious[present].mean()), 6) if present.any() else None,
        "meanIoUExcludingBackground": round(float(ious[non_background].mean()), 6)
        if non_background.any() else None,
        "classesInMean": int(present.sum()),
        "classIoU": {name: (round(float(ious[index]), 6) if present[index] else None)
                     for index, name in enumerate(names)},
        "confusionMatrix": matrix.tolist(),
    }


def save_overlay(image, sample, path):
    """Render predicted room/door regions for inspection, not as ground truth."""
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    drawing = ImageDraw.Draw(overlay)
    palette = [(27, 158, 119), (55, 126, 184), (152, 78, 163),
               (255, 127, 0), (166, 86, 40), (230, 171, 2)]
    for index, room in enumerate(sample["rooms"]):
        points = [tuple(point) for point in room["polygon"]]
        color = palette[index % len(palette)]
        drawing.polygon(points, fill=(*color, 65), outline=(*color, 220), width=2)
        for hole in room.get("holes", []):
            drawing.polygon([tuple(point) for point in hole], fill=(0, 0, 0, 0))
    for door in sample["doors"]:
        drawing.polygon([tuple(point) for point in door["polygon"]],
                        fill=(240, 70, 70, 180), outline=(180, 30, 30, 255), width=2)
    Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB").save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-side", type=int, default=768)
    parser.add_argument("--asset-base", default="/data/floorplan")
    parser.add_argument("--count", type=int, default=3)
    args = parser.parse_args()
    provenance = json.loads((ROOT / "provenance.json").read_text())
    output = ROOT / "artifacts"
    output.mkdir(exist_ok=True)
    samples = []
    evaluations = []
    room_total = np.zeros((12, 12), dtype=np.int64)
    icon_total = np.zeros((11, 11), dtype=np.int64)
    if str(VENDOR_ROOT) not in sys.path:
        sys.path.insert(0, str(VENDOR_ROOT))
    from floortrans.loaders.house import House

    for record in provenance["dataset"]["samples"][:args.count]:
        sample_id = record["id"]
        folder = ROOT / "samples" / sample_id
        input_image = folder / "F1_scaled.png"
        print(f"Running official checkpoint on {sample_id}", flush=True)
        result = predict_masks(input_image, max_side=args.max_side)
        sample = build_sample(result, sample_id=sample_id,
                              image_url=f"{args.asset_base}/{sample_id}.png",
                              name=f"CubiCasa test floorplan {sample_id[-2:]}")
        sample["provenance"] = {"dataset": "CubiCasa5K", "split": "test",
                                "officialFolder": record["official_folder"],
                                "source": "https://zenodo.org/records/2613548"}

        # Official SVG coordinates match F1_scaled.png; rasterize using the
        # authors' original parser and compare with full-resolution predictions.
        width, height = result["image"].size
        truth = House(str(folder / "model.svg"), height, width).get_segmentation_tensor()
        room_matrix = confusion_matrix(truth[0], result["room_mask"], 12)
        icon_matrix = confusion_matrix(truth[1], result["icon_mask"], 11)
        room_total += room_matrix
        icon_total += icon_matrix
        metrics = {"id": sample_id, "officialFolder": record["official_folder"],
                   "rooms": segmentation_metrics(room_matrix, ROOM_NAMES),
                   "icons": segmentation_metrics(icon_matrix, ICON_NAMES),
                   "runtime": result["inference"]}
        sample["evaluation"] = {"roomMeanIoU": metrics["rooms"]["meanIoU"],
                                "iconMeanIoU": metrics["icons"]["meanIoU"],
                                "reference": "Official SVG annotation"}
        sample["masks"] = {"rooms": f"{args.asset_base}/{sample_id}_rooms.png",
                            "icons": f"{args.asset_base}/{sample_id}_icons.png"}
        samples.append(sample)
        evaluations.append(metrics)

        # Keep visualizations, raw class-index PNGs, and the exact source image
        # separately so the UI cannot mistake annotations for predictions.
        shutil.copyfile(input_image, output / f"{sample_id}.png")
        Image.fromarray(result["room_mask"]).save(output / f"{sample_id}_rooms.png")
        Image.fromarray(result["icon_mask"]).save(output / f"{sample_id}_icons.png")
        Image.fromarray(truth[0].astype(np.uint8)).save(output / f"{sample_id}_gt_rooms.png")
        Image.fromarray(truth[1].astype(np.uint8)).save(output / f"{sample_id}_gt_icons.png")
        save_overlay(result["image"], sample, output / f"{sample_id}_overlay.png")
        (output / f"{sample_id}.json").write_text(json.dumps(sample, indent=2))
        print(json.dumps({"sample": sample_id, "roomMeanIoU": metrics["rooms"]["meanIoU"],
                          "iconMeanIoU": metrics["icons"]["meanIoU"],
                          "rooms": len(sample["rooms"]), "doors": len(sample["doors"]),
                          "inferenceSeconds": result["inference"]["inferenceSeconds"]}), flush=True)

    model = model_metadata(status="precomputed")
    model["upstreamCommit"] = provenance["upstream_commit"]
    model["checkpointSha256"] = provenance["checkpoint"]["sha256"]
    report = {"generatedAtUtc": datetime.now(timezone.utc).isoformat(),
              "scope": f"First {len(samples)} entries of the official 400-image test split",
              "limitations": "Small fixed demonstration subset; not a full benchmark. No rotation ensemble. Input longest side bounded for CPU execution.",
              "maxInputSide": args.max_side,
              "machine": {"system": platform.system(), "processor": platform.processor()},
              "model": model,
              "aggregate": {"rooms": segmentation_metrics(room_total, ROOM_NAMES),
                            "icons": segmentation_metrics(icon_total, ICON_NAMES)},
              "samples": evaluations}
    (output / "floorplan.json").write_text(json.dumps({"model": model, "samples": samples}, indent=2))
    (output / "evaluation.json").write_text(json.dumps(report, indent=2))
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2))
    print(f"Saved {output / 'floorplan.json'}", flush=True)


if __name__ == "__main__":
    main()
