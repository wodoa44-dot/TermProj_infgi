"""Run the pretrained HAWP model independently of CubiCasa, without downloads.

This produces generic drawing lines, not semantic walls, rooms or doors.
The fixed-width raster is exported only as an explicitly labeled metric proxy.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from PIL import Image, ImageOps

from .hawp_model import predict_lines
from .topology_decoder import decode_hawp_only


def analyze_hawp_only(image_path, *, score_threshold=0.05, device="cpu"):
    """Execute only HAWP; no CubiCasa checkpoint, labels or forward is required."""
    if device == "cpu":
        import torch
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    with Image.open(image_path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    width, height = image.size
    ratio = min(1.0, 768 / max(width, height))
    work_size = {"width": max(64, round(width * ratio)), "height": max(64, round(height * ratio))}
    prediction = predict_lines(image, device=device)
    decoded = decode_hawp_only(prediction["lines"], {"width": width, "height": height},
                               work_size, score_threshold=score_threshold)
    return {"model": {key: value for key, value in prediction.items() if key != "lines"},
            "imageSize": {"width": width, "height": height}, "graph": decoded["graph"],
            "originalImageLines": [line for line in prediction["lines"] if line["score"] >= score_threshold],
            "scope": "Actual HAWP-only inference. Graph coordinates are work pixels; originalImageLines are original pixels. No CubiCasa, wall classification, room prediction, openings or physical scale."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--score-threshold", type=float, choices=(0.05, 0.5, 0.9), default=0.05)
    arguments = parser.parse_args()
    if arguments.output.exists():
        raise ValueError("Preserve existing results; choose another output")
    result = analyze_hawp_only(arguments.image, score_threshold=arguments.score_threshold)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"output": str(arguments.output), "retainedLines": len(result["originalImageLines"]),
                      "model": "HAWPv3 only", "inferenceSeconds": result["model"]["inferenceSeconds"]}))
