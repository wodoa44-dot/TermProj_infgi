"""Record actual HAWPv3 neural module shapes on an existing real floorplan."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from floorplan_backend.hawp_model import load_hawp, predict_lines, UPSTREAM_COMMIT


def shapes(value):
    if isinstance(value, torch.Tensor):
        return list(value.shape)
    if isinstance(value, (list, tuple)):
        return [shapes(item) for item in value]
    return type(value).__name__


def inspect(image_path, output):
    torch.set_num_threads(4)
    model = load_hawp("cpu")
    observations = []
    hooks = []
    for name in ("backbone", "fc1", "fc3", "fc4", "fc2", "fc2_head"):
        module = model.get_submodule(name)
        hooks.append(module.register_forward_hook(
            lambda _module, inputs, result, label=name: observations.append(
                {"module": label, "input": shapes(inputs), "output": shapes(result)})))
    try:
        with Image.open(image_path) as image:
            size = list(image.size)
            result = predict_lines(image)
    finally:
        for hook in hooks:
            hook.remove()
    record = {"observedAtUtc": datetime.now(timezone.utc).isoformat(),
              "image": image_path.relative_to(ROOT).as_posix(),
              "imageSha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
              "originalImageSize": size, "upstreamCommit": UPSTREAM_COMMIT,
              "model": {key: value for key, value in result.items() if key != "lines"},
              "retainedLineCount": len(result["lines"]), "modules": observations,
              "scope": "Actual model analysis; separate from comparative ground-truth evaluation."}
    output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=ROOT / "dist/data/floorplan/cubicasa_01.png")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/structure_improvement/hawp_inspection.json")
    args = parser.parse_args()
    inspect(args.image.resolve(), args.output.resolve())
