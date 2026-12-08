"""Native-resolution evidence and original SVG targets, kept separate."""
from __future__ import annotations
import argparse
import cv2
import numpy as np
from PIL import Image
import torch
from skimage.morphology import skeletonize

from ..gate_learning.data import ROOT, WORK, sha, read, gaussian_points
from ..gate_learning.cache import acquire, source_binding, unpack_evidence
from .source_data import STUDY, prepare

CACHE = WORK / "cache/adaptation_v2"


def ensure(sample, device="cuda"):
    """No label is loaded into the frozen feature cache."""
    path = CACHE / (sample["id"] + ".pt")
    binding = {"schemaVersion": 2, "imageSha256": sample["imageSha256"],
               "sources": source_binding()}
    if path.exists():
        result = torch.load(path, map_location="cpu", weights_only=True)
        if result.get("binding") != binding:
            raise ValueError("Stale native feature cache: " + sample["id"])
        return result
    if sha(WORK / sample["image"]) != sample["imageSha256"]:
        raise ValueError("Changed image bytes")
    result = acquire(WORK / sample["image"], device)
    result["binding"] = binding
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.save(result, path)
    return result


def targets(sample, cached, device="cuda", allow_test=False):
    if sample["partition"] == "test" and not allow_test:
        raise ValueError("Held-out labels cannot be used for training/selection")
    path = WORK / sample["labels"]
    if sha(path) != sample["labelsSha256"]:
        raise ValueError("Changed original labels")
    with np.load(path, allow_pickle=False) as values:
        rooms, icons, points = values["rooms"].copy(), values["icons"].copy(), values["points"].copy()
    points = [(int(channel), float(x), float(y)) for channel, x, y in points]
    height, width = cached["workSize"]
    wall = cv2.resize((rooms == 2).astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
    # Railing contributes to line geometry but remains a separate semantic class.
    line_occupancy = cv2.resize(np.isin(rooms, (2, 8)).astype(np.float32), (128, 128), interpolation=cv2.INTER_AREA)
    line = skeletonize(line_occupancy > .05).astype(np.float32)
    truth = {"wall": torch.from_numpy(wall)[None, None],
             "junction": torch.from_numpy(gaussian_points(points, (height, width), sample["imageSize"]))[None],
             "line": torch.from_numpy(line)[None, None],
             "shapeJunction": torch.from_numpy(gaussian_points(points, (128, 128), sample["imageSize"], channels=1))[None]}
    return {key: value.to(device) for key, value in truth.items()}, (rooms, icons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", choices=("train", "validation", "test", "development"), default="development")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    samples = [s for s in prepare()["samples"] if s["partition"] == args.partition
               or args.partition == "development" and s["partition"] in ("train", "validation")]
    for index, sample in enumerate(samples):
        cached = ensure(sample, args.device)
        print({"index": index + 1, "total": len(samples), "id": sample["id"],
               "workSize": cached["workSize"], "seconds": cached["seconds"]}, flush=True)


if __name__ == "__main__":
    main()
