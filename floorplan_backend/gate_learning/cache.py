"""Cache real frozen backbone features and exact baseline evidence.

All neural preprocessing is delegated to the preserved official inference path.
Targets are loaded separately: test caches never contain training targets.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import json
from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .data import ROOT, WORK, STUDY, sha, read, write, prepare, geometry_targets, gaussian_points
from .model import NativeHeads, logit
from ..structure_evidence import evidence_sources, canonical_sha
from ..inference import load_model, build_sample
from ..hawp_model import load_hawp, predict_lines
from ..rotation_wall import compute_rotation_evidence, decode_rotation
from ..recognition_service import validated_profile
from ..geometry_cleanup import cleanup_sample
from ..evaluate_centerline import decode

CACHE = WORK / "cache/gate_features_v1"


def model(device="cuda"):
    return load_model(device=device), load_hawp(device)


def source_binding():
    files = ["floorplan_backend/gate_learning/cache.py", "floorplan_backend/gate_learning/model.py"]
    return {**evidence_sources(), **{name: canonical_sha(ROOT / name) for name in files}}


def final_decode(evidence, image):
    profile = read(ROOT / "floorplan_backend/final_profile.json")
    return decode(evidence, image, "graph_guarded", profile["decoderProfile"])


def pack_evidence(evidence):
    arrays = {key: torch.from_numpy(np.ascontiguousarray(evidence[key])).clone()
              for key in ("room_mask", "icon_mask", "heatmaps")}
    record = {key: value for key, value in evidence.items() if key not in arrays}
    return {"arrays": arrays, "json": json.dumps(record)}


def unpack_evidence(packed):
    return {**json.loads(packed["json"]),
            **{key: value.numpy().copy() for key, value in packed["arrays"].items()}}


def acquire(image_path, device="cuda"):
    """Capture four semantic features and the final HAWP stack in shared forwards."""
    cubi, hawp = model(device)
    features, heatmaps, shape_features = [], [], []
    hooks = [
        cubi.relu3.register_forward_hook(lambda m, i, o: features.append(o.detach().cpu())),
        hawp.backbone.fc[-1].register_forward_hook(lambda m, i, o: shape_features.append(o.detach().cpu())),
    ]
    def first_output(module, inputs, output):
        if not heatmaps:
            heatmaps.append(output[:, :21].detach().cpu())
    hooks.append(cubi.register_forward_hook(first_output))
    started = time.perf_counter()
    try:
        raw = compute_rotation_evidence(image_path, max_side=768, device=device)
        profile, note = validated_profile()
        if profile is None:
            raise ValueError(note)
        prediction = decode_rotation(raw, wall_alpha=profile["profile"]["wall_alpha"],
                                     door_bias=profile["profile"]["door_bias"])
        lines = predict_lines(prediction["image"], device=device)
    finally:
        for hook in hooks:
            hook.remove()
    if len(features) != 4 or len(shape_features) != 1 or len(heatmaps) != 1:
        raise ValueError("Unexpected shared-forward count")
    # Clone outside inference_mode: saved tensors must support autograd in new heads.
    features = [item.clone() for item in features]
    shape_features = shape_features[0].clone()
    heatmap_tensor = heatmaps[0].clone()
    size = prediction["inference"]["inputSize"]
    work = (size["height"], size["width"])
    heatmap_array = F.interpolate(heatmap_tensor, work, mode="bilinear", align_corners=False)[0].numpy()
    baseline, _ = cleanup_sample(build_sample(prediction, sample_id="gate-input"))
    evidence = {
        "room_mask": prediction["room_mask"], "icon_mask": prediction["icon_mask"],
        "heatmaps": heatmap_array, "baselinePlan": baseline, "hawp": lines,
        "metadata": {"imageSha256": sha(image_path), "sourceSha256": evidence_sources(),
                     "workSize": size, "semanticProfile": deepcopy(profile["profile"]),
                     "checkpointSha256": raw["binding"]["checkpointSha256"],
                     "sharedForwardCount": 4, "additionalCubiCasaForwards": 0},
    }
    score = raw["wall_ensemble_probability"]
    other = (1 - score) / raw["wall_other_exp_sum"]
    margin = np.log(np.maximum(score, 1e-7)) - np.log(np.maximum(other, 1e-7))
    margin = cv2.resize(margin, (work[1], work[0]), interpolation=cv2.INTER_NEAREST_EXACT)
    old = cv2.resize(prediction["room_mask"], (work[1], work[0]),
                     interpolation=cv2.INTER_NEAREST_EXACT) == 2
    # Preserve the original argmax tie convention exactly at the anchor.
    inconsistent = (margin > 0) != old
    margin[inconsistent] = np.where(old[inconsistent], 1e-6, -1e-6)
    gray = cv2.cvtColor(np.array(prediction["image"]), cv2.COLOR_RGB2GRAY)
    ink = cv2.resize((255 - gray).astype(np.float32) / 255, (work[1], work[0]))
    cache = {
        "workSize": work, "cubiFeatures": features, "hawpFeatures": shape_features,
        "baseWallMargin": torch.from_numpy(margin.copy())[None, None],
        "baseJunctionLogits": logit(heatmap_tensor[:, :13] if heatmap_tensor.shape[-2:] == work else
                                   F.interpolate(heatmap_tensor[:, :13], work, mode="bilinear", align_corners=False)),
        "ink": torch.from_numpy(ink)[None, None],
    }
    initial = NativeHeads(cubi, hawp).to(device).eval()
    with torch.no_grad():
        native = initial(to_device(cache, device))
    cache["initialNativeWallMargin"] = native["wallMargin"].detach().cpu()
    cache["initialNativeJunctionLogits"] = native["junctionLogits"].detach().cpu()
    cache["evidence"] = pack_evidence(evidence)
    cache["nonWallLabels"] = torch.from_numpy(raw["wall_other_labels"].copy())
    cache["anchorTieCorrections"] = int(inconsistent.sum())
    decoded = final_decode(evidence, prediction["image"])
    cache["baselineDecoded"] = pack_evidence({
        **evidence, "room_mask": decoded["room_mask"], "icon_mask": decoded["icon_mask"],
        "graph": decoded.get("graph", {}),
    })
    cache["seconds"] = time.perf_counter() - started
    return cache


def to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()
                if key not in ("evidence", "baselineDecoded", "nonWallLabels", "binding")}
    if isinstance(value, list):
        return [to_device(item, device) for item in value]
    return value


def ensure(sample, device="cuda"):
    path = CACHE / (sample["id"] + ".pt")
    binding = {"imageSha256": sample["imageSha256"], "manifestSha256": sha(STUDY / "manifest.json"),
               "sources": source_binding(), "schemaVersion": 1}
    if path.exists():
        cached = torch.load(path, map_location="cpu", weights_only=True)
        if cached["binding"] != binding:
            raise ValueError("Stale feature cache: " + sample["id"])
        return cached
    if sha(WORK / sample["image"]) != sample["imageSha256"]:
        raise ValueError("Image identity changed")
    result = acquire(WORK / sample["image"], device)
    result["binding"] = binding
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.save(result, path)
    return result


def targets(sample, cache, device="cuda", allow_test=False):
    if sample["partition"] == "test" and not allow_test:
        raise ValueError("Test annotations are unavailable to training")
    if sha(WORK / sample["annotation"]) != sample["annotationSha256"]:
        raise ValueError("Annotation changed")
    row = read(WORK / sample["annotation"])
    walls, icons, lines, points = geometry_targets(row, sample["imageSize"])
    height, width = cache["workSize"]
    wall = cv2.resize(walls, (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
    tensors = {"wall": torch.from_numpy(wall.astype(np.float32))[None, None],
               "junction": torch.from_numpy(gaussian_points(points, (height, width), sample["imageSize"]))[None],
               "line": torch.from_numpy(lines.astype(np.float32))[None, None],
               "shapeJunction": torch.from_numpy(gaussian_points(points, (128, 128), sample["imageSize"], channels=1))[None]}
    return {key: value.to(device) for key, value in tensors.items()}, (walls * 2, icons)


def apply_prediction(cache, prediction):
    """Edit only changed Wall labels; preserve other classes and predicted openings."""
    evidence = unpack_evidence(cache["evidence"])
    height, width = evidence["room_mask"].shape
    wh, ww = cache["workSize"]
    old = cv2.resize(evidence["room_mask"], (ww, wh), interpolation=cv2.INTER_NEAREST_EXACT) == 2
    new = prediction["wallLogits"].detach().cpu().numpy()[0, 0] > 0
    add = cv2.resize((new & ~old).astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST_EXACT) > 0
    remove = cv2.resize((~new & old).astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST_EXACT) > 0
    rooms = evidence["room_mask"].copy()
    protected = np.isin(evidence["icon_mask"], (1, 2)) | (rooms == 8)
    rooms[remove & ~protected] = cache["nonWallLabels"].numpy()[remove & ~protected]
    rooms[add & ~protected] = 2
    evidence["room_mask"] = rooms
    evidence["heatmaps"][:13] = prediction["junctionLogits"].detach().sigmoid().cpu().numpy()[0]
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", choices=("train", "validation", "test", "all"), default="all")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    samples = [sample for sample in prepare()["samples"]
               if args.partition == "all" or sample["partition"] == args.partition]
    if args.limit:
        samples = samples[:args.limit]
    for index, sample in enumerate(samples):
        cached = ensure(sample, args.device)
        print(json.dumps({"index": index + 1, "total": len(samples), "id": sample["id"],
                          "seconds": round(cached["seconds"], 3),
                          "anchorTieCorrections": cached["anchorTieCorrections"]}), flush=True)


if __name__ == "__main__":
    main()
