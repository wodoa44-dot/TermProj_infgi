"""Capture actual pretrained structural outputs alongside the current decoder.

The first CubiCasa forward's junction channels are captured by a temporary
forward hook. The existing four-view semantic inference and weights stay intact.
Local caches contain actual FP32 heatmaps and label maps, never fabricated data.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def canonical_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def evidence_sources():
    names = ["structure_evidence.py", "hawp_model.py", "inference.py",
             "rotation_wall.py", "refine_inference.py", "recognition_service.py"]
    paths = [ROOT / "floorplan_backend" / name for name in names]
    paths += sorted((ROOT / "floorplan_backend/vendor/hawp_inference").glob("*.py"))
    return {path.relative_to(ROOT).as_posix(): canonical_sha(path) for path in paths}


def acquire_evidence(image_path, *, device="cpu"):
    """Run shared semantic/junction inference and a real independent line model."""
    import torch
    import torch.nn.functional as functional
    from .inference import build_sample, load_model
    from .geometry_cleanup import cleanup_sample
    from .recognition_service import validated_profile
    from .rotation_wall import compute_rotation_evidence, decode_rotation
    from .hawp_model import predict_lines

    profile, note = validated_profile()
    if profile is None:
        raise ValueError("The structural comparison requires the established frozen semantic profile: " + note)
    captured = []
    model = load_model(device=device)

    def capture_first_forward(_module, _inputs, output):
        if not captured:
            captured.append(output[:, :21].detach().cpu().clone())

    started = time.perf_counter()
    hook = model.register_forward_hook(capture_first_forward)
    try:
        evidence = compute_rotation_evidence(image_path, max_side=768, device=device)
    finally:
        hook.remove()
    prediction = decode_rotation(evidence, wall_alpha=profile["profile"]["wall_alpha"],
                                 door_bias=profile["profile"]["door_bias"])
    size = prediction["inference"]["inputSize"]
    heatmaps = functional.interpolate(captured[0], size=(size["height"], size["width"]),
                                     mode="bilinear", align_corners=False)[0].numpy()
    baseline = build_sample(prediction, sample_id="structure-input")
    baseline, _ = cleanup_sample(baseline)
    semantic_seconds = time.perf_counter() - started
    lines = predict_lines(prediction["image"], device=device)
    return {
        "room_mask": prediction["room_mask"], "icon_mask": prediction["icon_mask"],
        "heatmaps": heatmaps.astype(np.float32), "baselinePlan": baseline,
        "hawp": lines,
        "metadata": {"imageSha256": hashlib.sha256(Path(image_path).read_bytes()).hexdigest(),
                     "sourceSha256": evidence_sources(), "workSize": size,
                     "nativeJunctionShape": list(captured[0].shape),
                     "semanticProfile": deepcopy(profile["profile"]),
                     "semanticAndCaptureSeconds": semantic_seconds,
                     "sharedForwardCount": 4, "additionalCubiCasaForwards": 0,
                     "checkpointSha256": evidence["binding"]["checkpointSha256"],
                     "profileReportSha256": profile["pairedReportSha256"]},
    }


def cached_evidence(image_path, cache_directory, *, device="cpu"):
    """Verify image/source identities before reusing a local model-output cache."""
    path = Path(image_path)
    image_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    sources = evidence_sources()
    key = hashlib.sha256(json.dumps([image_sha, sources, device], sort_keys=True).encode()).hexdigest()
    directory = Path(cache_directory) / key
    arrays, metadata_path = directory / "outputs.npz", directory / "record.json"
    if arrays.is_file() and metadata_path.is_file():
        record = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (record["metadata"]["sourceSha256"] == sources
                and record["metadata"]["imageSha256"] == image_sha
                and record["arraysSha256"] == hashlib.sha256(arrays.read_bytes()).hexdigest()):
            with np.load(arrays, allow_pickle=False) as data:
                return {**record, **{name: data[name].copy() for name in data.files}, "cacheReused": True}
    result = acquire_evidence(path, device=device)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(arrays, **{name: result[name] for name in ("room_mask", "icon_mask", "heatmaps")})
    record = {key: value for key, value in result.items() if not isinstance(value, np.ndarray)}
    record["arraysSha256"] = hashlib.sha256(arrays.read_bytes()).hexdigest()
    metadata_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    return {**result, "cacheReused": False}
