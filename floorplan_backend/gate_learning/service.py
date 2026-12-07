"""Bounded learned-model service for reviewed Room Planner geometry.

This adapter changes no frozen training/decoder source. Both backbones and the
sparse HAWP verifier remain official. Uploads are not persisted by this module.
"""
from copy import deepcopy
import time
from PIL import Image, ImageOps
import torch
from .cache import acquire, to_device, apply_prediction, final_decode, unpack_evidence
from .learned import load, ARTIFACTS
from .data import read, sha
from ..fragment_service import export_fragment

MODEL_ID = "room-planner-learned-joint-skv4-pilot-v1"


def analyze_learned(image_path, *, max_side=768, device="cpu"):
    if max_side != 768 or device not in ("cpu", "cuda"):
        raise ValueError("The learned pilot requires max_side=768 and cpu/cuda")
    started = time.perf_counter()
    cached = acquire(image_path, device)
    gate = load("joint", device)
    with torch.no_grad():
        prediction = gate(to_device(cached, device))
    original = unpack_evidence(cached["evidence"])
    evidence = apply_prediction(cached, prediction)
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    decoded = final_decode(evidence, image)
    exported = export_fragment(evidence, decoded)
    reference = export_fragment(original, unpack_evidence(cached["baselineDecoded"]))
    artifact = read(ARTIFACTS / "manifest.json")["arms"]["joint"]
    sample = deepcopy(original["baselinePlan"])
    sample.pop("geometryCleanup", None)
    # Train only Wall class 2; preserve the official semantic Railing contours.
    preserved=[deepcopy(w) for w in reference["walls"] if w["classId"]!=2]
    exported["walls"]=[w for w in exported["walls"] if w["classId"]==2]+deepcopy(preserved)
    reference["walls"]=[w for w in reference["walls"] if w["classId"]==2]+deepcopy(preserved)
    sample.update(walls=exported["walls"], structure={**exported["structure"], "method": "learned_joint",
                                                   "newTrainingPerformed": True, "geometryPromoted": False},
                  learnedModelSelection={"modelId": MODEL_ID, "stage": "joint", "pilot": True,
                                         "selectedEpoch": artifact["selectedEpoch"], "offsetSha256": artifact["sha256"]},
                  geometrySource="Learned native output heads and spatial Gate with graph-guarded walls",
                  note="Review predicted boundaries and measured scale. Door hinges and swing direction are not inferred.")
    return {"sample": sample,
            "reference": {"method": "pretrained_graph_guarded", "walls": reference["walls"]},
            "model": {"name": "CubiCasa CNN + HAWPv3 + learned spatial Gate",
                      "learnedModelId": MODEL_ID, "newTrainingPerformed": True,
                      "frozenBackbones": True, "sparseHawpVerifierFineTuned": False,
                      "checkpoint": artifact, "networkDownloads": 0},
            "execution": {"device": device, "seconds": time.perf_counter() - started,
                          "imageSha256": sha(image_path), "neuralOutputCacheUsed": False}}
