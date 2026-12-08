"""Optional live native-data adaptation; uploaded images are not persisted."""
from copy import deepcopy
import time

from PIL import Image, ImageOps
import torch

from ..gate_learning.cache import acquire, to_device, apply_prediction, final_decode, unpack_evidence
from ..gate_learning.data import read, sha
from ..fragment_service import export_fragment
from .artifacts import load, ARTIFACTS

MODEL_ID = "room-planner-native-adaptation-v2"


def analyze_adapted(image_path, *, max_side=768, device="cpu"):
    if max_side != 768 or device not in ("cpu", "cuda"):
        raise ValueError("Native adaptation requires max_side768 and cpu/cuda")
    started = time.perf_counter()
    cached = acquire(image_path, device)
    gate = load(device=device)
    with torch.no_grad():
        prediction = gate(to_device(cached, device))
    original = unpack_evidence(cached["evidence"])
    evidence = apply_prediction(cached, prediction)
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    decoded = final_decode(evidence, image)
    exported = export_fragment(evidence, decoded)
    reference = export_fragment(original, unpack_evidence(cached["baselineDecoded"]))
    manifest = read(ARTIFACTS / "manifest.json")
    arm = manifest["selectedArm"]
    artifact = manifest["arms"][arm]
    # The learned task is Wall2. Every other semantic obstacle remains native.
    preserved = [deepcopy(w) for w in reference["walls"] if w["classId"] != 2]
    exported["walls"] = [w for w in exported["walls"] if w["classId"] == 2] + deepcopy(preserved)
    reference["walls"] = [w for w in reference["walls"] if w["classId"] == 2] + deepcopy(preserved)
    sample = deepcopy(original["baselinePlan"])
    sample.pop("geometryCleanup", None)
    sample.update(walls=exported["walls"],
        structure={**exported["structure"], "method": "adapted", "newTrainingPerformed": True, "geometryPromoted": False},
        learnedModelSelection={"modelId": MODEL_ID, "arm": arm, "stage": artifact["selectedStage"],
            "selectedEpoch": artifact["selectedEpoch"], "offsetSha256": artifact["sha256"], "pilot": True},
        geometrySource="Native-data adapted output heads and spatial Gate; unchanged graph decoder",
        note="Review predicted walls, measured scale and unknown door hinges before arranging furniture.")
    return {"sample": sample, "reference": {"method": "pretrained_graph_guarded", "walls": reference["walls"]},
        "model": {"name": "CubiCasa CNN + HAWPv3 + learned spatial Gate", "learnedModelId": MODEL_ID,
            "newTrainingPerformed": True, "frozenBackbones": True, "sparseHawpVerifierFineTuned": False,
            "selectedArm": arm, "checkpoint": artifact, "networkDownloads": 0},
        "execution": {"device": device, "seconds": time.perf_counter() - started,
            "imageSha256": sha(image_path), "neuralOutputCacheUsed": False}}
