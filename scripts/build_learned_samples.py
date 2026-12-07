"""Run the selected learned heads on real browser scans and export active walls.

Historical model/data artifacts remain immutable. Non-Wall semantic geometry
comes from the original app roster, while Wall class 2 uses actual joint-head
inference. Three reused demo scans are a regression check, not an unseen test.
"""
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from floorplan_backend.gate_learning.cache import acquire, to_device, apply_prediction, final_decode, unpack_evidence
from floorplan_backend.gate_learning.learned import load
from floorplan_backend.gate_learning.data import read, write, sha
from floorplan_backend.gate_learning.evaluate import verify_selection
from floorplan_backend.fragment_service import export_fragment
from floorplan_backend.structure_metrics import assess_masks

MODEL_ID = "room-planner-learned-joint-skv4-pilot-v1"


def build(device="cuda"):
    selection = verify_selection()
    artifact = read(ROOT / "assets/gate_pilot/manifest.json")
    original_path = ROOT / "dist/data/floorplans.json"
    reference_path = ROOT / "dist/data/final_samples.json"
    original, reference = read(original_path), read(reference_path)
    before = {s["id"]: s for s in reference["samples"]}
    gate = load("joint", device)
    samples, executions = [], []
    for source in original["samples"]:
        path = ROOT / "dist" / source["image"]
        started = time.perf_counter()
        cached = acquire(path, device)
        with torch.no_grad():
            prediction = gate(to_device(cached, device))
        evidence = apply_prediction(cached, prediction)
        with Image.open(path) as scan:
            decoded = final_decode(evidence, scan.convert("RGB"))
        exported = export_fragment(evidence, decoded)
        sample = deepcopy(source)
        for key in ("evaluation", "historicalBaselineEvaluation", "masks", "geometryCleanup", "finalModelSelection"):
            sample.pop(key, None)
        # Preserve the app's original Railing shapes and every non-Wall obstacle.
        sample["walls"] = [w for w in exported["walls"] if w["classId"] == 2] + [
            deepcopy(w) for w in before[source["id"]]["walls"] if w["classId"] != 2]
        sample["structure"] = {**exported["structure"], "method": "learned_joint",
                               "newTrainingPerformed": True, "geometryPromoted": False}
        sample["learnedModelSelection"] = {"modelId": MODEL_ID, "stage": "joint",
            "selectedEpoch": selection["arms"]["joint"]["epoch"], "pilot": True,
            "offsetSha256": artifact["arms"]["joint"]["sha256"],
            "trainingCheckpointSha256": selection["arms"]["joint"]["sha256"],
            "selectionSha256": sha(ROOT / "docs/gate_learning/selection.json")}
        sample["referenceWallGeometry"] = {"method": "pretrained_graph_guarded",
                                          "walls": deepcopy(before[source["id"]]["walls"])}
        sample["geometrySource"] = "Learned CNN/HAWP output heads + spatial Gate; unchanged graph-guarded decoder"
        sample["note"] = "Partial fine-tuning pilot. Review the predicted boundaries and set a measured scale. Door swings remain unknown until you mark them."
        sample["imageSha256"] = sha(path)
        sample["manualGeometryEdits"] = False
        masks = ROOT / "dist/data/floorplan"
        truth_rooms = np.asarray(Image.open(masks / (source["id"] + "_gt_rooms.png")))
        truth_icons = np.asarray(Image.open(masks / (source["id"] + "_gt_icons.png")))
        baseline = unpack_evidence(cached["baselineDecoded"])
        ref = unpack_evidence(cached["evidence"])
        metrics = {name: assess_masks(value["room_mask"], value["icon_mask"], truth_rooms,
                    truth_icons, ref["metadata"]["workSize"], ref)
                   for name, value in (("pretrained", baseline), ("learned_joint", decoded))}
        executions.append({"id": source["id"], "imageSha256": sha(path),
            "groundTruthRoomSha256": sha(masks / (source["id"] + "_gt_rooms.png")),
            "groundTruthIconSha256": sha(masks / (source["id"] + "_gt_icons.png")),
            "device": device, "seconds": time.perf_counter() - started,
            "newTrainingPerformed": True, "neuralOutputCacheUsed": False,
            "wallShapes": len(sample["walls"]), "nonWallGeometryPreserved": True,
            "metrics": metrics})
        samples.append(sample)
        print(json.dumps({"id": source["id"], "wallShapes": len(sample["walls"]),
              "wallIoU": {k:v["wallIoU"] for k,v in metrics.items()}}), flush=True)
    model = {"name": "CubiCasa CNN + HAWPv3 + learned spatial Gate",
             "finalModelId": MODEL_ID, "learnedModelId": MODEL_ID, "status": "precomputed",
             "newTrainingPerformed": True, "frozenBackbones": True,
             "recognitionMethod": "Joint output-head fine-tuning + spatial fusion + graph-guarded wall recovery",
             "checkpoint": artifact["arms"]["joint"], "selectionSha256": sha(ROOT / "docs/gate_learning/selection.json"),
             "trainingCounts": {"train": 64, "validation": 16, "test": 20},
             "note": "Actual learned predictions embedded for offline use. New images need the optional prepared learned-model service."}
    release = {"modelId": MODEL_ID, "activeGeometryMethod": "learned_joint",
               "authorizedForInteractivePreview": True, "automaticAccuracyPromotion": False,
               "originalManifestSha256": sha(original_path), "referenceManifestSha256": sha(reference_path),
               "learnedArtifactsSha256": sha(ROOT / "assets/gate_pilot/manifest.json"),
               "generatedAtUtc": datetime.now(timezone.utc).isoformat(), "executions": executions,
               "sampleRuntimeDownloads": 0, "browserNeuralInference": False,
               "scope": "Three reused original-resolution browser demos. Pixel metrics before polygon export; not an unseen test or a new checkpoint selection."}
    result = {"schemaVersion": 1, "model": model, "dataset": deepcopy(original.get("dataset")),
              "release": release, "samples": samples}
    destination = ROOT / "dist/data/learned_samples.json"
    write(destination, result)
    write(ROOT / "docs/learned_web_release.json", {**release, "samplesSha256": sha(destination)})
    print(json.dumps({"file": str(destination.relative_to(ROOT)), "sha256": sha(destination)}))


if __name__ == "__main__":
    build()
