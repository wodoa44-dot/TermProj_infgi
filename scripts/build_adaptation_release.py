"""Build offline native-data predictions and the paired diagnostic HTML.

This packages measured model output, never fabricated floorplan geometry.
Historical pretrained and v1 learned HTML/weights remain unchanged.
"""
from copy import deepcopy
from datetime import datetime, timezone
import base64
import html
import io
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from floorplan_backend.gate_learning.data import WORK, read, write, sha
from floorplan_backend.gate_learning.cache import to_device, apply_prediction, final_decode
from floorplan_backend.fragment_service import export_fragment
from floorplan_backend.adaptation_v2.artifacts import load, ARTIFACTS
from floorplan_backend.adaptation_v2.source_data import STUDY
from floorplan_backend.adaptation_v2.evaluate import OUTPUT
from floorplan_backend.adaptation_v2.diagnose import CACHE
from floorplan_backend.adaptation_v2.service import MODEL_ID


def uri(image):
    output = io.BytesIO()
    image.save(output, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def compact_group(group):
    return {**{key: group[key] for key in ("aggregate", "pairedWallIoU")},
            "rows": [{"id": row["id"], "metrics": {arm: {
                "wall": value["metrics"]["wallIoU"],
                "centerline": value["metrics"]["structure"]["0.01"]["centerline"]["f1"],
                "junction": value["metrics"]["structure"]["0.01"]["junctions"]["f1"]}
                for arm, value in row["arms"].items()}} for row in group["rows"]]}


def build(device="cuda"):
    results = read(STUDY / "results.json")
    selection = read(STUDY / "selection.json")
    if results["selectionSha256"] != sha(STUDY / "selection.json"):
        raise ValueError("Evaluation selection differs")
    manifest = read(ARTIFACTS / "manifest.json")
    arm = manifest["selectedArm"]
    artifact = manifest["arms"][arm]
    stage = artifact["selectedStage"]
    learned = load(arm, device)
    original = read(ROOT / "dist/data/floorplans.json")
    references = {s["id"]: s for s in read(ROOT / "dist/data/final_samples.json")["samples"]}
    rows = {r["id"]: r for r in results["groups"]["diagnostic3"]["rows"]}
    samples, pictures = [], []
    for source in original["samples"]:
        path = ROOT / "dist" / source["image"]
        cached = torch.load(CACHE / (source["id"] + ".pt"), map_location="cpu", weights_only=True)
        if sha(path) != cached["diagnosticImageSha256"]:
            raise ValueError("Changed original scan")
        with torch.no_grad():
            prediction = learned(to_device(cached, device))
        evidence = apply_prediction(cached, prediction)
        image = Image.open(path).convert("RGB")
        decoded = final_decode(evidence, image)
        with np.load(OUTPUT / (source["id"] + "_" + arm + ".npz"), allow_pickle=False) as masks:
            if not np.array_equal(decoded["room_mask"], masks["room_mask"]):
                raise ValueError("Exported inference differs from measured mask")
        exported = export_fragment(evidence, decoded)
        sample = deepcopy(source)
        for key in ("evaluation", "historicalBaselineEvaluation", "masks", "geometryCleanup", "finalModelSelection"):
            sample.pop(key, None)
        sample["walls"] = [w for w in exported["walls"] if w["classId"] == 2] + [
            deepcopy(w) for w in references[source["id"]]["walls"] if w["classId"] != 2]
        sample.update(structure={**exported["structure"], "method": "adapted", "newTrainingPerformed": True, "geometryPromoted": False},
            learnedModelSelection={"modelId": MODEL_ID, "arm": arm, "stage": stage,
                "selectedEpoch": artifact["selectedEpoch"], "offsetSha256": artifact["sha256"], "pilot": True},
            referenceWallGeometry={"method": "pretrained_graph_guarded", "walls": deepcopy(references[source["id"]]["walls"])},
            geometrySource="Native-data learned Gate" + (" and native output heads" if stage == "joint" else " with official native output heads"),
            imageSha256=sha(path), manualGeometryEdits=False,
            note="Recorded native-data adaptation. Review boundaries, supply measured scale and mark known door hinges.",
            adaptationComparison={"pretrained": rows[source["id"]]["arms"]["pretrained"]["metrics"]["wallIoU"],
                "v1": rows[source["id"]]["arms"]["v1_joint"]["metrics"]["wallIoU"],
                "adapted": rows[source["id"]]["arms"][arm]["metrics"]["wallIoU"]})
        samples.append(sample)
        preview = image.copy()
        preview.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
        truth = np.asarray(Image.open(ROOT / "dist/data/floorplan" / (source["id"] + "_gt_rooms.png"))) == 2
        errors = {}
        for candidate in ("pretrained", "v1_joint", "data_aligned", "anchored"):
            with np.load(OUTPUT / (source["id"] + "_" + candidate + ".npz"), allow_pickle=False) as values:
                predicted = values["room_mask"] == 2
            rgba = np.zeros((*truth.shape, 4), dtype=np.uint8)
            rgba[predicted & truth] = (24, 133, 112, 255)
            rgba[~predicted & truth] = (214, 60, 102, 255)
            rgba[predicted & ~truth] = (222, 146, 37, 255)
            errors[candidate] = uri(Image.fromarray(rgba).resize(preview.size, Image.Resampling.NEAREST))
        pictures.append({"id": source["id"], "input": uri(preview), "errors": errors})
    native_model = {"name": "CubiCasa CNN + HAWPv3 + native-data learned Gate",
        "finalModelId": MODEL_ID, "learnedModelId": MODEL_ID, "status": "precomputed",
        "newTrainingPerformed": True, "frozenBackbones": True, "nativeHeadsFineTuned": stage == "joint",
        "selectedArm": arm, "selectedStage": stage, "checkpoint": artifact,
        "recognitionMethod": "Original-data supervised adaptation with unchanged graph decoder",
        "trainingCounts": {"train": 64, "validation": 16, "test": 20}}
    release = {"generatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "modelId": MODEL_ID, "sampleRuntimeDownloads": 0, "browserNeuralInference": False,
        "neuralOutputCacheUsed": True, "activeGeometryMethod": "adapted",
        "selectionSha256": sha(STUDY / "selection.json"), "resultsSha256": sha(STUDY / "results.json"),
        "automaticAccuracyPromotion": False,
        "scope": "Three already observed diagnostic scans. Actual selected portable weights on shared cached evidence; non-Wall geometry preserved."}
    adapted = {"schemaVersion": 1, "model": native_model, "dataset": deepcopy(original.get("dataset")),
               "release": release, "samples": samples}
    write(ROOT / "dist/data/adapted_samples.json", adapted)
    diagnosis = read(STUDY / "diagnosis.json")
    ablations = [
        ("pretrained", "Pretrained reference", "No added training"),
        ("v1_joint", "Previous full trained v1", "Full observed regression"),
        ("v1_native_only", "Native-head deltas only", "Much smaller wall regression"),
        ("v1_fusion_only", "Fusion correction only", "Most of the damage remains"),
        ("v1_wall_only", "Wall correction only", "Almost the full wall regression"),
        ("v1_junction_only", "Junction correction only", "Wall score nearly unchanged"),
        ("v1_no_wall_removal", "Forbid wall removals", "False additions still cause a loss")]
    cause = {"removedTrueWall": sum(r["measurements"]["v1_joint"]["editsVsPretrained"]["removedTrueWall"] for r in diagnosis["rows"]),
             "addedFalseWall": sum(r["measurements"]["v1_joint"]["editsVsPretrained"]["addedFalseWall"] for r in diagnosis["rows"]),
             "ablations": [{"label": label, "note": note, "wall": float(np.mean([
                 r["measurements"][key]["final"]["wallIoU"] for r in diagnosis["rows"]]))} for key, label, note in ablations]}
    page_data = {"selectedArm": arm, "selectedStage": stage, "selectedEpoch": artifact["selectedEpoch"],
        "cause": cause, "groups": {k: compact_group(v) for k, v in results["groups"].items()}, "images": pictures,
        "bindings": {"selectionSha256": sha(STUDY / "selection.json"), "resultsSha256": sha(STUDY / "results.json"),
            "protocolSha256": sha(STUDY / "protocol.json"), "manifestSha256": sha(STUDY / "manifest.json"),
            "artifact": artifact, "priorV1WeightsCommit": "d0a4add",
            "baselineReferenceCommit": "a3426b1dda0376c2eb9a44ef6dd202baf738afc5"}}
    template = (ROOT / "scripts/adaptation_template.html").read_text()
    serialized = json.dumps(page_data, separators=(",", ":"), ensure_ascii=True).replace("</", "<\\/")
    notices = html.escape((ROOT / "THIRD_PARTY_NOTICES.md").read_text())
    comparison = template.replace("__ADAPTATION_DATA__", serialized).replace("__NOTICES__", notices)
    destination = ROOT / "RoomPlannerAdaptation.html"
    destination.write_text(comparison)
    write(STUDY / "web_release.json", {**release, "comparisonBytes": destination.stat().st_size,
        "comparisonSha256": sha(destination), "samplesSha256": sha(ROOT / "dist/data/adapted_samples.json")})
    from build_standalone import main
    main("adapted")
    print({"comparison": destination.name, "planner": "RoomPlannerAdapted.html", "selectedArm": arm, "stage": stage})


if __name__ == "__main__":
    build()
