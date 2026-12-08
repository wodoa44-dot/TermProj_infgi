"""Freeze validation decisions and distribute compact learned-head offsets."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from ..gate_learning.data import ROOT, WORK, read, write, sha
from ..gate_learning.cache import model, acquire, to_device, apply_prediction, final_decode
from ..gate_learning.model import GateModel
from .source_data import STUDY

ARTIFACTS = ROOT / "assets/adaptation_v2"


def freeze_selection():
    path = STUDY / "selection.json"
    if path.exists():
        result = read(path)
        for arm, record in result["arms"].items():
            if sha(WORK / record["checkpoint"]) != record["sha256"]:
                raise ValueError("A frozen checkpoint changed")
        return result
    records = {}
    for arm in ("data_aligned", "anchored"):
        run = WORK / "runs/adaptation_v2" / arm
        report = read(run / "training.json")
        checkpoint = run / "selected.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if report.get("finishedAtUtc") is None:
            raise ValueError("Both predeclared arms must finish")
        if report["protocolSha256"] != sha(STUDY / "protocol.json") or report["manifestSha256"] != sha(STUDY / "manifest.json"):
            raise ValueError("Frozen experiment binding changed")
        for name, digest in report["sources"].items():
            if sha(ROOT / name) != digest:
                raise ValueError("Training implementation changed: " + name)
        records[arm] = {"checkpoint": str(checkpoint.relative_to(WORK)), "sha256": sha(checkpoint),
                        "trainingReportSha256": sha(run / "training.json"),
                        **report["selected"], "parameterDelta": report["selectedParameterAbsoluteDelta"]}
    # The ordering breaks exact ties, as declared before training.
    selected_arm = max(records, key=lambda key: records[key]["score"])
    chosen = records[selected_arm]
    baseline = read(WORK / "runs/adaptation_v2" / selected_arm / "training.json")["baselineValidation"]["aggregate"]
    valid = chosen["validation"]
    result = {"schemaVersion": 2, "selectedArm": selected_arm, "arms": records,
              "frozenAtUtc": datetime.now(timezone.utc).isoformat(),
              "protocolSha256": sha(STUDY / "protocol.json"), "manifestSha256": sha(STUDY / "manifest.json"),
              "baselineValidation": baseline, "selectedValidation": valid,
              "validationWallRetained": valid["wall"] >= baseline["wall"],
              "protectedOpeningsRetained": valid["openingMasksUnchanged"] and valid["newWallInPredictedOpenings"] == 0,
              "selectedBeforeFreshTestInference": True, "testUsedForSelection": False,
              "demosUsedForSelection": False}
    write(path, result)
    return result


def export():
    selection = freeze_selection()
    path = ARTIFACTS / "manifest.json"
    if path.exists():
        result = read(path)
        if result["selectionSha256"] != sha(STUDY / "selection.json"):
            raise ValueError("Preserve existing incompatible artifacts")
        for record in result["arms"].values():
            if sha(ROOT / record["path"]) != record["sha256"]:
                raise ValueError("Exported artifact changed")
        return result
    torch.manual_seed(2039)
    cubi, hawp = model("cpu")
    initial = GateModel(cubi, hawp).state_dict()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    result = {"schemaVersion": 2, "selectedArm": selection["selectedArm"],
              "selectionSha256": sha(STUDY / "selection.json"),
              "modelSourceSha256": sha(ROOT / "floorplan_backend/gate_learning/model.py"),
              "format": "Full FP32 fusion weights; FP32 offsets for changed floating native-head tensors. Official backbones not redistributed.",
              "baseCheckpoints": {name: sha(ROOT / "floorplan_backend/weights" / name) for name in
                                  ("model_best_val_loss_var.pkl", "hawpv3-imagenet-03a84.pth")},
              "license": "Noncommercial research adaptation; retain official model/source/dataset notices.",
              "arms": {}}
    for arm, record in selection["arms"].items():
        state = torch.load(WORK / record["checkpoint"], map_location="cpu", weights_only=True)
        arrays = {}
        for name, value in state["state"].items():
            if name.startswith("fusion."):
                arrays["replace::" + name] = value.numpy()
            elif value.is_floating_point():
                delta = value - initial[name]
                if torch.count_nonzero(delta):
                    arrays["offset::" + name] = delta.numpy()
        output = ARTIFACTS / (arm + ".npz")
        if output.exists():
            raise ValueError("Preserve a partial prior export; inspect it before retrying")
        np.savez_compressed(output, **arrays)
        result["arms"][arm] = {"path": str(output.relative_to(ROOT)), "bytes": output.stat().st_size,
                              "sha256": sha(output), "sourceCheckpointSha256": record["sha256"],
                              "selectedStage": record["stage"], "selectedEpoch": record["epoch"],
                              "tensorCount": len(arrays)}
    write(path, result)
    return result


def load(arm=None, device="cpu"):
    manifest = read(ARTIFACTS / "manifest.json")
    if manifest["modelSourceSha256"] != sha(ROOT / "floorplan_backend/gate_learning/model.py"):
        raise ValueError("Changed learned architecture")
    arm = arm or manifest["selectedArm"]
    record = manifest["arms"][arm]
    path = ROOT / record["path"]
    if sha(path) != record["sha256"]:
        raise ValueError("Changed compact weights")
    torch.manual_seed(2039)
    cubi, hawp = model(device)
    result = GateModel(cubi, hawp).to(device).eval()
    state = result.state_dict()
    with np.load(path, allow_pickle=False) as values:
        for key in values.files:
            operation, name = key.split("::", 1)
            if name not in state or tuple(values[key].shape) != tuple(state[name].shape):
                raise ValueError("Incompatible tensor")
            value = torch.from_numpy(values[key].copy()).to(device)
            if operation == "replace" and name.startswith("fusion."):
                state[name] = value
            elif operation == "offset" and name.startswith("native."):
                state[name] = state[name] + value
            else:
                raise ValueError("Unexpected tensor operation")
    result.load_state_dict(state, strict=True)
    return result


def infer(image, device="cpu"):
    from ..fragment_service import export_fragment
    cached = acquire(image, device)
    gate = load(device=device)
    with torch.no_grad():
        prediction = gate(to_device(cached, device))
    evidence = apply_prediction(cached, prediction)
    with Image.open(image) as source:
        decoded = final_decode(evidence, source.convert("RGB"))
    sample = dict(evidence["baselinePlan"])
    geometry = export_fragment(evidence, decoded)
    sample.update(walls=geometry["walls"], structure=geometry["structure"],
                  geometrySource="Native-data adapted heads/Gate with unchanged graph-guarded decoder")
    artifact = read(ARTIFACTS / "manifest.json")
    return {"sample": sample, "model": {"selectedArm": artifact["selectedArm"],
            "checkpoint": artifact["arms"][artifact["selectedArm"]], "newTrainingPerformed": True,
            "frozenBackbones": True, "sparseHawpVerifierFineTuned": False},
            "note": "Review geometry, measured scale and unknown door hinges before layout search."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "infer"))
    parser.add_argument("--image", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.action == "export":
        print(json.dumps(export(), indent=2))
    else:
        if args.image is None or args.output is None:
            parser.error("Inference requires --image and --output")
        write(args.output, infer(args.image, args.device))
