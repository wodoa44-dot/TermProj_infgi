"""Portable learned-head offsets, without republishing official checkpoints.

The self-contained HTML uses predictions. Optional new-image inference requires
separately prepared official base weights plus these small learned artifacts.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from .cache import model, acquire, to_device, apply_prediction, final_decode
from .data import ROOT, WORK, STUDY, read, write, sha
from .model import GateModel

ARTIFACTS = ROOT / "assets/gate_pilot"


def export():
    frozen = read(STUDY / "selection.json")
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(2039)
    cubi, hawp = model("cpu")
    original = GateModel(cubi, hawp)
    original_state = original.state_dict()
    manifest = {"schemaVersion": 1, "modelSourceSha256": sha(ROOT / "floorplan_backend/gate_learning/model.py"),
                "selectionSha256": sha(STUDY / "selection.json"), "arms": {},
                "format": "FP32 learned fusion parameters; FP32 offsets only for changed native-head floating tensors. No original backbone weights.",
                "scope": "Noncommercial research pilot; original base checkpoints must be obtained from their official sources. Offset reconstruction can introduce one-ULP float rounding."}
    for stage in ("gate", "joint"):
        path = ARTIFACTS / (stage + ".npz")
        if path.exists():
            raise ValueError("Preserve existing exported weights")
        checkpoint = torch.load(WORK / frozen["arms"][stage]["checkpoint"], map_location="cpu", weights_only=True)
        values = {}
        for name, value in checkpoint["state"].items():
            if name.startswith("fusion."):
                values["replace::" + name] = value.numpy()
            elif value.is_floating_point():
                delta = value - original_state[name]
                if torch.count_nonzero(delta):
                    values["offset::" + name] = delta.numpy()
        np.savez_compressed(path, **values)
        manifest["arms"][stage] = {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size,
                                  "sha256": sha(path), "selectedEpoch": checkpoint["epoch"],
                                  "sourceCheckpointSha256": frozen["arms"][stage]["sha256"],
                                  "tensorCount": len(values)}
    write(ARTIFACTS / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


def load(stage="joint", device="cpu"):
    manifest = read(ARTIFACTS / "manifest.json")
    if manifest["modelSourceSha256"] != sha(ROOT / "floorplan_backend/gate_learning/model.py"):
        raise ValueError("Learned model source changed")
    record = manifest["arms"][stage]
    path = ROOT / record["path"]
    if sha(path) != record["sha256"]:
        raise ValueError("Learned artifact changed")
    torch.manual_seed(2039)
    cubi, hawp = model(device)
    result = GateModel(cubi, hawp).to(device).eval()
    state = result.state_dict()
    with np.load(path, allow_pickle=False) as values:
        for key in values.files:
            operation, name = key.split("::", 1)
            if name not in state or values[key].shape != tuple(state[name].shape):
                raise ValueError("Incompatible learned tensor")
            value = torch.from_numpy(values[key].copy()).to(device)
            if operation == "replace":
                state[name] = value
            elif operation == "offset" and name.startswith("native."):
                state[name] = state[name] + value
            else:
                raise ValueError("Unsupported learned operation")
    result.load_state_dict(state, strict=True)
    return result


def infer(image, stage="joint", device="cpu"):
    from ..fragment_service import export_fragment
    cached = acquire(image, device)
    gate = load(stage, device)
    with torch.no_grad():
        prediction = gate(to_device(cached, device))
    evidence = apply_prediction(cached, prediction)
    with Image.open(image) as source:
        decoded = final_decode(evidence, source.convert("RGB"))
    exported = export_fragment(evidence, decoded)
    sample = deepcopy(evidence["baselinePlan"])
    sample.update(walls=exported["walls"], structure=exported["structure"])
    sample["geometrySource"] = "SKv4 pilot learned " + stage + " + unchanged graph-guarded decoder"
    return {"sample": sample, "model": {"stage": stage, "newTrainingPerformed": True,
            "frozenBackbones": True, "pilot": True, "sparseHawpVerifierFineTuned": False,
            "checkpoint": read(ARTIFACTS / "manifest.json")["arms"][stage]},
            "note": "Research comparison only. Review wall scale, openings and hinges before furniture placement."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "infer"))
    parser.add_argument("--image", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=("gate", "joint"), default="joint")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.action == "export":
        export()
    else:
        if args.image is None or args.output is None:
            parser.error("Inference requires --image and --output")
        write(args.output, infer(args.image, args.stage, args.device))
        print(str(args.output))


if __name__ == "__main__":
    main()
