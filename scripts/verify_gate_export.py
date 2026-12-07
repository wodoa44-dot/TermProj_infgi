"""Compare portable offset reconstruction with full selected weights on train samples."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from floorplan_backend.gate_learning.cache import model, ensure, to_device, apply_prediction, final_decode
from floorplan_backend.gate_learning.data import WORK, STUDY, read, write, prepare
from floorplan_backend.gate_learning.learned import load, infer
from floorplan_backend.gate_learning.model import GateModel


def main():
    frozen = read(STUDY / "selection.json")
    samples = [s for s in prepare()["samples"] if s["partition"] == "train"][:3]
    rows = []
    for stage in ("gate", "joint"):
        compact = load(stage, "cuda")
        cubi, hawp = model("cuda")
        full = GateModel(cubi, hawp).cuda().eval()
        checkpoint = torch.load(WORK / frozen["arms"][stage]["checkpoint"], map_location="cuda", weights_only=True)
        full.load_state_dict(checkpoint["state"], strict=True)
        max_parameter_error = max(float((p - compact.state_dict()[key]).abs().max())
                                  for key, p in full.state_dict().items() if p.is_floating_point())
        for sample in samples:
            cached = ensure(sample)
            batch = to_device(cached, "cuda")
            with torch.no_grad():
                original, restored = full(batch), compact(batch)
            with Image.open(WORK / sample["image"]) as source:
                image = source.convert("RGB")
            before = final_decode(apply_prediction(cached, original), image)
            after = final_decode(apply_prediction(cached, restored), image)
            changed = int((before["room_mask"] != after["room_mask"]).sum())
            if changed:
                raise ValueError("Portable reconstruction changed a representative final mask")
            rows.append({"stage": stage, "id": sample["id"], "maxParameterError": max_parameter_error,
                         "wallLogitMaxError": float((original["wallLogits"] - restored["wallLogits"]).abs().max()),
                         "finalRoomLabelDifferences": changed})
    prediction = infer(WORK / samples[0]["image"], "joint", "cuda")
    assert prediction["sample"]["walls"]
    write(WORK / "runs" / frozen["runId"] / "portable_live_inference.json", prediction)
    write(STUDY / "portable_verification.json", {"scope": "First three training scans, not new test-based selection",
                                               "rows": rows, "newImageCliSucceeded": True,
                                               "liveWallCount": len(prediction["sample"]["walls"])})
    print(rows)
    print("New-image learned inference walls:", len(prediction["sample"]["walls"]))


if __name__ == "__main__":
    main()
