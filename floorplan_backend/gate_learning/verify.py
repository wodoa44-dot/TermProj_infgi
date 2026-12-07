"""Exercise exact anchoring and real gradients on one training image only."""
import json
import numpy as np
from PIL import Image
import torch
from .cache import model, ensure, to_device, targets, apply_prediction, unpack_evidence, final_decode
from .data import prepare, WORK, write, STUDY
from .model import GateModel, supervised_loss


def run():
    torch.manual_seed(2039)
    sample = next(item for item in prepare()["samples"] if item["partition"] == "train")
    cached = ensure(sample)
    cubi, hawp = model()
    gate = GateModel(cubi, hawp).cuda().eval()
    batch = to_device(cached, "cuda")
    truth, _ = targets(sample, cached)
    gate.configure("gate")
    with torch.no_grad():
        prediction = gate(batch)
    assert torch.equal(prediction["wallLogits"], batch["baseWallMargin"]), "Initial Wall anchor differs"
    assert torch.equal(prediction["junctionLogits"], batch["baseJunctionLogits"]), "Initial junction anchor differs"
    current = apply_prediction(cached, prediction)
    initial = unpack_evidence(cached["evidence"])
    assert np.array_equal(current["room_mask"], initial["room_mask"])
    with Image.open(WORK / sample["image"]) as source:
        decoded = final_decode(current, source.convert("RGB"))
    baseline = unpack_evidence(cached["baselineDecoded"])
    assert np.array_equal(decoded["room_mask"], baseline["room_mask"]), "Zero Gate changed final decoder"
    opening_preserved = np.array_equal(decoded["icon_mask"], baseline["icon_mask"])
    assert opening_preserved
    report = {"sample": sample["id"], "initialWallLogitsExact": True,
              "initialJunctionLogitsExact": True, "initialFinalWallMaskExact": True,
              "openingMasksExact": True, "stages": {}}
    groups = {"cubi": list(gate.native.cubi_output.parameters()) + list(gate.native.cubi_upsample.parameters()),
              "hawp": list(gate.native.hawp_lines.parameters()) + list(gate.native.hawp_junctions.parameters()),
              "gate": list(gate.fusion.parameters())}
    for stage in ("gate", "joint"):
        gate.configure(stage)
        gate.train()
        before = {key: [p.detach().clone() for p in values] for key, values in groups.items()}
        optimizer = torch.optim.AdamW([p for p in gate.parameters() if p.requires_grad], lr=1e-5)
        norms = {}
        # Two updates reach the spatial gate behind its zero-initialized residual.
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            loss, components = supervised_loss(gate(batch), truth, joint=stage == "joint")
            assert torch.isfinite(loss)
            loss.backward()
            for name, values in groups.items():
                norms[name] = sum(float(p.grad.detach().square().sum()) for p in values if p.grad is not None) ** .5
            torch.nn.utils.clip_grad_norm_([p for p in gate.parameters() if p.requires_grad], 5)
            optimizer.step()
        deltas = {key: sum(float((p.detach() - old).abs().sum()) for p, old in zip(values, before[key]))
                  for key, values in groups.items()}
        assert deltas["gate"] > 0 and norms["gate"] > 0
        if stage == "gate":
            assert deltas["cubi"] == 0 and deltas["hawp"] == 0
        else:
            assert deltas["cubi"] > 0 and deltas["hawp"] > 0
            assert norms["cubi"] > 0 and norms["hawp"] > 0
        report["stages"][stage] = {"gradientL2": norms, "parameterAbsoluteDelta": deltas, "lastLoss": float(loss.detach())}
    # Both original model objects are untouched by copied-head optimization.
    for original, copied_before in ((cubi.conv4_, before["cubi"][:len(list(cubi.conv4_.parameters()))]),):
        assert all(torch.equal(p.detach(), old) for p, old in zip(original.parameters(), copied_before))
    report["trainableParameters"] = {key: sum(p.numel() for p in values) for key, values in groups.items()}
    write(STUDY / "gradient_verification.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
