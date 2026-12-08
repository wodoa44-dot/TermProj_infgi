"""Matched native-data retraining, with a predeclared anchor ablation.

Neither training nor checkpoint selection loads a held-out example. Backbones,
opening predictions and the graph decoder are the preserved v1 implementation.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import random
import time

import numpy as np
from PIL import Image
import torch

from ..gate_learning.data import ROOT, WORK, read, write, sha
from ..gate_learning.cache import model, to_device, apply_prediction, unpack_evidence, final_decode
from ..gate_learning.model import GateModel, supervised_loss
from ..gate_learning.train import summarize, runtime, group_parameters
from .source_data import STUDY, prepare
from .features import ensure, targets
from .diagnose import measure


def anchor_loss(prediction, truth, batch):
    """Protect confident correct training pixels while permitting corrections."""
    base = batch["baseWallMargin"]
    correct = ((base > 0) == (truth["wall"] > .5)) & (base.abs() > 1)
    weight = correct.to(base.dtype)
    wall = ((prediction["wallLogits"] - base).square() * weight).sum() / weight.sum().clamp_min(1)
    junction = (prediction["junctionLogits"] - batch["baseJunctionLogits"]).square().mean()
    return wall, junction


def score(summary, baseline):
    # Validation-only wall-retention penalty prevents a structure gain from
    # concealing a much larger loss of occupied-wall area accuracy.
    return summary["validationScore"] - 2 * max(0, baseline["wall"] - summary["wall"])


def evaluate(gate, examples, device="cuda", baseline=False, allow_test=False):
    gate.eval()
    rows = []
    for sample, cached in examples:
        _, (rooms, icons) = targets(sample, cached, device="cpu", allow_test=allow_test)
        reference = unpack_evidence(cached["evidence"])
        if baseline:
            decoded = unpack_evidence(cached["baselineDecoded"])
        else:
            with torch.no_grad():
                prediction = gate(to_device(cached, device))
            evidence = apply_prediction(cached, prediction)
            with Image.open(WORK / sample["image"]) as image:
                decoded = final_decode(evidence, image.convert("RGB"))
        metrics = measure(decoded["room_mask"], decoded["icon_mask"], rooms, icons, reference)
        rows.append({"id": sample["id"], "metrics": metrics})
    return {"aggregate": summarize(rows), "rows": rows}


def train(arm, device="cuda"):
    protocol_path = STUDY / "protocol.json"
    protocol = read(protocol_path)
    if sha(STUDY / "selection_plan.json") != protocol["selectionPlanSha256"]:
        raise ValueError("Cohort identities changed")
    manifest = prepare()
    run = WORK / "runs/adaptation_v2" / arm
    if run.exists():
        raise ValueError("Preserve completed or interrupted runs; do not overwrite")
    run.mkdir(parents=True)
    torch.manual_seed(protocol["seed"])
    np.random.seed(protocol["seed"])
    random.seed(protocol["seed"])
    development = [(s, ensure(s, device)) for s in manifest["samples"] if s["partition"] != "test"]
    training = [(s, c) for s, c in development if s["partition"] == "train"]
    validation = [(s, c) for s, c in development if s["partition"] == "validation"]
    # Targets are immutable CPU tensors; moving one minibatch cannot leak test.
    truth_cache = {s["id"]: targets(s, c, device="cpu")[0] for s, c in training}
    cubi, hawp = model(device)
    gate = GateModel(cubi, hawp).to(device)
    groups = group_parameters(gate)
    initial = {name: [p.detach().cpu().clone() for p in values] for name, values in groups.items()}
    baseline = evaluate(gate, validation, device, baseline=True)
    source_files = ["floorplan_backend/adaptation_v2/" + name for name in ("train.py", "features.py", "source_data.py")]
    source_files += ["floorplan_backend/gate_learning/" + name for name in ("cache.py", "model.py")]
    record = {"arm": arm, "startedAtUtc": datetime.now(timezone.utc).isoformat(),
              "protocolSha256": sha(protocol_path), "manifestSha256": sha(STUDY / "manifest.json"),
              "sources": {name: sha(ROOT / name) for name in source_files},
              "runtime": runtime(), "testLabelsUsed": False, "testImagesLoaded": False,
              "trainingIds": [s["id"] for s, _ in training],
              "validationIds": [s["id"] for s, _ in validation],
              "baselineValidation": baseline, "epochs": [],
              "parameterCounts": {name: sum(p.numel() for p in values) for name, values in groups.items()}}
    write(run / "setup.json", {k: v for k, v in record.items() if k != "epochs"})
    print({"arm": arm, "baselineValidation": baseline["aggregate"]}, flush=True)
    best_overall = -float("inf")
    selected = None
    started = time.perf_counter()
    rng = random.Random(protocol["seed"])
    for stage in ("gate", "joint"):
        if stage == "joint":
            state = torch.load(run / "gate/best.pt", map_location=device, weights_only=True)
            gate.load_state_dict(state["state"], strict=True)
        gate.configure(stage)
        path = run / stage
        path.mkdir()
        config = protocol["training"][stage]
        if stage == "gate":
            optimizer = torch.optim.AdamW(gate.fusion.parameters(), lr=config["learningRate"], weight_decay=.0001)
        else:
            optimizer = torch.optim.AdamW([
                {"params": gate.fusion.parameters(), "lr": config["fusionLearningRate"]},
                {"params": gate.native.parameters(), "lr": config["nativeLearningRate"]}], weight_decay=.0001)
        best_stage = -float("inf")
        for epoch in range(1, config["epochs"] + 1):
            gate.train()
            order = list(range(len(training)))
            rng.shuffle(order)
            losses, gradient_norms = [], {key: [] for key in groups}
            for index in order:
                sample, cached = training[index]
                truth = {key: value.to(device) for key, value in truth_cache[sample["id"]].items()}
                batch = to_device(cached, device)
                optimizer.zero_grad(set_to_none=True)
                prediction = gate(batch)
                loss, components = supervised_loss(prediction, truth, joint=stage == "joint")
                wall_anchor, junction_anchor = anchor_loss(prediction, truth, batch)
                if arm == "anchored":
                    loss = loss + protocol["anchor"]["wallCoefficient"] * wall_anchor + protocol["anchor"]["junctionCoefficient"] * junction_anchor
                components.update(anchorWall=float(wall_anchor.detach()), anchorJunction=float(junction_anchor.detach()))
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite supervised loss")
                loss.backward()
                for name, parameters in groups.items():
                    values = [p.grad.detach().square().sum() for p in parameters if p.grad is not None]
                    gradient_norms[name].append(float(torch.stack(values).sum().sqrt()) if values else 0.)
                torch.nn.utils.clip_grad_norm_([p for p in gate.parameters() if p.requires_grad], 5, error_if_nonfinite=True)
                optimizer.step()
                losses.append({"total": float(loss.detach()), **components})
            measured = evaluate(gate, validation, device)
            selection_score = score(measured["aggregate"], baseline["aggregate"])
            row = {"stage": stage, "epoch": epoch, "meanLoss": {k: float(np.mean([r[k] for r in losses])) for k in losses[0]},
                   "meanGradientL2": {k: float(np.mean(v)) for k, v in gradient_norms.items()},
                   "validation": measured["aggregate"], "selectionScore": selection_score,
                   "elapsedSeconds": time.perf_counter() - started}
            record["epochs"].append(row)
            state = {"schemaVersion": 2, "arm": arm, "stage": stage, "epoch": epoch,
                     "state": {k: v.detach().cpu() for k, v in gate.state_dict().items()},
                     "protocolSha256": record["protocolSha256"], "manifestSha256": record["manifestSha256"],
                     "sources": record["sources"], "selectionScore": selection_score}
            if selection_score > best_stage:
                best_stage = selection_score
                torch.save(state, path / "best.pt")
                write(path / "best_validation.json", measured)
            if selection_score > best_overall:
                best_overall = selection_score
                torch.save(state, run / "selected.pt")
                write(run / "selected_validation.json", measured)
                selected = {"stage": stage, "epoch": epoch, "score": selection_score, "validation": measured["aggregate"]}
            record["selected"] = selected
            write(run / "training.json", record)
            print({"arm": arm, **row, "selected": selected}, flush=True)
    selected_state = torch.load(run / "selected.pt", map_location=device, weights_only=True)
    gate.load_state_dict(selected_state["state"], strict=True)
    record["selectedParameterAbsoluteDelta"] = {name: sum(float((p.detach().cpu() - old).abs().sum())
        for p, old in zip(values, initial[name])) for name, values in groups.items()}
    record.update(finishedAtUtc=datetime.now(timezone.utc).isoformat(),
                  seconds=time.perf_counter() - started, selectedCheckpointSha256=sha(run / "selected.pt"),
                  maxGpuAllocatedBytes=torch.cuda.max_memory_allocated())
    write(run / "training.json", record)
    write(STUDY / (arm + "_training.json"), record)
    print({"finished": arm, "selected": selected, "checkpointSha256": record["selectedCheckpointSha256"]}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("data_aligned", "anchored"), required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    train(args.arm, args.device)
