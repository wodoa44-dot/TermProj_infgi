"""Train two predeclared supervised pilot arms; select on validation only."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import random
import time
import numpy as np
from PIL import Image
import torch
from .data import prepare, read, write, sha, ROOT, WORK, STUDY
from .cache import model, ensure, to_device, targets, apply_prediction, unpack_evidence, final_decode
from .model import GateModel, supervised_loss
from ..structure_metrics import assess_masks


def runtime():
    return {"torch": str(torch.__version__), "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0),
            "matmulAllowTF32": torch.backends.cuda.matmul.allow_tf32,
            "cudnnAllowTF32": torch.backends.cudnn.allow_tf32,
            "cudnnBenchmark": torch.backends.cudnn.benchmark,
            "cudnnDeterministic": torch.backends.cudnn.deterministic,
            "threads": torch.get_num_threads()}


def summarize(rows):
    def average(key):
        return float(np.mean([row[key] for row in rows if row[key] is not None]))
    compact = [{"wall": row["metrics"]["wallIoU"],
                "centerline": row["metrics"]["structure"]["0.01"]["centerline"]["f1"],
                "junction": row["metrics"]["structure"]["0.01"]["junctions"]["f1"]} for row in rows]
    result = {key: float(np.mean([row[key] for row in compact if row[key] is not None]))
              for key in ("wall", "centerline", "junction")}
    intersection = sum(row["metrics"]["wallIntersection"] for row in rows)
    union = sum(row["metrics"]["wallUnion"] for row in rows)
    result.update(pooledWallIoU=intersection / union if union else None,
                  validationScore=.4 * result["wall"] + .35 * result["centerline"] + .25 * result["junction"],
                  openingMasksUnchanged=all(row["metrics"]["doorAndWindowMasksUnchanged"] for row in rows),
                  newWallInPredictedOpenings=sum(row["metrics"]["newWallPixelsInsidePredictedOpenings"] for row in rows))
    return result


def evaluate(gate, examples, device="cuda", baseline=False, allow_test=False):
    gate.eval()
    rows = []
    for sample, cached in examples:
        _, (truth_rooms, truth_icons) = targets(sample, cached, device, allow_test=allow_test)
        started = time.perf_counter()
        if baseline:
            decoded = unpack_evidence(cached["baselineDecoded"])
            gates = None
        else:
            with torch.no_grad():
                prediction = gate(to_device(cached, device))
            evidence = apply_prediction(cached, prediction)
            with Image.open(WORK / sample["image"]) as source:
                decoded = final_decode(evidence, source.convert("RGB"))
            gates = prediction["gates"].mean((0, 2, 3)).cpu().tolist()
        reference = unpack_evidence(cached["evidence"])
        measured = assess_masks(decoded["room_mask"], decoded["icon_mask"], truth_rooms, truth_icons,
                                reference["metadata"]["workSize"], reference)
        rows.append({"id": sample["id"], "metrics": measured, "gateMeans": gates,
                     "decodeAndHeadSeconds": time.perf_counter() - started})
    return {"aggregate": summarize(rows), "rows": rows}


def group_parameters(gate):
    return {"cubi": list(gate.native.cubi_output.parameters()) + list(gate.native.cubi_upsample.parameters()),
            "hawp": list(gate.native.hawp_lines.parameters()) + list(gate.native.hawp_junctions.parameters()),
            "gate": list(gate.fusion.parameters())}


def train(stage, run_id, device="cuda"):
    protocol_path = STUDY / "protocol.json"
    protocol = read(protocol_path)
    if sha(STUDY / "manifest.json") != protocol["manifestSha256"]:
        raise ValueError("Frozen cohort differs")
    path = WORK / "runs" / run_id / stage
    if path.exists():
        raise ValueError("Preserve previous runs; use a new run identifier")
    path.mkdir(parents=True)
    torch.manual_seed(protocol["seed"])
    np.random.seed(protocol["seed"])
    random.seed(protocol["seed"])
    manifest = prepare()
    # No test item is loaded by this training function.
    training = [(sample, ensure(sample, device)) for sample in manifest["samples"] if sample["partition"] == "train"]
    validation = [(sample, ensure(sample, device)) for sample in manifest["samples"] if sample["partition"] == "validation"]
    cubi, hawp = model(device)
    gate = GateModel(cubi, hawp).to(device)
    start_checkpoint = None
    if stage == "joint":
        start_checkpoint = WORK / "runs" / run_id / "gate/best.pt"
        frozen = torch.load(start_checkpoint, map_location=device, weights_only=True)
        if frozen["protocolSha256"] != sha(protocol_path):
            raise ValueError("Gate protocol changed before joint training")
        gate.load_state_dict(frozen["state"], strict=True)
    gate.configure(stage)
    groups = group_parameters(gate)
    initial_parameters = {key: [p.detach().cpu().clone() for p in values] for key, values in groups.items()}
    config = protocol["training"][stage]
    if stage == "gate":
        optimizer = torch.optim.AdamW(gate.fusion.parameters(), lr=config["learningRate"], weight_decay=config["weightDecay"])
    else:
        optimizer = torch.optim.AdamW([
            {"params": gate.fusion.parameters(), "lr": config["fusionLearningRate"]},
            {"params": gate.native.parameters(), "lr": config["nativeLearningRate"]}], weight_decay=config["weightDecay"])
    record = {"stage": stage, "runId": run_id, "startedAtUtc": datetime.now(timezone.utc).isoformat(),
              "protocolSha256": sha(protocol_path), "manifestSha256": sha(STUDY / "manifest.json"),
              "modelSourceSha256": sha(ROOT / "floorplan_backend/gate_learning/model.py"),
              "runtime": runtime(), "trainingIds": [s["id"] for s, _ in training],
              "validationIds": [s["id"] for s, _ in validation], "testLabelsUsed": False,
              "startCheckpointSha256": sha(start_checkpoint) if start_checkpoint else None,
              "parameterCounts": {key: sum(p.numel() for p in values) for key, values in groups.items()},
              "initialValidation": evaluate(gate, validation, device)["aggregate"], "epochs": []}
    write(path / "setup.json", {key: value for key, value in record.items() if key != "epochs"})
    print(json.dumps({"stage": stage, "initialValidation": record["initialValidation"]}), flush=True)
    best_score = -float("inf")
    rng = random.Random(protocol["seed"])
    started = time.perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        gate.train()
        order = list(range(len(training)))
        rng.shuffle(order)
        loss_rows, grad_norms = [], {key: [] for key in groups}
        for index in order:
            sample, cached = training[index]
            optimizer.zero_grad(set_to_none=True)
            truth, _ = targets(sample, cached, device)
            prediction = gate(to_device(cached, device))
            loss, components = supervised_loss(prediction, truth, joint=stage == "joint")
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            for name, parameters in groups.items():
                squares = [p.grad.detach().square().sum() for p in parameters if p.grad is not None]
                norm = float(torch.stack(squares).sum().sqrt()) if squares else 0.
                grad_norms[name].append(norm)
            torch.nn.utils.clip_grad_norm_([p for p in gate.parameters() if p.requires_grad],
                                          protocol["training"]["gradientClipNorm"], error_if_nonfinite=True)
            optimizer.step()
            loss_rows.append({"total": float(loss.detach()), **components})
        measured = evaluate(gate, validation, device)
        summary = measured["aggregate"]
        epoch_record = {"epoch": epoch, "meanLoss": {key: float(np.mean([item[key] for item in loss_rows]))
                                                    for key in loss_rows[0]},
                        "meanGradientL2": {key: float(np.mean(values)) for key, values in grad_norms.items()},
                        "validation": summary, "elapsedSeconds": time.perf_counter() - started}
        record["epochs"].append(epoch_record)
        if summary["validationScore"] > best_score:
            best_score = summary["validationScore"]
            state = {key: value.detach().cpu() for key, value in gate.state_dict().items()}
            checkpoint = {"schemaVersion": 1, "stage": stage, "epoch": epoch, "state": state,
                          "protocolSha256": sha(protocol_path), "manifestSha256": sha(STUDY / "manifest.json"),
                          "modelSourceSha256": record["modelSourceSha256"], "validationScore": best_score}
            torch.save(checkpoint, path / "best.pt")
            write(path / "best_validation.json", measured)
            record["bestEpoch"] = epoch
            record["bestValidation"] = summary
        write(path / "training.json", record)
        print(json.dumps({"stage": stage, **epoch_record, "bestEpoch": record["bestEpoch"]}), flush=True)
    best = torch.load(path / "best.pt", map_location=device, weights_only=True)
    gate.load_state_dict(best["state"], strict=True)
    record["selectedParameterAbsoluteDelta"] = {
        key: sum(float((p.detach().cpu() - old).abs().sum()) for p, old in zip(values, initial_parameters[key]))
        for key, values in groups.items()}
    if record["selectedParameterAbsoluteDelta"]["gate"] <= 0:
        raise ValueError("Gate did not learn")
    if stage == "gate" and any(record["selectedParameterAbsoluteDelta"][key] != 0 for key in ("cubi", "hawp")):
        raise ValueError("Gate-only training changed native heads")
    if stage == "joint" and any(record["selectedParameterAbsoluteDelta"][key] <= 0 for key in ("cubi", "hawp")):
        raise ValueError("A native head group did not learn")
    record.update(finishedAtUtc=datetime.now(timezone.utc).isoformat(), seconds=time.perf_counter() - started,
                  selectedCheckpointSha256=sha(path / "best.pt"),
                  maxGpuAllocatedBytes=torch.cuda.max_memory_allocated())
    write(path / "training.json", record)
    write(STUDY / (stage + "_training.json"), record)
    print(json.dumps({"stage": stage, "bestEpoch": record["bestEpoch"],
                      "bestValidation": record["bestValidation"], "checkpointSha256": record["selectedCheckpointSha256"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("gate", "joint"), required=True)
    parser.add_argument("--run-id", default="pilot_v1")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    train(args.stage, args.run_id, args.device)


if __name__ == "__main__":
    main()
