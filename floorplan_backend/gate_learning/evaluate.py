"""Lock validation-selected weights, then measure the same untouched test cohort."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from .cache import model, ensure, to_device, apply_prediction, unpack_evidence, final_decode, source_binding
from .data import ROOT, WORK, STUDY, sha, read, write, prepare
from .model import GateModel
from .train import evaluate, summarize, runtime


def study_sources():
    names = ("data", "model", "cache", "train", "evaluate")
    from ..evaluate_centerline import source_hashes
    frozen_decoder = source_hashes()
    frozen_decoder["floorplan_backend/final_profile.json"] = sha(ROOT / "floorplan_backend/final_profile.json")
    return {**source_binding(), **frozen_decoder, **{f"floorplan_backend/gate_learning/{name}.py":
                                  sha(ROOT / f"floorplan_backend/gate_learning/{name}.py") for name in names}}


def freeze(run_id):
    from ..final_model import load_final_profile
    load_final_profile()
    destination = STUDY / "selection.json"
    if destination.exists():
        raise ValueError("Preserve the existing frozen selection")
    arms = {}
    for stage in ("gate", "joint"):
        path = WORK / "runs" / run_id / stage
        record = read(path / "training.json")
        if record["testLabelsUsed"] or record["protocolSha256"] != sha(STUDY / "protocol.json"):
            raise ValueError("Invalid training selection")
        if record["selectedCheckpointSha256"] != sha(path / "best.pt"):
            raise ValueError("Selected checkpoint changed")
        arms[stage] = {"checkpoint": (path / "best.pt").relative_to(WORK).as_posix(),
                       "sha256": sha(path / "best.pt"), "epoch": record["bestEpoch"],
                       "validation": record["bestValidation"],
                       "trainingRecordSha256": sha(path / "training.json")}
    selection = {"frozenAtUtc": datetime.now(timezone.utc).isoformat(), "runId": run_id,
                 "manifestSha256": sha(STUDY / "manifest.json"), "protocolSha256": sha(STUDY / "protocol.json"),
                 "sourceSha256": study_sources(), "arms": arms, "testLabelsUsed": False,
                 "scope": "Both epochs and all code locked before test scoring. No test-driven hyperparameter changes."}
    write(destination, selection)
    print(json.dumps(selection, indent=2))


def verify_selection():
    frozen = read(STUDY / "selection.json")
    for key, name in (("manifestSha256", "manifest.json"), ("protocolSha256", "protocol.json")):
        if frozen[key] != sha(STUDY / name):
            raise ValueError("Frozen study record changed")
    if frozen["sourceSha256"] != study_sources():
        raise ValueError("Frozen model/evaluation source changed")
    for record in frozen["arms"].values():
        if sha(WORK / record["checkpoint"]) != record["sha256"]:
            raise ValueError("Selected weights changed")
    return frozen


def paired(report):
    output = {}
    keys = ("wall", "centerline", "junction")
    def measures(row):
        m = row["metrics"]
        return (m["wallIoU"], m["structure"]["0.01"]["centerline"]["f1"],
                m["structure"]["0.01"]["junctions"]["f1"])
    for arm in ("gate", "joint"):
        before, after = report["arms"]["pretrained"]["rows"], report["arms"][arm]["rows"]
        assert [r["id"] for r in before] == [r["id"] for r in after]
        deltas = np.array([np.array(measures(a)) - np.array(measures(b)) for b, a in zip(before, after)])
        indices = np.random.default_rng(2039).integers(0, len(before), (2000, len(before)))
        intervals = np.quantile(deltas[indices].mean(axis=1), [.025, .975], axis=0)
        output[arm] = {key: {"meanImageDelta": float(deltas[:, index].mean()),
                            "wins": int((deltas[:, index] > 1e-12).sum()),
                            "ties": int((np.abs(deltas[:, index]) <= 1e-12).sum()),
                            "losses": int((deltas[:, index] < -1e-12).sum()),
                            "descriptiveBootstrap95": intervals[:, index].tolist()}
                       for index, key in enumerate(keys)}
    return output


def run_test(device="cuda"):
    frozen = verify_selection()
    destination = STUDY / "test_results.json"
    journal = WORK / "runs" / frozen["runId"] / "test_started.json"
    if destination.exists() or journal.exists():
        raise ValueError("Test scoring is already recorded; preserve it")
    write(journal, {"startedAtUtc": datetime.now(timezone.utc).isoformat(), "selectionSha256": sha(STUDY / "selection.json")})
    examples = [(sample, ensure(sample, device)) for sample in prepare()["samples"] if sample["partition"] == "test"]
    cubi, hawp = model(device)
    torch.manual_seed(2039)
    gate = GateModel(cubi, hawp).to(device).eval()
    report = {"schemaVersion": 1, "selectionSha256": sha(STUDY / "selection.json"),
              "runtime": runtime(), "imageOrder": [sample["id"] for sample, _ in examples],
              "scope": read(STUDY / "manifest.json")["limitations"], "arms": {}}
    report["arms"]["pretrained"] = evaluate(gate, examples, device, baseline=True, allow_test=True)
    for stage in ("gate", "joint"):
        checkpoint = torch.load(WORK / frozen["arms"][stage]["checkpoint"], map_location=device, weights_only=True)
        gate.load_state_dict(checkpoint["state"], strict=True)
        report["arms"][stage] = evaluate(gate, examples, device, allow_test=True)
        print(json.dumps({"arm": stage, **report["arms"][stage]["aggregate"]}), flush=True)
    report["pairedAgainstPretrained"] = paired(report)
    report["finishedAtUtc"] = datetime.now(timezone.utc).isoformat()
    report["publicModelPromotion"] = False
    report["interpretation"] = "Single-seed 64-image adaptation pilot on corrected/resized SKv4 targets. All three arms share the exact same scans, pretrained features, openings and graph decoder. Sparse HAWP verification remains frozen. Do not compare these numbers directly with original-SVG evaluation."
    write(destination, report)
    # Export masks for an offline comparison viewer; representative indices are
    # fixed first three manifest test items, not selected using metric changes.
    output = WORK / "runs" / frozen["runId"] / "test_masks"
    output.mkdir()
    for stage in ("pretrained", "gate", "joint"):
        if stage != "pretrained":
            checkpoint = torch.load(WORK / frozen["arms"][stage]["checkpoint"], map_location=device, weights_only=True)
            gate.load_state_dict(checkpoint["state"], strict=True)
        for sample, cached in examples:
            if stage == "pretrained":
                decoded = unpack_evidence(cached["baselineDecoded"])
            else:
                with torch.no_grad():
                    prediction = gate(to_device(cached, device))
                with Image.open(WORK / sample["image"]) as source:
                    decoded = final_decode(apply_prediction(cached, prediction), source.convert("RGB"))
            np.savez_compressed(output / (sample["id"] + "_" + stage + ".npz"),
                                room_mask=decoded["room_mask"], icon_mask=decoded["icon_mask"])
    print(json.dumps({arm: result["aggregate"] for arm, result in report["arms"].items()}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "test"))
    parser.add_argument("--run-id", default="pilot_v1")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.run_id)
    else:
        run_test(args.device)


if __name__ == "__main__":
    main()
