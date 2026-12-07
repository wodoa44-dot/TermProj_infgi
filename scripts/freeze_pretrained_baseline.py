"""Preserve the exact pre-fine-tuning browser and reproducible source identity.

This is a packaging/integrity operation, not training. The reference contains
official pretrained CubiCasa/HAWP outputs and the existing rule-based decoder.
Existing different snapshots are never overwritten by this script.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SOURCE_COMMIT = "196eef1d19c30df2a40340f46886ca9f3636e550"
SNAPSHOT = "RoomPlannerPretrained.html"
MANIFEST = "docs/pretrained_baseline_v1.json"


def committed_bytes(relative):
    """Read the pinned Git object, independent of future working-tree changes."""
    return subprocess.check_output(["git", "-C", str(ROOT), "show", SOURCE_COMMIT + ":" + relative])


def identity(payload):
    return {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def build_manifest():
    """Record the pretrained weights, fixed metrics and comparison limitations."""
    paths = ["RoomPlanner.html", "dist/data/final_samples.json", "floorplan_backend/final_profile.json",
             "floorplan_backend/final_model.py", "docs/centerline_improvement/manifest.json",
             "docs/centerline_improvement/regression.json", "docs/centerline_improvement/decision.json",
             "dist/optimizer.js", "dist/styles.css", "dist/operation-ui.js", "requirements.txt",
             "requirements-windows.txt"]
    payloads = {path: committed_bytes(path) for path in paths}
    samples = json.loads(payloads["dist/data/final_samples.json"])
    profile = json.loads(payloads["floorplan_backend/final_profile.json"])
    regression = json.loads(payloads["docs/centerline_improvement/regression.json"])
    result = regression["aggregate"]["graph_guarded/combined/d9/separate/two0"]
    return {"schemaVersion": 1, "baselineId": "pretrained-baseline-v1", "sourceCommit": SOURCE_COMMIT,
            "snapshot": {"path": SNAPSHOT, **identity(payloads["RoomPlanner.html"]), "byteIdenticalToSource": True},
            "additionalTrainingPerformed": False, "learnedGatePresent": False,
            "usesOfficialPretrainedWeights": True, "checkpoints": profile["checkpoints"],
            "semanticProfile": profile["semanticProfile"], "decoderProfile": profile["decoderProfile"],
            "fusionMethod": "Existing graph-guarded rule-based ensemble; no learned fusion gate",
            "sourceFiles": {path: identity(payload) for path, payload in payloads.items()},
            "sampleRuntimeDownloads": 0, "browserNeuralInference": False,
            "liveInferenceScope": "Embedded samples and browser code are frozen. An independently connected service runs its own version. For new-image baseline inference, run the source at this pinned commit or the pretrained-baseline-v1 Git tag in a separate service.",
            "samples": [{"id": sample["id"], "imageSha256": sample["imageSha256"],
                         "wallShapes": len(sample["walls"])} for sample in samples["samples"]],
            "regression": {"imageCount": result["imageCount"], "wallIoU": result["wallIoU"],
                           "centerlineF1": result["centerlineF1"], "junctionF1": result["junctionF1"],
                           "scope": "Historical 20-image reused-test regression, not an unseen benchmark. Preserve as regression only; reserve untouched data for a future training comparison."}}


def write_or_verify(path, payload):
    """Never replace a preserved baseline with a different build."""
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError("The frozen baseline differs; preserve it: " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def main():
    record = build_manifest()
    write_or_verify(ROOT / SNAPSHOT, committed_bytes("RoomPlanner.html"))
    write_or_verify(ROOT / MANIFEST, (json.dumps(record, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({"baselineId": record["baselineId"], "sourceCommit": SOURCE_COMMIT,
                      "snapshot": record["snapshot"], "additionalTrainingPerformed": False}, indent=2))


if __name__ == "__main__":
    main()
