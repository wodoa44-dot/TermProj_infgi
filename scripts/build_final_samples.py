"""Embed fresh, source-bound final ensemble predictions for the three app plans.

Developer build only: execute both prepared official networks, retain image/data
provenance, and leave all historical evaluation manifests and decisions intact.
The browser consumes these results without downloading or executing a network.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from floorplan_backend.final_model import analyze_final, load_final_profile, verify_assets
from floorplan_backend.evaluate_centerline import source_hashes


def digest(path):
    """Bind exact artifact bytes; neural decoder sources use their existing LF map."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def geometry(features):
    """Compare all rings while allowing source-only names/IDs to remain intact."""
    return [(item["polygon"], item.get("holes", [])) for item in features]


def build():
    """Generate final walls from actual inference; never synthesize predictions."""
    profile, decision = load_final_profile()
    assets = verify_assets()
    original_path = ROOT / "dist/data/floorplans.json"
    original = json.loads(original_path.read_text(encoding="utf-8"))
    frozen = json.loads((ROOT / "dist/data/fragment_samples.json").read_text(encoding="utf-8"))
    candidates = {sample["id"]: sample for sample in frozen["samples"]}
    samples, executions = [], []
    model = None
    for source in original["samples"]:
        image = ROOT / "dist" / source["image"]
        result = analyze_final(image, sample_id=source["id"], image_url=source["image"])
        plan = result["sample"]
        if plan["walls"] != candidates[source["id"]]["graph_guarded"]["walls"]:
            raise ValueError("Fresh final walls differ from frozen evaluated output: " + source["id"])
        for name in ("rooms", "doors", "windows", "fixtures"):
            if geometry(plan[name]) != geometry(source[name]):
                raise ValueError("The final model changed non-Wall geometry: " + name)
        # Retain the original source image/annotation attribution and app names.
        sample = deepcopy(source)
        for name in ("evaluation", "historicalBaselineEvaluation", "masks", "geometryCleanup"):
            sample.pop(name, None)
        sample.update({"walls": plan["walls"], "structure": plan["structure"],
                       "finalModelSelection": plan["finalModelSelection"],
                       "geometrySource": plan["geometrySource"], "note": plan["note"],
                       "referenceWallGeometry": result["reference"],
                       "imageSha256": result["execution"]["imageSha256"]})
        samples.append(sample)
        executions.append({"id": source["id"], "walls": len(sample["walls"]),
                           "frozenCandidateExactlyMatched": True, "nonWallGeometryUnchanged": True,
                           **result["execution"]})
        model = {**result["model"], "status": "precomputed",
                 "recognitionMethod": "Final CubiCasa + HAWPv3 ensemble with graph-guarded short-wall recovery",
                 "note": "Actual pretrained final predictions embedded for offline use; no browser neural inference or new training."}
        print(json.dumps(executions[-1]), flush=True)
    release = {"modelId": profile["modelId"], "activeGeometryMethod": "graph_guarded",
               "selectionPolicy": profile["selectionPolicy"],
               "originalDeploymentGatesPassed": decision["eligible"],
               "originalManifestSha256": digest(original_path), "finalProfileSha256": digest(ROOT / "floorplan_backend/final_profile.json"),
               "decoderSourceSha256": source_hashes(),
               "entryPointSha256": digest(ROOT / "floorplan_backend/final_model.py"),
               "checkpoints": assets["checkpoints"], "executions": executions,
               "sampleRuntimeDownloads": 0, "browserNeuralInference": False,
               "newImageInference": "Optional local API, model_profile=final, both prepared official weights",
               "generatedAtUtc": datetime.now(timezone.utc).isoformat()}
    output = {"schemaVersion": 1, "model": model, "dataset": deepcopy(original.get("dataset")),
              "release": release, "samples": samples}
    destination = ROOT / "dist/data/final_samples.json"
    destination.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"file": destination.relative_to(ROOT).as_posix(), "bytes": destination.stat().st_size,
                      "sha256": digest(destination), "sampleCount": len(samples)}), flush=True)


if __name__ == "__main__":
    build()
