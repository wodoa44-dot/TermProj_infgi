"""Compare real line/junction fusion with the same masks, SVGs and metrics.

Development selects parameters. A source-bound selection must exist before
reused-test regression. Every image, including empty detections, remains counted.
Outputs are append-only evidence and existing reports are never overwritten.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np

from .evaluate import load_ground_truth, load_manifest, sha256_file
from .structure_evidence import cached_evidence, canonical_sha, evidence_sources
from .structure_decoder import decode_structure, plan_from_structure
from .structure_metrics import assess_masks

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "docs/structure_improvement"


def source_hashes():
    names = ["floorplan_backend/structure_decoder.py", "floorplan_backend/structure_metrics.py",
             "floorplan_backend/evaluate_structure.py", "floorplan_backend/evaluate.py",
             "floorplan_backend/geometry_cleanup.py",
             "floorplan_backend/vendor/CubiCasa5k/floortrans/post_prosessing.py"]
    return {**evidence_sources(), **{name: canonical_sha(ROOT / name) for name in names}}


def profiles():
    return [{"junction_threshold": junction, "line_support": support}
            for junction, support in itertools.product((0.25, 0.4, 0.55), (0.55, 0.7, 0.85))]


def identifier(method, profile):
    return method if profile is None else f"{method}/j{profile['junction_threshold']}/s{profile['line_support']}"


def aggregate(rows):
    """Keep all denominators; macro structural values average images only."""
    grouped = {}
    for row in rows:
        grouped.setdefault(row["profileId"], []).append(row)
    result = {}
    for key, records in grouped.items():
        measures = [record["metrics"] for record in records]
        mean = lambda values: float(np.mean([value for value in values if value is not None])) if any(value is not None for value in values) else None
        intersection = sum(metric["wallIntersection"] for metric in measures)
        union = sum(metric["wallUnion"] for metric in measures)
        result[key] = {
            "method": records[0]["method"], "profile": records[0]["profile"],
            "imageCount": len(records), "wallIoU": intersection / union if union else None,
            "meanWallIoU": mean([metric["wallIoU"] for metric in measures]),
            "centerlineF1": mean([metric["structure"]["0.01"]["centerline"]["f1"] for metric in measures]),
            "junctionF1": mean([metric["structure"]["0.01"]["junctions"]["f1"] for metric in measures]),
            "spuriousConnectionPairs": sum(metric["structure"]["0.01"]["connectivity"]["spuriousPairs"] for metric in measures),
            "missedConnectionPairs": sum(metric["structure"]["0.01"]["connectivity"]["missedPairs"] for metric in measures),
            "allOpeningMasksUnchanged": all(metric.get("doorAndWindowMasksUnchanged", True) for metric in measures),
            "newWallPixelsInsidePredictedOpenings": sum(metric.get("newWallPixelsInsidePredictedOpenings", 0) for metric in measures),
            "wallPixelsInsideTrueOpenings": sum(metric["wallPixelsInsideTrueOpenings"] for metric in measures),
            "medianDecodeSeconds": float(np.median([record["decodeSeconds"] for record in records])),
            "addedWallPixels": sum(record.get("graphCounts", {}).get("addedWallPixels", 0) for record in records),
            "removedWallPixels": sum(record.get("graphCounts", {}).get("removedWallPixels", 0) for record in records),
            "acceptedHawpLines": sum(record.get("graphCounts", {}).get("acceptedHawpLines", 0) for record in records),
        }
    return result


def gates(candidate, baseline, protocol):
    rules = protocol["promotion"]
    return {"wallIoUWithinBudget": candidate["wallIoU"] - baseline["wallIoU"] >= rules["wallIoUMinDelta"],
            "centerlineGain": candidate["centerlineF1"] - baseline["centerlineF1"] >= rules["centerlineF1MinDelta"],
            "junctionWithinBudget": candidate["junctionF1"] - baseline["junctionF1"] >= rules["junctionF1MinDelta"],
            "openingMasksUnchanged": candidate["allOpeningMasksUnchanged"],
            "noNewWallInsidePredictedOpenings": candidate["newWallPixelsInsidePredictedOpenings"] == 0}


def select_parameters(report, output):
    """Freeze the best development candidate per arm before test evaluation."""
    if output.exists():
        raise ValueError("Selection already exists; preserve it and use a new experiment")
    protocol = json.loads((DIRECTORY / "protocol.json").read_text(encoding="utf-8"))
    baseline = report["aggregate"]["baseline"]
    chosen = {}
    for method in ("junction", "ensemble"):
        options = [value for value in report["aggregate"].values() if value["method"] == method]
        ranked = sorted(options, key=lambda value: (
            all(gates(value, baseline, protocol).values()), value["centerlineF1"],
            value["junctionF1"], value["wallIoU"]), reverse=True)
        selected = ranked[0]
        chosen[method] = {"profile": selected["profile"],
                          "developmentGates": gates(selected, baseline, protocol),
                          "developmentMetrics": selected}
    result = {"schemaVersion": 1, "partition": "development",
              "frozenAtUtc": datetime.now(timezone.utc).isoformat(),
              "developmentReportSha256": sha256_file(output.parent / "development.json"),
              "manifestSha256": report["manifestSha256"], "protocolSha256": report["protocolSha256"],
              "sourceSha256": report["sourceSha256"], "selected": chosen,
              "scope": "Development-only parameter selection. Failed gates remain failed; test is measured regardless and cannot silently promote a failed candidate."}
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


def run(partition, output, cache_directory):
    if output.exists():
        raise ValueError("Output already exists; choose a new result filename")
    hashes = source_hashes()
    manifest, samples = load_manifest(DIRECTORY / "manifest.json", ROOT / "floorplan_backend/data/evaluation", partition)
    protocol = json.loads((DIRECTORY / "protocol.json").read_text(encoding="utf-8"))
    selection = None
    if partition == "holdout":
        selection = json.loads((DIRECTORY / "selection.json").read_text(encoding="utf-8"))
        if selection["sourceSha256"] != hashes or selection["developmentReportSha256"] != sha256_file(DIRECTORY / "development.json"):
            raise ValueError("Frozen development source/result bindings changed")
    rows, model_records = [], []
    output.parent.mkdir(parents=True, exist_ok=True)
    journal = output.with_suffix(".ndjson")
    if journal.exists():
        raise ValueError("A progress journal already exists; preserve it and choose a new path")
    journal.touch()
    for sample in samples:
        image_path = ROOT / "floorplan_backend/data/evaluation" / sample["image"]
        evidence = cached_evidence(image_path, cache_directory)
        height, width = evidence["room_mask"].shape
        truth_rooms, truth_icons = load_ground_truth(
            ROOT / "floorplan_backend/data/evaluation" / sample["annotation"], height, width)
        cases = [("baseline", None)]
        for method in ("junction", "ensemble"):
            cases += [(method, profile) for profile in (profiles() if selection is None else [selection["selected"][method]["profile"]])]
        for method, profile in cases:
            started = time.perf_counter()
            result = evidence if method == "baseline" else decode_structure(evidence, **profile, ensemble=method == "ensemble")
            decode_seconds = time.perf_counter() - started
            measured = assess_masks(result["room_mask"], result["icon_mask"], truth_rooms, truth_icons,
                                    evidence["metadata"]["workSize"], evidence)
            row = {"id": sample["id"], "imageSha256": sample["image_sha256"],
                   "annotationSha256": sample["annotation_sha256"], "method": method,
                   "profileId": identifier(method, profile), "profile": profile,
                   "decodeSeconds": decode_seconds, "metrics": measured}
            if method != "baseline":
                row["graphCounts"] = {key: result["graph"][key] for key in
                                      ("addedWallPixels", "removedWallPixels", "rawHawpLines", "acceptedHawpLines")}
                row["graphCounts"].update({"junctions": len(result["graph"]["junctions"]),
                                          "lines": len(result["graph"]["lines"]),
                                          "openingPoints": len(result["graph"]["openingPoints"])})
            rows.append(row)
            with journal.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        model_records.append({"id": sample["id"], "metadata": evidence["metadata"],
                              "hawp": {key: value for key, value in evidence["hawp"].items() if key != "lines"},
                              "modelCacheReused": evidence["cacheReused"]})
        print(json.dumps({"partition": partition, "image": sample["id"], "completed": len(model_records),
                          "total": len(samples), "profilesPerImage": len(cases)}), flush=True)
    if hashes != source_hashes():
        raise ValueError("Measured sources changed during the run; journal preserved")
    report = {"schemaVersion": 1, "partition": partition,
              "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
              "manifestSha256": sha256_file(DIRECTORY / "manifest.json"),
              "protocolSha256": sha256_file(DIRECTORY / "protocol.json"), "sourceSha256": hashes,
              "imageCount": len(samples), "aggregate": aggregate(rows), "rows": rows,
              "modelRecords": model_records,
              "scope": "Controlled model-output fusion with unchanged pretrained weights. Reused test images are not a newly unseen benchmark. Timings report shared inference components and actual decode calls separately."}
    if selection is not None:
        report["selectionSha256"] = sha256_file(DIRECTORY / "selection.json")
        baseline = report["aggregate"]["baseline"]
        report["promotion"] = {method: {"conditions": gates(report["aggregate"][identifier(method, selection["selected"][method]["profile"])], baseline, protocol)}
                               for method in ("junction", "ensemble")}
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    if partition == "development":
        select_parameters(report, output.parent / "selection.json")
    print(json.dumps({"output": str(output), "images": len(samples), "complete": True}), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", choices=("development", "holdout"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/structure-evidence")
    arguments = parser.parse_args()
    run(arguments.partition, arguments.output, arguments.cache_dir)
