"""Measure new topology repair and independent HAWP-only on frozen images.

Development selects four repair profiles and three HAWP score thresholds.
Only the source-bound frozen choice is measured in reused-test regression.
Existing model, first-experiment sources and result files remain untouched.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageOps

from .evaluate import load_ground_truth, load_manifest, sha256_file
from .evaluate_structure import aggregate, gates, source_hashes as previous_sources
from .structure_evidence import cached_evidence, canonical_sha
from .structure_decoder import decode_structure
from .structure_metrics import assess_masks
from .topology_decoder import decode_topology, decode_hawp_only

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "docs/structure_v2"
CANDIDATES = ("junction_v2", "ensemble_v2", "hawp_only")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def source_hashes():
    paths = ("floorplan_backend/topology_decoder.py", "floorplan_backend/evaluate_topology.py",
             "scripts/diagnose_structure.py")
    return {**previous_sources(), **{path: canonical_sha(ROOT / path) for path in paths}}


def identifier(method, profile=None):
    if profile is None:
        return method
    if method == "hawp_only":
        return f"{method}/s{profile['score_threshold']}"
    return f"{method}/g{profile['max_gap']}/c{int(profile['cleanup'])}"


def profiles(method):
    if method == "hawp_only":
        return [{"score_threshold": value} for value in (0.05, 0.5, 0.9)]
    return [{"max_gap": gap, "cleanup": cleanup}
            for gap, cleanup in itertools.product((3, 6), (False, True))]


def decode(evidence, image, method, profile=None):
    if method == "baseline":
        return evidence
    if method in ("old_junction", "old_ensemble"):
        return decode_structure(evidence, junction_threshold=0.4, line_support=0.85,
                                ensemble=method == "old_ensemble")
    if method in ("hawp_raw", "hawp_only"):
        return decode_hawp_only(evidence["hawp"]["lines"], evidence["baselinePlan"]["imageSize"],
                                evidence["metadata"]["workSize"],
                                **(profile or {"score_threshold": 0.05}))
    return decode_topology(evidence, image, **profile, ensemble=method == "ensemble_v2")


def complete_aggregate(rows):
    result = aggregate(rows)
    for name, summary in result.items():
        selected = [row for row in rows if row["profileId"] == name]
        for metric in ("centerline", "junctions"):
            for measure in ("precision", "recall"):
                values = [row["metrics"]["structure"]["0.01"][metric][measure] for row in selected]
                values = [value for value in values if value is not None]
                summary[metric + measure.title()] = float(np.mean(values)) if values else None
        summary["editAttribution"] = {
            key: sum(row["editAttribution"][key] for row in selected)
            for key in selected[0]["editAttribution"]}
    return result


def freeze_selection(report, output):
    if output.exists():
        raise ValueError("Selection already exists")
    protocol = read(DIRECTORY / "protocol.json")
    baseline = report["aggregate"]["baseline"]
    chosen = {}
    for method in CANDIDATES:
        options = [item for item in report["aggregate"].values() if item["method"] == method]
        selected = max(options, key=lambda item: (
            all(gates(item, baseline, protocol).values()) if method != "hawp_only" else False,
            item["centerlineF1"], item["junctionF1"], item["wallIoU"]))
        chosen[method] = {"profile": selected["profile"], "developmentMetrics": selected,
                          "developmentGates": gates(selected, baseline, protocol)}
    result = {"schemaVersion": 2, "frozenAtUtc": datetime.now(timezone.utc).isoformat(),
              "developmentReportSha256": sha256_file(output.parent / "development.json"),
              "manifestSha256": report["manifestSha256"], "protocolSha256": report["protocolSha256"],
              "diagnosisSha256": report["diagnosisSha256"], "sourceSha256": report["sourceSha256"],
              "selected": chosen,
              "scope": "Development-only choice. HAWP-only has no opening semantics and cannot be deployed as a complete obstacle model."}
    write(output, result)
    return result


def paired_comparison(rows):
    """Retain paired image deltas and descriptive bootstrap intervals."""
    names = sorted({row["profileId"] for row in rows})
    lookup = {(row["profileId"], row["id"]): row["metrics"] for row in rows}
    image_ids = sorted({row["id"] for row in rows})
    output = {}
    for reference in ("baseline", "old_ensemble"):
        for name in names:
            if name == reference:
                continue
            differences = {"wallIoU": [], "centerlineF1": [], "junctionF1": []}
            for sample_id in image_ids:
                before, after = lookup[reference, sample_id], lookup[name, sample_id]
                differences["wallIoU"].append(after["wallIoU"] - before["wallIoU"])
                for key, metric in (("centerlineF1", "centerline"), ("junctionF1", "junctions")):
                    differences[key].append(after["structure"]["0.01"][metric]["f1"] - before["structure"]["0.01"][metric]["f1"])
            random = np.random.default_rng(2039)
            indices = random.integers(0, len(image_ids), size=(2000, len(image_ids)))
            output[name + " vs " + reference] = {
                key: {"imageDeltas": values, "meanImageDelta": float(np.mean(values)),
                      "wins": int(np.sum(np.asarray(values) > 1e-12)),
                      "ties": int(np.sum(np.abs(values) <= 1e-12)),
                      "losses": int(np.sum(np.asarray(values) < -1e-12)),
                      "descriptiveBootstrap95": np.quantile(np.asarray(values)[indices].mean(axis=1), [0.025, 0.975]).tolist()}
                for key, values in differences.items()}
    return {"imageOrder": image_ids, "comparisons": output,
            "scope": "Paired fixed convenience images, 2000 resamples, seed 2039; descriptive mean-image intervals, not an unseen-population accuracy guarantee or pooled-IoU interval."}


def run(partition, output):
    journal = output.with_suffix(".ndjson")
    if output.exists() or journal.exists():
        raise ValueError("Preserve existing records; choose a new output")
    bindings = source_hashes()
    manifest, samples = load_manifest(DIRECTORY / "manifest.json", ROOT / "floorplan_backend/data/evaluation", partition)
    protocol = read(DIRECTORY / "protocol.json")
    selection = None
    if partition == "holdout":
        selection = read(DIRECTORY / "selection.json")
        for key, value in (("sourceSha256", bindings),
                           ("developmentReportSha256", sha256_file(DIRECTORY / "development.json")),
                           ("protocolSha256", sha256_file(DIRECTORY / "protocol.json")),
                           ("manifestSha256", sha256_file(DIRECTORY / "manifest.json")),
                           ("diagnosisSha256", sha256_file(DIRECTORY / "diagnosis.json"))):
            if selection[key] != value:
                raise ValueError("Frozen topology choice or source changed: " + key)
    rows, model_records = [], []
    output.parent.mkdir(parents=True, exist_ok=True)
    journal.touch()
    for sample in samples:
        image_path = ROOT / manifest["dataRoot"] / sample["image"]
        svg_path = ROOT / manifest["dataRoot"] / sample["annotation"]
        if sha256_file(image_path) != sample["image_sha256"] or sha256_file(svg_path) != sample["annotation_sha256"]:
            raise ValueError("Frozen image/SVG bytes changed")
        evidence = cached_evidence(image_path, ROOT / ".cache/structure-evidence")
        with Image.open(image_path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        height, width = evidence["room_mask"].shape
        truth_rooms, truth_icons = load_ground_truth(svg_path, height, width)
        cases = [(method, None) for method in ("baseline", "old_junction", "old_ensemble", "hawp_raw")]
        for method in CANDIDATES:
            cases += [(method, profile) for profile in (profiles(method) if selection is None else [selection["selected"][method]["profile"]])]
        for method, profile in cases:
            started = time.perf_counter()
            prediction = decode(evidence, image, method, profile)
            seconds = time.perf_counter() - started
            measured = assess_masks(prediction["room_mask"], prediction["icon_mask"], truth_rooms, truth_icons,
                                    evidence["metadata"]["workSize"], evidence)
            before, after, truth = evidence["room_mask"] == 2, prediction["room_mask"] == 2, truth_rooms == 2
            added, removed = after & ~before, before & ~after
            edits = {"addedTrueWall": int((added & truth).sum()), "addedFalseWall": int((added & ~truth).sum()),
                     "removedTrueWall": int((removed & truth).sum()), "removedFalseWall": int((removed & ~truth).sum())}
            graph = prediction.get("graph", {})
            row = {"id": sample["id"], "imageSha256": sample["image_sha256"],
                   "annotationSha256": sample["annotation_sha256"], "method": method,
                   "profileId": identifier(method, profile), "profile": profile, "decodeSeconds": seconds,
                   "metrics": measured, "editAttribution": edits,
                   "graphCounts": {"addedWallPixels": int(added.sum()), "removedWallPixels": int(removed.sum()),
                                   "acceptedHawpLines": graph.get("acceptedHawpLines", 0),
                                   "rawHawpLines": len(evidence["hawp"]["lines"]),
                                   "lines": len(graph.get("lines", [])), "junctions": len(graph.get("junctions", [])),
                                   "repairs": len(graph.get("repairs", []))},
                   "graphDiagnostics": {key: graph[key] for key in ("boundaryCleanup", "removedUnsupportedComponents", "rejectedHawp") if key in graph},
                   "semanticsAvailable": method not in ("hawp_raw", "hawp_only")}
            rows.append(row)
            with journal.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        model_records.append({"id": sample["id"], "cacheReused": evidence["cacheReused"],
                              "metadata": evidence["metadata"],
                              "hawp": {key: value for key, value in evidence["hawp"].items() if key != "lines"}})
        print(json.dumps({"partition": partition, "image": sample["id"], "completed": len(model_records),
                          "total": len(samples), "profilesPerImage": len(cases)}), flush=True)
    if bindings != source_hashes():
        raise ValueError("Measured sources changed during the run; journal retained")
    result = {"schemaVersion": 2, "partition": partition, "generatedAtUtc": datetime.now(timezone.utc).isoformat(),
              "manifestSha256": sha256_file(DIRECTORY / "manifest.json"),
              "protocolSha256": sha256_file(DIRECTORY / "protocol.json"),
              "diagnosisSha256": sha256_file(DIRECTORY / "diagnosis.json"), "sourceSha256": bindings,
              "imageCount": len(samples), "rows": rows, "aggregate": complete_aggregate(rows),
              "modelRecords": model_records,
              "scope": "Actual source/image-bound pretrained caches reused to isolate decoder changes. Same original images and metrics; HAWP-only uses no CubiCasa values. Regression is reused test, not unseen. No training or equal-compute speed claim."}
    if selection:
        result["selectionSha256"] = sha256_file(DIRECTORY / "selection.json")
        result["promotion"] = {method: {"conditions": gates(result["aggregate"][identifier(method, selection["selected"][method]["profile"])], result["aggregate"]["baseline"], protocol)}
                               for method in CANDIDATES}
        result["paired"] = paired_comparison(rows)
    write(output, result)
    if partition == "development":
        freeze_selection(result, output.parent / "selection.json")
    print(json.dumps({"output": str(output), "images": len(samples), "complete": True}), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", choices=("development", "holdout"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.partition, arguments.output)
