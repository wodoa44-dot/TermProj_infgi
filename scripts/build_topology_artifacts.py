"""Package frozen topology/HAWP-only measurements and real sample overlays.

No evaluation or selection is changed here. All regression cases, including
losses and empty outputs, are embedded. Original planner geometry stays intact.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from floorplan_backend.evaluate import load_ground_truth, sha256_file
from floorplan_backend.evaluate_topology import read, write, source_hashes, identifier, decode, complete_aggregate
from floorplan_backend.structure_evidence import cached_evidence
from floorplan_backend.topology_service import export_candidate
from scripts.build_structure_artifacts import thumbnail, invalid_polygons

DIRECTORY = ROOT / "docs/structure_v2"
METHODS = ("baseline", "old_junction", "old_ensemble", "hawp_raw", "hawp_only", "junction_v2", "ensemble_v2")


def mask_thumbnail(mask, color):
    pixels = np.zeros((*mask.shape, 4), np.uint8)
    pixels[mask] = color
    return thumbnail(Image.fromarray(pixels), mask=True)


def edits_thumbnail(before, after):
    pixels = np.zeros((*before.shape, 4), np.uint8)
    pixels[after & ~before] = [223, 111, 31, 235]
    pixels[before & ~after] = [159, 48, 164, 235]
    return thumbnail(Image.fromarray(pixels), mask=True)


def build():
    development, regression, selection, manifest, diagnosis, protocol = [read(DIRECTORY / name) for name in
        ("development.json", "regression.json", "selection.json", "manifest.json", "diagnosis.json", "protocol.json")]
    if (source_hashes() != selection["sourceSha256"] or regression["sourceSha256"] != selection["sourceSha256"]
            or regression["selectionSha256"] != sha256_file(DIRECTORY / "selection.json")
            or selection["developmentReportSha256"] != sha256_file(DIRECTORY / "development.json")
            or selection["manifestSha256"] != sha256_file(DIRECTORY / "manifest.json")
            or selection["protocolSha256"] != sha256_file(DIRECTORY / "protocol.json")
            or selection["diagnosisSha256"] != sha256_file(DIRECTORY / "diagnosis.json")
            or complete_aggregate(development["rows"]) != development["aggregate"]
            or complete_aggregate(regression["rows"]) != regression["aggregate"]):
        raise ValueError("Frozen selection/source/result chain changed")
    rows = {(row["id"], row["method"]): row for row in regression["rows"]}
    geometry_failures = {method: [] for method in METHODS}
    cases = []
    for sample in (item for item in manifest["samples"] if item["partition"] == "holdout"):
        image_path = ROOT / manifest["dataRoot"] / sample["image"]
        svg_path = ROOT / manifest["dataRoot"] / sample["annotation"]
        if sha256_file(image_path) != sample["image_sha256"] or sha256_file(svg_path) != sample["annotation_sha256"]:
            raise ValueError("Frozen input changed")
        evidence = cached_evidence(image_path, ROOT / ".cache/structure-evidence")
        with Image.open(image_path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        height, width = evidence["room_mask"].shape
        truth_rooms, _ = load_ground_truth(svg_path, height, width)
        record = {"id": sample["id"], "officialFolder": sample["official_folder"],
                  "imageSha256": sample["image_sha256"], "annotationSha256": sample["annotation_sha256"],
                  "imageSize": evidence["baselinePlan"]["imageSize"], "image": thumbnail(image),
                  "truthMask": mask_thumbnail(np.isin(truth_rooms, (2, 8)), [24, 151, 91, 200]), "methods": {}}
        for method in METHODS:
            profile = selection["selected"][method]["profile"] if method in selection["selected"] else None
            result = decode(evidence, image, method, profile)
            if method == "baseline":
                plan = evidence["baselinePlan"]
            else:
                plan = export_candidate(evidence, result, method)
            failures = invalid_polygons(plan)
            geometry_failures[method].extend({"id": sample["id"], "feature": value} for value in failures)
            record["methods"][method] = {
                "mask": mask_thumbnail(np.isin(result["room_mask"], (2, 8)), [42, 88, 142, 200]),
                "edits": edits_thumbnail(evidence["room_mask"] == 2, result["room_mask"] == 2),
                "graph": plan.get("structure"), "row": rows[sample["id"], method],
                "invalidPolygons": failures}
        cases.append(record)
        print(json.dumps({"packagedRegression": sample["id"]}), flush=True)
    eligibility = {}
    for method in ("junction_v2", "ensemble_v2", "hawp_only"):
        conditions = {"development/" + key: value for key, value in selection["selected"][method]["developmentGates"].items()}
        conditions.update({"regression/" + key: value for key, value in regression["promotion"][method]["conditions"].items()})
        conditions["validExportedGeometry"] = not geometry_failures[method]
        conditions["semanticObstacleModel"] = method != "hawp_only"
        eligibility[method] = {"conditions": conditions, "eligible": all(conditions.values())}
    eligible = [method for method in eligibility if eligibility[method]["eligible"]]
    promoted = max(eligible, key=lambda method: regression["aggregate"][identifier(method, selection["selected"][method]["profile"])]["centerlineF1"]) if eligible else None
    decision = {"schemaVersion": 2, "promotedMethod": promoted, "methods": eligibility,
                "sourceSha256": source_hashes(), "geometryFailures": geometry_failures,
                "applicationPolicy": "Only a semantic arm passing unchanged development/regression gates and valid export can replace Wall geometry. Improvement over the previous failed ensemble alone is insufficient.",
                "scope": "Same fixed convenience images; previously used test regression, no new unseen benchmark or retraining. HAWP-only Wall IoU is a fixed-width generic-line proxy."}
    for key, name in (("selectionSha256", "selection.json"), ("regressionReportSha256", "regression.json"),
                      ("developmentReportSha256", "development.json"), ("diagnosisSha256", "diagnosis.json"),
                      ("protocolSha256", "protocol.json"), ("manifestSha256", "manifest.json")):
        decision[key] = sha256_file(DIRECTORY / name)
    write(DIRECTORY / "decision.json", decision)

    # The previous sample manifest and its polygons remain byte-identical.
    original = read(ROOT / "dist/data/floorplans.json")
    samples = []
    for old in original["samples"]:
        image_path = ROOT / "dist" / old["image"].lstrip("/")
        evidence = cached_evidence(image_path, ROOT / ".cache/structure-evidence")
        with Image.open(image_path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        sample = {"id": old["id"], "imageSize": old["imageSize"], "imageSha256": sha256_file(image_path)}
        for method in ("junction_v2", "ensemble_v2", "hawp_raw", "hawp_only"):
            profile = selection["selected"][method]["profile"] if method in selection["selected"] else None
            result = decode(evidence, image, method, profile)
            plan = export_candidate(evidence, result, method)
            plan["structure"]["geometryPromoted"] = promoted == method
            sample[method] = {"walls": plan["walls"] if not method.startswith("hawp") else [],
                              "structure": plan["structure"], "wallSemanticsAvailable": not method.startswith("hawp")}
        samples.append(sample)
    write(ROOT / "dist/data/topology_samples.json", {"schemaVersion": 2, "decision": decision,
          "originalManifestSha256": sha256_file(ROOT / "dist/data/floorplans.json"), "samples": samples})

    # Retain the worst development reconstruction for an honest diagnostic
    # illustration, selected from the diagnostic table rather than test tuning.
    diagnostic_rows = {(row["id"], row["method"]): row for row in diagnosis["rows"]}
    development_ids = [item["id"] for item in manifest["samples"] if item["partition"] == "development"]
    worst_id = min(development_ids, key=lambda name: diagnostic_rows[name, "old_ensemble"]["metrics"]["wallIoU"] - diagnostic_rows[name, "baseline"]["metrics"]["wallIoU"])
    data = {"diagnosis": {"aggregate": diagnosis["aggregate"], "editAttribution": diagnosis["editAttribution"], "worstDevelopmentCase": worst_id},
            "development": development["aggregate"], "regression": regression["aggregate"],
            "paired": regression["paired"], "selection": selection, "decision": decision,
            "protocol": protocol, "models": read(ROOT / "docs/structure_improvement/models.json"),
            "freshHawpOnly": read(DIRECTORY / "hawp_only_actual.json"),
            "cases": cases, "modelRecords": regression["modelRecords"]}
    # Fresh HAWP-only result lines are already represented by the real planner
    # sample; keep its source/weight/timing metadata in the comparison viewer.
    data["freshHawpOnly"].pop("graph", None)
    data["freshHawpOnly"].pop("originalImageLines", None)
    write(ROOT / ".cache/topology-report-data.json", data)
    print(json.dumps({"cases": len(cases), "promotedMethod": promoted,
                      "invalidGeometry": {key: len(value) for key, value in geometry_failures.items()}}), flush=True)


if __name__ == "__main__":
    build()
