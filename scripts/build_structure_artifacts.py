"""Package actual structural predictions, release decisions and offline reports.

The builder verifies frozen source/result bindings. Rejected Wall masks remain
inspectable but cannot silently replace established application geometry.
"""
from __future__ import annotations

import base64
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from floorplan_backend.evaluate import sha256_file, load_ground_truth
from floorplan_backend.evaluate_structure import source_hashes, identifier
from floorplan_backend.structure_evidence import cached_evidence
from floorplan_backend.structure_decoder import decode_structure, plan_from_structure

DIRECTORY = ROOT / "docs/structure_improvement"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def thumbnail(image, *, mask=False):
    image = image.copy() if mask else ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((1100, 900), Image.Resampling.NEAREST if mask else Image.Resampling.LANCZOS)
    output = io.BytesIO()
    image.save(output, format="PNG" if mask else "JPEG", **({} if mask else {"quality": 82}))
    return "data:image/" + ("png" if mask else "jpeg") + ";base64," + base64.b64encode(output.getvalue()).decode()


def invalid_polygons(plan):
    failures = []
    for group in ("rooms", "walls", "doors", "windows", "fixtures"):
        for index, feature in enumerate(plan.get(group, [])):
            polygon = Polygon(feature["polygon"], feature.get("holes", []))
            if not polygon.is_valid or polygon.area <= 0:
                failures.append(f"{group}/{index}")
    return failures


def masks_image(rooms, icons):
    pixels = np.zeros((*rooms.shape, 4), np.uint8)
    pixels[np.isin(rooms, (2, 8))] = [22, 130, 83, 210]
    pixels[icons == 2] = [207, 157, 58, 220]
    pixels[icons == 1] = [48, 140, 181, 220]
    return Image.fromarray(pixels)


def build():
    development, regression, selection, manifest, models = [read(DIRECTORY / name) for name in
        ("development.json", "regression.json", "selection.json", "manifest.json", "models.json")]
    if (source_hashes() != selection["sourceSha256"] or regression["sourceSha256"] != selection["sourceSha256"]
            or selection["manifestSha256"] != sha256_file(DIRECTORY / "manifest.json")
            or selection["protocolSha256"] != sha256_file(DIRECTORY / "protocol.json")
            or selection["developmentReportSha256"] != sha256_file(DIRECTORY / "development.json")
            or regression["selectionSha256"] != sha256_file(DIRECTORY / "selection.json")):
        raise ValueError("Frozen structure source/result bindings changed")
    samples = [sample for sample in manifest["samples"] if sample["partition"] == "holdout"]
    rows = {(row["id"], row["method"]): row for row in regression["rows"]}
    cases, geometry_failures = [], {"junction": [], "ensemble": []}
    for sample in samples:
        image_path = ROOT / manifest["dataRoot"] / sample["image"]
        if (sha256_file(image_path) != sample["image_sha256"]
                or sha256_file(ROOT / manifest["dataRoot"] / sample["annotation"]) != sample["annotation_sha256"]):
            raise ValueError("Measured image or SVG bytes changed: " + sample["id"])
        evidence = cached_evidence(image_path, ROOT / ".cache/structure-evidence")
        case = {"id": sample["id"], "officialFolder": sample["official_folder"],
                "imageSha256": sample["image_sha256"], "annotationSha256": sample["annotation_sha256"],
                "imageSize": evidence["baselinePlan"]["imageSize"], "image": thumbnail(Image.open(image_path)),
                "baseline": {"plan": evidence["baselinePlan"], "row": rows[sample["id"], "baseline"]},
                "rawHawpLines": evidence["hawp"]["lines"]}
        height, width = evidence["room_mask"].shape
        truth_rooms, truth_icons = load_ground_truth(ROOT / manifest["dataRoot"] / sample["annotation"], height, width)
        case["truthMask"] = thumbnail(masks_image(truth_rooms, truth_icons), mask=True)
        for method in ("junction", "ensemble"):
            decoded = decode_structure(evidence, **selection["selected"][method]["profile"], ensemble=method == "ensemble")
            plan = plan_from_structure(evidence, decoded)
            failures = invalid_polygons(plan)
            geometry_failures[method].extend({"id": sample["id"], "feature": failure} for failure in failures)
            case[method] = {"plan": plan, "row": rows[sample["id"], method], "invalidPolygons": failures}
        cases.append(case)
        print(json.dumps({"packagedRegressionCase": sample["id"]}), flush=True)

    eligibility = {}
    for method in ("junction", "ensemble"):
        conditions = {"development/" + key: value for key, value in selection["selected"][method]["developmentGates"].items()}
        conditions.update({"regression/" + key: value for key, value in regression["promotion"][method]["conditions"].items()})
        conditions["noInvalidExportedGeometry"] = not geometry_failures[method]
        eligibility[method] = {"conditions": conditions, "eligible": all(conditions.values())}
    eligible = [method for method in eligibility if eligibility[method]["eligible"]]
    promoted = max(eligible, key=lambda method: regression["aggregate"][identifier(method, selection["selected"][method]["profile"])]["centerlineF1"]) if eligible else None
    decision = {"schemaVersion": 1, "promotedMethod": promoted,
                "developmentReportSha256": sha256_file(DIRECTORY / "development.json"),
                "regressionReportSha256": sha256_file(DIRECTORY / "regression.json"),
                "selectionSha256": sha256_file(DIRECTORY / "selection.json"),
                "sourceSha256": source_hashes(), "methods": eligibility,
                "geometryFailures": geometry_failures,
                "applicationPolicy": "Apply only an arm passing both development and regression gates and valid geometry. Otherwise retain established walls and expose actual line evidence for inspection.",
                "scope": "Two pretrained models actually executed; candidate fusion is not promoted when measurements regress. No new unseen-test, training or browser neural inference claim."}
    write(DIRECTORY / "decision.json", decision)

    # The three existing planner photos remain unchanged. Add their actual
    # line evidence to a separate manifest so old model/optimizer records bind.
    original = read(ROOT / "dist/data/floorplans.json")
    app_samples = []
    for original_sample in original["samples"]:
        path = ROOT / "dist" / original_sample["image"].lstrip("/")
        evidence = cached_evidence(path, ROOT / ".cache/structure-evidence")
        item = {"id": original_sample["id"], "imageSize": original_sample["imageSize"],
                "imageSha256": sha256_file(path)}
        for method in ("junction", "ensemble"):
            decoded = decode_structure(evidence, **selection["selected"][method]["profile"], ensemble=method == "ensemble")
            plan = plan_from_structure(evidence, decoded)
            item[method] = {"walls": plan["walls"], "structure": plan["structure"]}
            item[method]["structure"]["geometryPromoted"] = promoted == method
        app_samples.append(item)
        print(json.dumps({"packagedPlannerSample": original_sample["id"]}), flush=True)
    write(ROOT / "dist/data/structure_samples.json", {"schemaVersion": 1, "decision": decision, "models": models,
          "originalManifestSha256": sha256_file(ROOT / "dist/data/floorplans.json"), "samples": app_samples})
    data = {"development": development["aggregate"], "regression": regression["aggregate"],
            "selection": selection, "decision": decision, "models": models,
            "inspection": read(DIRECTORY / "hawp_inspection.json"), "cases": cases,
            "modelRecords": regression["modelRecords"]}
    output = ROOT / ".cache/structure-report-data.json"
    write(output, data)
    print(json.dumps({"reportData": str(output), "promotedMethod": promoted,
                      "invalidGeometryCounts": {method: len(values) for method, values in geometry_failures.items()}}), flush=True)


if __name__ == "__main__":
    build()
