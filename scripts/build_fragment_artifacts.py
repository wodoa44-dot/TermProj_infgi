"""Package exact short-wall regression masks, graph decisions and release gates."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from floorplan_backend.evaluate import load_ground_truth, sha256_file
from floorplan_backend.evaluate_centerline import read, write, source_hashes, identifier, decode, aggregate
from floorplan_backend.fragment_decoder import prepare_fragments
from floorplan_backend.structure_evidence import cached_evidence
from floorplan_backend.fragment_service import export_fragment
from scripts.build_structure_artifacts import thumbnail, invalid_polygons
from scripts.build_topology_artifacts import mask_thumbnail, edits_thumbnail

DIRECTORY = ROOT / "docs/centerline_improvement"
METHODS = ("baseline", "previous_v2", "keep_all", "evidence_only", "graph_guarded", "without_graph_guard")


def build():
    development, regression, selection, manifest = [read(DIRECTORY / name) for name in
        ("development.json", "regression.json", "selection.json", "manifest.json")]
    if (source_hashes() != selection["sourceSha256"] or regression["sourceSha256"] != selection["sourceSha256"]
            or regression["selectionSha256"] != sha256_file(DIRECTORY / "selection.json")
            or aggregate(development["rows"]) != development["aggregate"]
            or aggregate(regression["rows"]) != regression["aggregate"]):
        raise ValueError("Frozen scientific sources/results changed")
    for key, name in (("developmentReportSha256", "development.json"), ("protocolSha256", "protocol.json"),
                      ("manifestSha256", "manifest.json"), ("diagnosisSha256", "diagnosis.json"),
                      ("prototypeSelectionSha256", "../fragment_improvement/selection.json")):
        if selection[key] != sha256_file(DIRECTORY / name):
            raise ValueError("Frozen source/result chain changed: " + name)
    rows = {(row["id"], row["method"]): row for row in regression["rows"]}
    cases = []
    failures = {method: [] for method in METHODS}
    for sample in (item for item in manifest["samples"] if item["partition"] == "holdout"):
        path, svg = [ROOT / manifest["dataRoot"] / sample[key] for key in ("image", "annotation")]
        if sha256_file(path) != sample["image_sha256"] or sha256_file(svg) != sample["annotation_sha256"]:
            raise ValueError("PNG/SVG identity changed")
        evidence = cached_evidence(path, ROOT / ".cache/structure-evidence")
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        prepared = prepare_fragments(evidence, image)
        height, width = evidence["room_mask"].shape
        truth, _ = load_ground_truth(svg, height, width)
        previous = decode(evidence, image, "previous_v2")
        case = {"id": sample["id"], "officialFolder": sample["official_folder"],
                "imageSha256": sample["image_sha256"], "annotationSha256": sample["annotation_sha256"],
                "imageSize": evidence["baselinePlan"]["imageSize"], "image": thumbnail(image),
                "truthMask": mask_thumbnail(np.isin(truth, (2, 8)), [24, 151, 91, 200]), "methods": {}}
        for method in METHODS:
            result = previous if method == "previous_v2" else decode(evidence, image, method, selection["selected"]["profile"], prepared)
            plan = evidence["baselinePlan"] if method == "baseline" else export_fragment(evidence, result, method)
            invalid = invalid_polygons(plan)
            failures[method].extend({"id": sample["id"], "feature": item} for item in invalid)
            case["methods"][method] = {"mask": mask_thumbnail(np.isin(result["room_mask"], (2, 8)), [42, 88, 142, 200]),
                                      "edits": edits_thumbnail(previous["room_mask"] == 2, result["room_mask"] == 2),
                                      "graph": plan.get("structure"), "row": rows[sample["id"], method],
                                      "invalidPolygons": invalid}
        cases.append(case)
        print(json.dumps({"packaged": sample["id"]}), flush=True)
    conditions = {"development/task/" + key: value for key, value in selection["selected"]["taskGates"].items()}
    conditions.update({"regression/task/" + key: value for key, value in regression["taskGates"].items()})
    conditions.update({"development/deployment/" + key: value for key, value in selection["selected"]["originalDeploymentGates"].items()})
    conditions.update({"regression/deployment/" + key: value for key, value in regression["originalDeploymentGates"].items()})
    conditions["validExportedGeometry"] = not failures["graph_guarded"]
    eligible = all(conditions.values())
    decision = {"schemaVersion": 4, "promotedMethod": "graph_guarded" if eligible else None,
                "eligible": eligible, "conditions": conditions, "geometryFailures": failures,
                "jointProgress": selection["selected"]["jointProgress"] and regression["jointProgress"],
                "taskTargetMet": all(selection["selected"]["taskGates"].values()) and all(regression["taskGates"].values()),
                "sourceSha256": source_hashes(),
                "scope": "Strict joint progress and the larger 0.0005 task target are reported separately. Original deployment thresholds are unchanged. Reused-test convenience data, not unseen; no new trained model or truth-dependent inference."}
    for key, name in (("selectionSha256", "selection.json"), ("developmentReportSha256", "development.json"),
                      ("regressionReportSha256", "regression.json"), ("protocolSha256", "protocol.json"),
                      ("manifestSha256", "manifest.json"), ("diagnosisSha256", "diagnosis.json"),
                      ("prototypeSelectionSha256", "../fragment_improvement/selection.json")):
        decision[key] = sha256_file(DIRECTORY / name)
    write(DIRECTORY / "decision.json", decision)
    original = read(ROOT / "dist/data/floorplans.json")
    app_samples = []
    for sample in original["samples"]:
        path = ROOT / "dist" / sample["image"].lstrip("/")
        evidence = cached_evidence(path, ROOT / ".cache/structure-evidence")
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        prepared = prepare_fragments(evidence, image)
        item = {"id": sample["id"], "imageSha256": sha256_file(path), "imageSize": sample["imageSize"]}
        for method in ("graph_guarded", "keep_all"):
            result = decode(evidence, image, method, selection["selected"]["profile"], prepared)
            plan = export_fragment(evidence, result, method)
            plan["structure"]["geometryPromoted"] = method == decision.get("promotedMethod")
            item[method] = {"walls": plan["walls"], "structure": plan["structure"]}
        app_samples.append(item)
    write(ROOT / "dist/data/fragment_samples.json", {"schemaVersion": 4, "decision": decision,
          "originalManifestSha256": sha256_file(ROOT / "dist/data/floorplans.json"), "samples": app_samples})
    trial = read(ROOT / "docs/fragment_improvement/development.json")
    payload = {"cases": cases, "development": development["aggregate"], "regression": regression["aggregate"],
               "selection": selection, "decision": decision, "paired": regression["paired"],
               "trial": {"aggregate": trial["aggregate"], "selection": read(ROOT / "docs/fragment_improvement/selection.json")},
               "diagnosis": read(ROOT / "docs/fragment_improvement/diagnosis.json")["summary"],
               "rejectedNoiseDiagnostic": read(DIRECTORY / "diagnosis.json")["summary"],
               "models": read(ROOT / "docs/structure_improvement/models.json"), "modelRecords": regression["modelRecords"]}
    write(ROOT / ".cache/fragment-report-data.json", payload)
    print(json.dumps({"cases": len(cases), "jointProgress": decision["jointProgress"],
                      "taskTargetMet": decision["taskTargetMet"], "promotedMethod": decision["promotedMethod"]}), flush=True)


if __name__ == "__main__":
    build()
