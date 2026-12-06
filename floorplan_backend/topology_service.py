"""Expose source-bound topology candidates and the independent line control.

Only a method passing development, regression and polygon validity gates can
replace semantic walls. HAWP-only remains explicitly a generic-line probe.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .evaluate import sha256_file

DIRECTORY = Path(__file__).resolve().parents[1] / "docs/structure_v2"


def topology_policy():
    """Check the complete frozen selection/report chain before model execution."""
    from .evaluate_topology import source_hashes
    selection = json.loads((DIRECTORY / "selection.json").read_text(encoding="utf-8"))
    decision = json.loads((DIRECTORY / "decision.json").read_text(encoding="utf-8"))
    if selection["sourceSha256"] != source_hashes():
        raise ValueError("Evaluated topology sources changed")
    for key, name in (("selectionSha256", "selection.json"), ("regressionReportSha256", "regression.json"),
                      ("developmentReportSha256", "development.json"), ("diagnosisSha256", "diagnosis.json"),
                      ("protocolSha256", "protocol.json"), ("manifestSha256", "manifest.json")):
        if decision[key] != sha256_file(DIRECTORY / name):
            raise ValueError("Evaluated topology record changed: " + name)
    if decision["sourceSha256"] != selection["sourceSha256"]:
        raise ValueError("Topology decision is not linked to its measured sources")
    for key in ("developmentReportSha256", "diagnosisSha256", "protocolSha256", "manifestSha256"):
        if selection[key] != decision[key]:
            raise ValueError("Topology selection/report chain changed: " + key)
    method = decision.get("promotedMethod")
    if method is not None and (method not in ("junction_v2", "ensemble_v2") or not decision["methods"][method]["eligible"]):
        raise ValueError("Invalid geometry promotion")
    return selection, decision


def export_candidate(evidence, decoded, method):
    """Export actual mask geometry and original-image line evidence."""
    from .structure_decoder import plan_from_structure
    if method not in ("hawp_raw", "hawp_only"):
        plan = plan_from_structure(evidence, decoded)
        plan["geometrySource"] = "Contour-preserving learned-line topology candidate"
        for wall in plan["walls"]:
            if str(wall.get("id", "")).startswith("structure-wall"):
                wall["geometryMethod"] = "Local contour/topology repair; retained widths and protected junctions"
    else:
        from .inference import polygons_from_mask
        from .geometry_cleanup import cleanup_sample
        plan = {"id": "hawp-only-probe", "imageSize": deepcopy(evidence["baselinePlan"]["imageSize"]),
                "walls": polygons_from_mask(decoded["room_mask"], 2, "Generic line raster", minimum_area=1),
                "rooms": [], "doors": [], "windows": [], "fixtures": [],
                "geometrySource": "Independent HAWP-only fixed-width generic-line proxy; not semantic walls"}
        plan, _ = cleanup_sample(plan)
        graph = deepcopy(decoded["graph"])
        size = graph["workSize"]
        scale = np.array([plan["imageSize"]["width"] / size["width"], plan["imageSize"]["height"] / size["height"]])
        for group, key in (("lines", "points"), ("junctions", "point")):
            for feature in graph[group]:
                feature[key] = (np.asarray(feature[key]) * scale).tolist()
        graph["coordinateSystem"] = "Original image pixels; origin at top-left"
        plan["structure"] = graph
    plan["structure"]["method"] = method
    plan["note"] = "Predicted drawing evidence; review geometry and measured scale. HAWP alone has no semantic obstacle labels."
    return plan


def analyze_with_topology(image_path, max_side=768, device="cpu", sample_id="uploaded", image_url=None):
    """Run both real models once, inspect all branches and apply only a valid gate."""
    if max_side != 768:
        raise ValueError("The evaluated topology profile requires max_side=768")
    selection, decision = topology_policy()
    from .structure_evidence import acquire_evidence
    from .evaluate_topology import decode
    from .inference import model_metadata
    evidence = acquire_evidence(image_path, device=device)
    with Image.open(image_path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    candidates = {}
    for method in ("junction_v2", "ensemble_v2", "hawp_raw", "hawp_only"):
        profile = None if method == "hawp_raw" else selection["selected"][method]["profile"]
        plan = export_candidate(evidence, decode(evidence, image, method, profile), method)
        plan["structure"]["geometryPromoted"] = method == decision.get("promotedMethod")
        candidates[method] = {"walls": plan["walls"], "structure": plan["structure"]}
    promoted = decision.get("promotedMethod")
    inspection = promoted or "ensemble_v2"
    sample = deepcopy(evidence["baselinePlan"])
    if promoted:
        sample["walls"] = deepcopy(candidates[promoted]["walls"])
        sample.pop("geometryCleanup", None)
    sample["structure"] = candidates[inspection]["structure"]
    sample["structureComparisons"] = candidates
    sample["geometrySource"] = "Evaluated contour/topology repair" if promoted else "Established four-view semantic prediction; topology candidates for inspection"
    sample.update({"id": sample_id, "image": image_url})
    model = model_metadata()
    model.update({"recognitionProfile": evidence["metadata"]["semanticProfile"],
                  "structureModels": ["CubiCasa5K typed junctions", "HAWPv3 ImageNet lines"],
                  "structureVersion": 2, "structureGeometryPromoted": promoted is not None,
                  "structureNote": "HAWP-only comparison decodes no CubiCasa values; no generic-line control is promoted as semantic geometry."})
    return {"model": model, "sample": sample}
