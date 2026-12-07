"""Optional version-3 short-wall analysis with unchanged release boundaries."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from PIL import Image, ImageOps

from .evaluate import sha256_file
from .evaluate_topology import read

DIRECTORY = Path(__file__).resolve().parents[1] / "docs/centerline_improvement"


def fragment_policy():
    """Require the exact evaluated sources, task targets and deployment records."""
    from .evaluate_centerline import source_hashes
    selection, decision = read(DIRECTORY / "selection.json"), read(DIRECTORY / "decision.json")
    if selection["sourceSha256"] != source_hashes() or decision["sourceSha256"] != selection["sourceSha256"]:
        raise ValueError("Evaluated fragment sources changed")
    for key, name in (("selectionSha256", "selection.json"), ("developmentReportSha256", "development.json"),
                      ("regressionReportSha256", "regression.json"), ("manifestSha256", "manifest.json"),
                      ("protocolSha256", "protocol.json"), ("diagnosisSha256", "diagnosis.json"),
                      ("prototypeSelectionSha256", "../fragment_improvement/selection.json")):
        if decision[key] != sha256_file(DIRECTORY / name):
            raise ValueError("Evaluated fragment record changed: " + name)
        if key in selection and selection[key] != decision[key]:
            raise ValueError("Fragment selection chain changed: " + key)
    promoted = decision.get("promotedMethod")
    if promoted is not None and (promoted != "graph_guarded" or not decision["eligible"]
                                 or not all(decision["conditions"].values())):
        raise ValueError("Rejected or unknown fragment geometry cannot be promoted")
    return selection, decision


def export_fragment(evidence, decoded, method="graph_guarded"):
    """Export original-pixel geometry; review metadata explicitly uses work pixels."""
    from .topology_service import export_candidate
    plan = export_candidate(evidence, decoded, method)
    plan["geometrySource"] = "Short-wall evidence review with guarded local reattachment"
    for wall in plan["walls"]:
        if str(wall.get("id", "")).startswith("structure-wall"):
            wall["geometryMethod"] = "Evidence-backed short-wall retention and bounded reattachment"
    return plan


def analyze_with_fragments(image_path, max_side=768, device="cpu", sample_id="uploaded", image_url=None):
    """Execute the two unchanged pretrained models and return all inspection arms."""
    if max_side != 768:
        raise ValueError("The evaluated fragment profile requires max_side=768")
    selection, decision = fragment_policy()
    from .structure_evidence import acquire_evidence
    from .fragment_decoder import prepare_fragments
    from .evaluate_centerline import decode
    from .evaluate_topology import decode as old_decode
    from .topology_service import topology_policy, export_candidate
    from .inference import model_metadata
    old_selection, _ = topology_policy()
    evidence = acquire_evidence(image_path, device=device)
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    prepared = prepare_fragments(evidence, image)
    candidates = {}
    for method in ("graph_guarded", "keep_all"):
        decoded = decode(evidence, image, method, selection["selected"]["profile"], prepared)
        plan = export_fragment(evidence, decoded, method)
        plan["structure"]["geometryPromoted"] = method == decision.get("promotedMethod")
        candidates[method] = {"walls": plan["walls"], "structure": plan["structure"]}
    for method in ("junction_v2", "ensemble_v2", "hawp_raw", "hawp_only"):
        profile = old_selection["selected"][method]["profile"] if method != "hawp_raw" else None
        plan = export_candidate(evidence, old_decode(evidence, image, method, profile), method)
        plan["structure"]["geometryPromoted"] = False
        candidates[method] = {"walls": plan["walls"], "structure": plan["structure"]}
    sample = deepcopy(evidence["baselinePlan"])
    if decision.get("promotedMethod"):
        sample["walls"] = deepcopy(candidates["graph_guarded"]["walls"])
        sample.pop("geometryCleanup", None)
    sample["structure"] = candidates["graph_guarded"]["structure"]
    sample["structureComparisons"] = candidates
    sample["geometrySource"] = ("Evaluated short-wall protection" if decision.get("promotedMethod") else
                                "Established four-view semantic prediction; short-wall candidates for inspection")
    sample.update({"id": sample_id, "image": image_url})
    model = model_metadata()
    model.update({"recognitionProfile": evidence["metadata"]["semanticProfile"], "structureVersion": 3,
                  "structureModels": ["CubiCasa5K typed junctions", "HAWPv3 ImageNet lines"],
                  "structureGeometryPromoted": decision.get("promotedMethod") is not None,
                  "fragmentTaskTargetMet": decision["taskTargetMet"],
                  "fragmentJointProgress": decision["jointProgress"],
                  "structureNote": "Fragment review uses drawing/model evidence, never annotations. Original deployment gates are retained."})
    return {"model": model, "sample": sample}
