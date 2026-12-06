"""Optional two-model structural analysis with an explicit promotion boundary."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path

from .evaluate import sha256_file

DIRECTORY = Path(__file__).resolve().parents[1] / "docs/structure_improvement"


def structure_policy():
    """Require frozen source/report links; rejected geometry stays rejected."""
    from .evaluate_structure import source_hashes
    selection = json.loads((DIRECTORY / "selection.json").read_text(encoding="utf-8"))
    decision = json.loads((DIRECTORY / "decision.json").read_text(encoding="utf-8"))
    if (selection["sourceSha256"] != source_hashes()
            or decision["selectionSha256"] != sha256_file(DIRECTORY / "selection.json")
            or decision["regressionReportSha256"] != sha256_file(DIRECTORY / "regression.json")
            or decision["developmentReportSha256"] != sha256_file(DIRECTORY / "development.json")):
        raise ValueError("Structural inference sources or evaluated records changed")
    method = decision.get("promotedMethod") or "ensemble"
    return selection["selected"][method]["profile"], method, decision


def analyze_with_structure(image_path, max_side=768, device="cpu", sample_id="uploaded", image_url=None):
    """Return actual learned geometry evidence and retain unpromoted Wall masks."""
    from .recognition_service import analyze_current_floorplan
    if max_side != 768 or os.environ.get("FIELDWORK_RECOGNITION_MODE", "").lower() == "baseline":
        result = analyze_current_floorplan(image_path, max_side, device, sample_id, image_url)
        result["model"]["structureNote"] = "Line fusion is disabled for an explicit baseline/non-768 request."
        return result
    profile, method, decision = structure_policy()
    from .structure_evidence import acquire_evidence
    from .structure_decoder import decode_structure, plan_from_structure
    from .inference import model_metadata
    from .hawp_model import WEIGHTS_SHA256
    evidence = acquire_evidence(image_path, device=device)
    decoded = decode_structure(evidence, **profile, ensemble=method == "ensemble")
    candidate = plan_from_structure(evidence, decoded)
    promoted = decision.get("promotedMethod") == method
    if promoted:
        sample = candidate
    else:
        sample = deepcopy(evidence["baselinePlan"])
        sample["structure"] = candidate["structure"]
        sample["geometrySource"] = "Established four-view semantic prediction; experimental line evidence overlay"
    sample.update({"id": sample_id, "image": image_url})
    sample["structure"]["geometryPromoted"] = promoted
    sample["structure"]["decisionSha256"] = sha256_file(DIRECTORY / "decision.json")
    sample["structure"]["status"] = "Evaluated structural geometry" if promoted else "Inspection only; geometry failed promotion gates"
    model = model_metadata()
    model.update({"recognitionProfile": evidence["metadata"]["semanticProfile"],
                  "recognitionMethod": "Four-view semantics with learned structural evidence",
                  "structureModels": ["CubiCasa5K typed junctions", "HAWPv3 ImageNet lines"],
                  "hawpCheckpointSha256": WEIGHTS_SHA256,
                  "structureGeometryPromoted": promoted,
                  "structureNote": sample["structure"]["status"]})
    return {"model": model, "sample": sample}
