"""Final selection must preserve the evaluated identity and honest gate status."""
from geometry_compare import assert_frozen_wall_geometry
import json
from pathlib import Path

import pytest

from floorplan_backend import final_model

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("field,value", [
    ("geometryMethod", "hawp_only"),
    ("decoderProfile", {"rule": "combined", "distance": 3, "budget": "separate", "two_ended": False}),
    ("evidenceSha256", {"selection.json": "0" * 64, "decision.json": "0" * 64}),
])
def test_changed_final_identity_is_rejected(tmp_path, monkeypatch, field, value):
    profile = json.loads(final_model.PROFILE_PATH.read_text(encoding="utf-8"))
    profile[field] = value
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(profile), encoding="utf-8")
    monkeypatch.setattr(final_model, "PROFILE_PATH", path)
    with pytest.raises(ValueError):
        final_model.load_final_profile()


def test_final_project_selection_does_not_rewrite_historical_gates():
    profile, decision = final_model.load_final_profile()
    assert profile["geometryMethod"] == "graph_guarded"
    assert decision["promotedMethod"] is None
    assert decision["eligible"] is False
    assert decision["jointProgress"] is True
    assert decision["taskTargetMet"] is False


def test_actual_final_output_matches_frozen_candidate_and_keeps_nonwall_obstacles():
    profile, _ = final_model.load_final_profile()
    if any(not (ROOT / item["path"]).is_file() for item in profile["checkpoints"]):
        pytest.skip("Prepare both official checkpoints for actual final-model inference")
    from floorplan_backend.structure_evidence import cached_evidence
    image = ROOT / "dist/data/floorplan/cubicasa_01.png"
    artifact = json.loads((ROOT / "dist/data/fragment_samples.json").read_text(encoding="utf-8"))["samples"][0]
    result = final_model.analyze_final(image)
    reference = cached_evidence(image, ROOT / ".cache/structure-evidence")["baselinePlan"]
    assert_frozen_wall_geometry(result["sample"]["walls"], artifact["graph_guarded"]["walls"])
    assert result["reference"]["walls"] == reference["walls"]
    for key in ("rooms", "doors", "windows", "fixtures", "imageSize"):
        assert result["sample"][key] == reference[key]
    assert result["sample"]["structure"]["selectedForFinalArtifact"] is True
    assert result["model"]["originalDeploymentGatesPassed"] is False
    assert result["model"]["structureGeometryPromoted"] is False
    assert result["execution"]["neuralOutputCacheUsed"] is False
    assert result["execution"]["sharedCubiCasaForwardCount"] == 4
    assert result["execution"]["additionalJunctionForwardCount"] == 0
    assert result["sample"].get("pixelsPerMeter") is None
