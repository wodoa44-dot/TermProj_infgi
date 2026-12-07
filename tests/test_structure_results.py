"""Audit complete measured structural results and rejected-geometry integration."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from floorplan_backend.evaluate_structure import aggregate, source_hashes
from floorplan_backend.structure_service import structure_policy

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "docs/structure_improvement"


def read(name):
    return json.loads((DIRECTORY / name).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_frozen_sources_inputs_and_complete_development_regression_denominators():
    development, regression, selection = read("development.json"), read("regression.json"), read("selection.json")
    assert source_hashes() == selection["sourceSha256"] == development["sourceSha256"] == regression["sourceSha256"]
    assert selection["developmentReportSha256"] == sha(DIRECTORY / "development.json")
    assert regression["selectionSha256"] == sha(DIRECTORY / "selection.json")
    assert len(development["rows"]) == 20 * 19
    assert len(regression["rows"]) == 20 * 3
    assert len({row["id"] for row in regression["rows"]}) == 20
    assert aggregate(development["rows"]) == development["aggregate"]
    assert aggregate(regression["rows"]) == regression["aggregate"]
    manifest = read("manifest.json")
    identities = {sample["id"]: sample for sample in manifest["samples"]}
    for row in development["rows"] + regression["rows"]:
        sample = identities[row["id"]]
        assert row["imageSha256"] == sample["image_sha256"]
        assert row["annotationSha256"] == sample["annotation_sha256"]



def test_original_evaluation_inputs_match_hashes_when_prepared():
    manifest = read("manifest.json")
    paths = [(ROOT / manifest["dataRoot"] / sample[key], sample[key + "_sha256"])
             for sample in manifest["samples"] for key in ("image", "annotation")]
    missing = [str(path) for path, expected in paths if not path.is_file()]
    if missing:
        pytest.skip("Original 40-plan PNG/SVG data not prepared; SKv4 is a separate dataset")
    assert all(sha(path) == expected for path, expected in paths)


def test_failed_candidates_are_not_promoted_and_original_demo_geometry_stays_exact():
    decision = read("decision.json")
    assert decision["promotedMethod"] is None
    for method in ("junction", "ensemble"):
        assert decision["methods"][method]["eligible"] is False
        assert not decision["methods"][method]["conditions"]["development/centerlineGain"]
        assert not decision["methods"][method]["conditions"]["regression/centerlineGain"]
        assert not decision["geometryFailures"][method]
    assert sha(ROOT / "dist/data/floorplans.json") == "28cc272063e44de60852d31bef5cc9aecbcf38b72f0241034edddbedeb6890a0"
    assert sha(ROOT / "RoomPlannerBeforeStructure.html") == "a19a3f5a855917f497ae83692662a4c1ff55b52f94cc2cc9b24c65848dd796c9"
    profile, method, current = structure_policy()
    assert method == "ensemble" and profile == {"junction_threshold": 0.4, "line_support": 0.85}
    assert current["promotedMethod"] is None


def test_every_embedded_sample_has_actual_source_and_finite_geometric_evidence():
    import numpy as np
    data = json.loads((ROOT / "dist/data/structure_samples.json").read_text())
    original = json.loads((ROOT / "dist/data/floorplans.json").read_text())
    assert len(data["samples"]) == 3
    for sample, before in zip(data["samples"], original["samples"]):
        assert sample["id"] == before["id"]
        assert sample["imageSha256"] == sha(ROOT / "dist" / before["image"])
        for method in ("junction", "ensemble"):
            graph = sample[method]["structure"]
            assert graph["junctions"] and graph["lines"]
            assert graph["geometryPromoted"] is False
            assert graph["rawHawpLines"] > 0
            for line in graph["lines"]:
                points = np.asarray(line["points"])
                assert points.shape == (2, 2) and np.isfinite(points).all()
                assert np.all((points[:, 0] >= 0) & (points[:, 0] <= sample["imageSize"]["width"]))
                assert np.all((points[:, 1] >= 0) & (points[:, 1] <= sample["imageSize"]["height"]))


def test_policy_rejects_changed_source_or_unlinked_decision(tmp_path, monkeypatch):
    from floorplan_backend import structure_service
    for name in ("selection.json", "decision.json", "development.json", "regression.json"):
        (tmp_path / name).write_bytes((DIRECTORY / name).read_bytes())
    selection = read("selection.json")
    selection["sourceSha256"]["floorplan_backend/structure_decoder.py"] = "0" * 64
    (tmp_path / "selection.json").write_text(json.dumps(selection))
    monkeypatch.setattr(structure_service, "DIRECTORY", tmp_path)
    with pytest.raises(ValueError, match="changed"):
        structure_service.structure_policy()
