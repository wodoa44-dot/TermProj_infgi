"""Audit independent controls, paired denominators and frozen deployment gates."""
import hashlib
import json
from pathlib import Path

import pytest

from floorplan_backend.evaluate_topology import complete_aggregate, source_hashes
from floorplan_backend.topology_service import topology_policy

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "docs/structure_v2"


def read(name):
    return json.loads((DIRECTORY / name).read_text(encoding="utf-8"))


def test_frozen_development_and_regression_keep_every_profile_and_image():
    development, regression, selection = read("development.json"), read("regression.json"), read("selection.json")
    assert len(development["rows"]) == 300
    assert len(regression["rows"]) == 140
    assert len({row["id"] for row in regression["rows"]}) == 20
    assert complete_aggregate(development["rows"]) == development["aggregate"]
    assert complete_aggregate(regression["rows"]) == regression["aggregate"]
    assert development["sourceSha256"] == regression["sourceSha256"] == selection["sourceSha256"] == source_hashes()
    assert selection["developmentReportSha256"] == hashlib.sha256((DIRECTORY / "development.json").read_bytes()).hexdigest()
    assert regression["selectionSha256"] == hashlib.sha256((DIRECTORY / "selection.json").read_bytes()).hexdigest()
    identities = {item["id"]: item for item in read("manifest.json")["samples"]}
    for row in development["rows"] + regression["rows"]:
        sample = identities[row["id"]]
        assert row["imageSha256"] == sample["image_sha256"]
        assert row["annotationSha256"] == sample["annotation_sha256"]
    for partition, filename in (("development", "development.json"), ("holdout", "regression.json")):
        journal = (DIRECTORY / filename).with_suffix(".ndjson")
        assert [json.loads(line) for line in journal.read_text().splitlines()] == read(filename)["rows"]


def test_historical_measurements_match_and_hawp_controls_retain_false_positives():
    old = json.loads((ROOT / "docs/structure_improvement/regression.json").read_text())
    current = read("regression.json")
    old_rows = {(row["id"], row["method"]): row for row in old["rows"]}
    rows = {(row["id"], row["method"]): row for row in current["rows"]}
    for sample_id in {row["id"] for row in current["rows"]}:
        for before, after in (("baseline", "baseline"), ("junction", "old_junction"), ("ensemble", "old_ensemble")):
            assert old_rows[sample_id, before]["metrics"] == rows[sample_id, after]["metrics"]
        raw, selected = rows[sample_id, "hawp_raw"], rows[sample_id, "hawp_only"]
        assert selected["profile"]["score_threshold"] == 0.05
        assert raw["metrics"] == selected["metrics"]
        assert raw["semanticsAvailable"] is False
        assert raw["graphCounts"]["lines"] == raw["graphCounts"]["rawHawpLines"]
        assert raw["metrics"]["doorAndWindowMasksUnchanged"] is False


def test_partial_topology_gain_does_not_silently_relax_original_release_gates():
    selection, decision = topology_policy()
    assert decision["promotedMethod"] is None
    protocol = read("protocol.json")
    assert protocol["promotion"]["centerlineF1MinDelta"] == 0.005
    for method in ("junction_v2", "ensemble_v2"):
        conditions = decision["methods"][method]["conditions"]
        assert not decision["methods"][method]["eligible"]
        assert conditions["regression/junctionWithinBudget"]
        assert conditions["regression/openingMasksUnchanged"]
        assert not conditions["regression/centerlineGain"]
        assert not decision["geometryFailures"][method]
    assert not decision["methods"]["hawp_only"]["conditions"]["semanticObstacleModel"]
    assert hashlib.sha256((ROOT / "dist/data/floorplans.json").read_bytes()).hexdigest() == "28cc272063e44de60852d31bef5cc9aecbcf38b72f0241034edddbedeb6890a0"


def test_policy_rejects_unlinked_selection_and_changed_sources(tmp_path, monkeypatch):
    from floorplan_backend import topology_service
    for name in ("selection.json", "decision.json", "development.json", "regression.json", "diagnosis.json", "protocol.json", "manifest.json"):
        (tmp_path / name).write_bytes((DIRECTORY / name).read_bytes())
    monkeypatch.setattr(topology_service, "DIRECTORY", tmp_path)
    decision = read("decision.json")
    decision["sourceSha256"]["floorplan_backend/topology_decoder.py"] = "0" * 64
    (tmp_path / "decision.json").write_text(json.dumps(decision))
    with pytest.raises(ValueError, match="changed|linked"):
        topology_service.topology_policy()


def test_matched_profile_attribution_keeps_all_images_and_exact_main_output():
    ablation = read("edit_ablation.json")
    assert len(ablation["rows"]) == 40 * 5
    assert ablation["profile"] == read("selection.json")["selected"]["ensemble_v2"]["profile"]
    for partition in ("development", "holdout"):
        rows = [row for row in ablation["rows"] if row["partition"] == partition]
        assert complete_aggregate(rows) == ablation["aggregate"][partition]
        assert len({row["id"] for row in rows}) == 20
    main = {(row["id"], row["method"]): row for row in read("regression.json")["rows"]}
    for row in ablation["rows"]:
        if row["partition"] == "holdout" and row["method"] == "matched_ensemble":
            assert row["metrics"] == main[row["id"], "ensemble_v2"]["metrics"]
