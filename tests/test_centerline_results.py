"""Audit frozen joint metrics, failed trials and unchanged historical controls."""
from pathlib import Path
import hashlib
import json

import pytest

from floorplan_backend.evaluate_centerline import aggregate, source_hashes, joint_progress
from floorplan_backend.fragment_service import fragment_policy

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "docs/centerline_improvement"


def read(name):
    return json.loads((DIRECTORY / name).read_text(encoding="utf8"))


def test_full_denominators_frozen_sources_and_journals_are_preserved():
    development, regression, selection = read("development.json"), read("regression.json"), read("selection.json")
    assert len(development["rows"]) == 400
    assert len(regression["rows"]) == 120
    assert len({row["id"] for row in regression["rows"]}) == 20
    assert source_hashes() == development["sourceSha256"] == regression["sourceSha256"] == selection["sourceSha256"]
    for name, result in (("development", development), ("regression", regression)):
        journal = DIRECTORY / (name + ".ndjson")
        assert [json.loads(line) for line in journal.read_text().splitlines()] == result["rows"]
        assert aggregate(result["rows"]) == result["aggregate"]
    assert regression["selectionSha256"] == hashlib.sha256((DIRECTORY / "selection.json").read_bytes()).hexdigest()


def test_historical_control_metrics_are_exact_and_failed_trial_is_linked():
    old = json.loads((ROOT / "docs/structure_v2/regression.json").read_text())
    previous = {(row["id"], row["method"]): row for row in old["rows"]}
    current = read("regression.json")
    for row in current["rows"]:
        if row["method"] in ("baseline", "previous_v2"):
            method = "baseline" if row["method"] == "baseline" else "ensemble_v2"
            assert row["metrics"] == previous[row["id"], method]["metrics"]
    trial = ROOT / "docs/fragment_improvement/selection.json"
    assert current["prototypeSelectionSha256"] == hashlib.sha256(trial.read_bytes()).hexdigest()
    assert not all(json.loads(trial.read_text())["selected"]["taskGates"].values())


def test_decision_discloses_joint_progress_separately_from_effect_size_and_deployment():
    selection, decision = fragment_policy()
    regression, protocol = read("regression.json"), read("protocol.json")
    candidate = next(value for value in regression["aggregate"].values() if value["method"] == "graph_guarded")
    assert decision["jointProgress"] == (selection["selected"]["jointProgress"] and joint_progress(candidate, regression["aggregate"]["previous_v2"], protocol))
    assert decision["taskTargetMet"] == (all(selection["selected"]["taskGates"].values()) and all(regression["taskGates"].values()))
    assert protocol["taskTarget"]["centerlineF1MinimumDelta"] == 0.0005
    assert protocol["promotion"]["centerlineF1MinDelta"] == 0.005
    assert decision["promotedMethod"] is None
    assert not decision["eligible"]
    assert not decision["geometryFailures"]["graph_guarded"]


def test_original_demo_masks_and_independent_hawp_controls_stay_unchanged():
    assert hashlib.sha256((ROOT / "dist/data/floorplans.json").read_bytes()).hexdigest() == "28cc272063e44de60852d31bef5cc9aecbcf38b72f0241034edddbedeb6890a0"
    samples = json.loads((ROOT / "dist/data/fragment_samples.json").read_text())
    assert len(samples["samples"]) == 3
    for sample in samples["samples"]:
        for method in ("graph_guarded", "keep_all"):
            graph = sample[method]["structure"]
            assert graph["method"] == method
            assert graph["geometryPromoted"] is False
            assert graph["fragmentCounts"]["reviewed"] == len(graph["fragmentReviews"])
            for review in graph["fragmentReviews"]:
                if method == "graph_guarded" and review["decision"] == "retained":
                    assert review["attachment"]


def test_policy_refuses_changed_sources_without_running_any_model(tmp_path, monkeypatch):
    from floorplan_backend import fragment_service
    current = tmp_path / "current"
    current.mkdir()
    for name in ("selection.json", "decision.json"):
        (current / name).write_bytes((DIRECTORY / name).read_bytes())
    changed = read("decision.json")
    changed["sourceSha256"]["floorplan_backend/centerline_decoder.py"] = "0" * 64
    (current / "decision.json").write_text(json.dumps(changed))
    monkeypatch.setattr(fragment_service, "DIRECTORY", current)
    with pytest.raises(ValueError, match="sources changed"):
        fragment_service.fragment_policy()
