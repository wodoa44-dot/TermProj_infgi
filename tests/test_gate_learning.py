"""Guard study separation, geometry targets and released inference artifacts."""
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from floorplan_backend.gate_learning.data import ROOT, STUDY, read, sha, geometry_targets, gaussian_points
from floorplan_backend.gate_learning.model import keypoint_loss
from floorplan_backend.gate_learning.cache import targets
from floorplan_backend.gate_learning.train import summarize


def test_fixed_cohort_is_disjoint_and_uses_official_splits():
    manifest = read(STUDY / "manifest.json")
    counts = {key: sum(s["partition"] == key for s in manifest["samples"]) for key in ("train", "validation", "test")}
    assert counts == {"train": 64, "validation": 16, "test": 20}
    assert len({s["sourceId"] for s in manifest["samples"]}) == 100
    assert len({s["imageSha256"] for s in manifest["samples"]}) == 100
    excluded = set(manifest["excludedPreviouslyUsedNumericIds"])
    assert not {s["sourceId"].split("/")[-1] for s in manifest["samples"]} & excluded
    official = read(ROOT / "docs/model_evaluation/official_splits.json")["splits"]
    for sample in manifest["samples"]:
        assert sample["official_folder"].strip("/") in {f.strip("/") for f in official[sample["officialSplit"]]["folders"]}


def test_target_has_physical_opening_gap_and_native_orientation():
    row = {"frame": 100, "gt": {"walls": [
        {"start": [10, 50], "end": [90, 50], "thickness": 3,
         "openings": [{"type": "door", "center": [50, 50], "width": 12}]}]}}
    wall, icons, line, junctions = geometry_targets(row, (100, 100))
    assert wall[50, 20] and not wall[50, 50] and icons[50, 50] == 2
    assert line[50, 20] and not line[50, 50]
    assert {point[0] for point in junctions} == {1, 3}
    shape = gaussian_points(junctions, (128, 128), (100, 100), channels=1)
    assert (shape == 1).sum() == 2
    assert shape.shape == (1, 128, 128)


def test_test_annotations_are_refused_by_training_target_loader():
    with pytest.raises(ValueError, match="unavailable to training"):
        targets({"partition": "test"}, {}, "cpu")


def test_focal_heatmaps_supply_positive_and_negative_gradients():
    prediction = torch.zeros(1, 1, 16, 16, requires_grad=True)
    truth = torch.zeros_like(prediction)
    truth[0, 0, 8, 8] = 1
    loss = keypoint_loss(prediction, truth)
    loss.backward()
    assert prediction.grad[0, 0, 8, 8] < 0
    assert prediction.grad[0, 0, 0, 0] > 0


def test_real_gradient_verification_respects_training_stages():
    report = read(STUDY / "gradient_verification.json")
    assert report["initialFinalWallMaskExact"] and report["initialWallLogitsExact"]
    assert report["initialJunctionLogitsExact"] and report["openingMasksExact"]
    assert report["stages"]["gate"]["parameterAbsoluteDelta"]["cubi"] == 0
    assert report["stages"]["gate"]["parameterAbsoluteDelta"]["hawp"] == 0
    assert all(value > 0 for value in report["stages"]["joint"]["parameterAbsoluteDelta"].values())


def test_checkpoint_selection_is_validation_only_and_precedes_test():
    from datetime import datetime
    frozen = read(STUDY / "selection.json")
    result = read(STUDY / "test_results.json")
    assert frozen["testLabelsUsed"] is False
    assert frozen["manifestSha256"] == sha(STUDY / "manifest.json")
    assert frozen["protocolSha256"] == sha(STUDY / "protocol.json")
    assert result["selectionSha256"] == sha(STUDY / "selection.json")
    assert datetime.fromisoformat(frozen["frozenAtUtc"]) < datetime.fromisoformat(result["finishedAtUtc"])
    for stage in ("gate", "joint"):
        training = read(STUDY / (stage + "_training.json"))
        assert training["testLabelsUsed"] is False
        assert not set(training["trainingIds"] + training["validationIds"]) & set(result["imageOrder"])
        scores = [e["validation"]["validationScore"] for e in training["epochs"]]
        assert training["bestEpoch"] == int(np.argmax(scores)) + 1


def test_test_metrics_recompute_and_preserve_all_failures():
    report = read(STUDY / "test_results.json")
    for arm, result in report["arms"].items():
        assert len(result["rows"]) == 20
        assert [r["id"] for r in result["rows"]] == report["imageOrder"]
        assert summarize(result["rows"]) == result["aggregate"]
        assert result["aggregate"]["openingMasksUnchanged"]
        assert result["aggregate"]["newWallInPredictedOpenings"] == 0
    for stage in ("gate", "joint"):
        assert all(sum(item[k] for k in ("wins", "ties", "losses")) == 20
                   for item in report["pairedAgainstPretrained"][stage].values())
    assert report["pairedAgainstPretrained"]["joint"]["centerline"]["losses"] > 0
    assert not report["publicModelPromotion"]


def test_learned_artifacts_are_small_safe_offsets_not_backbones():
    manifest = read(ROOT / "assets/gate_pilot/manifest.json")
    for stage, record in manifest["arms"].items():
        path = ROOT / record["path"]
        assert sha(path) == record["sha256"] and path.stat().st_size == record["bytes"]
        with np.load(path, allow_pickle=False) as values:
            assert all(np.isfinite(values[key]).all() for key in values.files)
            assert all(key.startswith(("replace::fusion.", "offset::native.")) for key in values.files)
            assert all("backbone" not in key for key in values.files)
            if stage == "gate":
                assert not any(key.startswith("offset::") for key in values.files)
