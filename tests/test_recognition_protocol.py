"""Independent paired-recognition checks; no downloads or neural inference.

Known-logit fixtures test numerical decoding, not model accuracy. Artifact
checks skip explicitly until the corresponding real experiment exists.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
DIRECTORY = PROJECT / "docs/recognition_improvement"
DATA = PROJECT / "floorplan_backend/data/evaluation"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact(name):
    path = DIRECTORY / name
    if not path.is_file():
        pytest.skip(f"Real recognition artifact not generated yet: {name}")
    return read_json(path)


def test_development_data_and_fresh_test_plan_are_separate_before_inference():
    development, plan = artifact("development_manifest.json"), artifact("test_plan.json")
    old = read_json(PROJECT / "docs/model_evaluation/manifest.json")
    legacy = read_json(PROJECT / "floorplan_backend/provenance.json")["dataset"]["samples"]
    seen = {s["official_folder"] for s in old["samples"]} | {s["official_folder"] for s in legacy}
    assert len(development["samples"]) == len(plan["samples"]) == 20
    assert all(s["partition"] == "development" and s["split"] == "val" for s in development["samples"])
    assert all(s["partition"] == "holdout" and s["split"] == "test" for s in plan["samples"])
    assert not {s["official_folder"] for s in plan["samples"]} & seen
    assert len({s["id"] for s in plan["samples"]}) == len({s["official_folder"] for s in plan["samples"]}) == 20
    official = read_json(PROJECT / "docs/model_evaluation/official_splits.json")["splits"]
    assert all(s["official_folder"] in official["test"]["folders"] for s in plan["samples"])


def test_fresh_test_excludes_all_previously_inspected_paths_and_images():
    manifest = artifact("manifest.json")
    old_path = PROJECT / "docs/model_evaluation/manifest.json"
    old = read_json(old_path)
    legacy = read_json(PROJECT / "floorplan_backend/provenance.json")["dataset"]["samples"]
    excluded = {s["official_folder"] for s in old["samples"]} | {s["official_folder"] for s in legacy}
    old_hashes = {s["image_sha256"] for s in old["samples"]}
    old_hashes.update(s["files"][0]["sha256"] for s in legacy)
    assert manifest["selection"]["previous_manifest_sha256"] == sha256(old_path)
    assert excluded <= set(manifest["selection"]["excluded_previous_folders"])
    assert old_hashes <= set(manifest["selection"]["excluded_previous_image_hashes"])
    samples = manifest["samples"]
    assert Counter(s["partition"] for s in samples) == {"development": 20, "holdout": 20}
    assert len({s["id"] for s in samples}) == len({s["official_folder"] for s in samples}) == 40
    identity = lambda samples: {(s["id"], s["official_folder"], s["image_sha256"], s["annotation_sha256"]) for s in samples}
    assert identity(s for s in samples if s["partition"] == "development") == identity(s for s in old["samples"] if s["partition"] == "development")
    official = read_json(PROJECT / "docs/model_evaluation/official_splits.json")["splits"]
    fresh = [s for s in samples if s["partition"] == "holdout"]
    planned = artifact("test_plan.json")["samples"]
    assert {(s["id"], s["official_folder"]) for s in fresh} == {(s["id"], s["official_folder"]) for s in planned}
    assert not {s["official_folder"] for s in fresh} & excluded
    assert not {s["image_sha256"] for s in fresh} & old_hashes
    for sample in fresh:
        assert sample["split"] == "test"
        assert sample["official_folder"] in official["test"]["folders"]
    categories = Counter(s["category"] for s in fresh)
    assert set(categories) == set(official["test"]["categories"])
    assert max(categories.values()) - min(categories.values()) <= 1


def test_actual_recognition_assets_match_the_frozen_manifest_when_available():
    manifest = artifact("manifest.json")
    files = []
    for sample in manifest["samples"]:
        for key in ("image", "annotation"):
            path = (DATA / sample[key]).resolve()
            assert path.is_relative_to(DATA.resolve())
            files.append((path, sample[key + "_sha256"]))
    missing = [path for path, _ in files if not path.is_file()]
    if missing:
        pytest.skip(f"Optional recognition image/SVG data absent: {len(missing)} files")
    for path, expected in files:
        assert sha256(path) == expected, path


@pytest.mark.parametrize("classes", [12, 11])
@pytest.mark.parametrize("bias", [0.0, 0.5, -0.5])
def test_compact_decoder_against_direct_known_logits(classes, bias):
    """Check exact ties and a softmax near-tie independently of cache arithmetic."""
    import torch
    from floorplan_backend.refine_inference import decode_evidence, head_evidence
    logits = torch.full((classes, 1, 6), -100.0, dtype=torch.float32)
    logits[1, 0, 0] = logits[2, 0, 0] = 0
    logits[3, 0, 1] = logits[2, 0, 1] = 0
    logits[1, 0, 2] = 0
    logits[2, 0, 2] = 1e-8
    logits[1, 0, 3] = 0
    logits[2, 0, 3] = -.2
    logits[3, 0, 4] = 0
    logits[2, 0, 4] = .2
    logits[4, 0, 5] = .9
    logits[1, 0, 5] = .8
    logits[2, 0, 5] = -.2
    baseline_confidence, baseline = logits.softmax(0).max(0)
    assert baseline[0, 2].item() == 1 and logits.argmax(0)[0, 2].item() == 2
    head = head_evidence(logits)
    # Fill the untouched head with an equivalent known fixture as well.
    other_classes = 11 if classes == 12 else 12
    other = head_evidence(torch.zeros((other_classes, 1, 6), dtype=torch.float32))
    evidence = {"binding": {"schemaVersion": 1, "imageSize": {"width": 6, "height": 1}}}
    for prefix, group, values in (("wall", "room", head if classes == 12 else other),
                                  ("door", "icon", head if classes == 11 else other)):
        for key, value in values.items():
            evidence[f"{group}_{key}" if key.startswith("baseline_") else f"{prefix}_{key}"] = value
    decoded = decode_evidence(evidence, wall_bias=bias if classes == 12 else 0,
                              door_bias=bias if classes == 11 else 0)
    group = "room" if classes == 12 else "icon"
    if bias == 0:
        assert np.array_equal(decoded[group + "_mask"], baseline.numpy())
        assert np.array_equal(decoded[group + "_confidence"], baseline_confidence.numpy())
    else:
        changed = logits.clone()
        changed[2] += bias
        assert np.array_equal(decoded[group + "_mask"], changed.argmax(0).numpy())
        assert np.allclose(decoded[group + "_confidence"], changed.softmax(0).max(0).values.numpy(), atol=1e-6)


def paired_helper():
    module = pytest.importorskip("floorplan_backend.refine_evaluation",
                                reason="Paired recognition runner is not available yet")
    return module.paired_delta


def test_matched_image_bootstrap_uses_the_same_resampled_indices():
    """Every matched replicate improves exactly .1 despite heterogeneous images."""
    paired_delta = paired_helper()
    baseline = [np.array([[0, 0, 0], [0, 0, 0], [9, 0, 1]]),
                np.array([[0, 0, 0], [0, 0, 0], [1, 0, 9]])]
    candidate = [np.array([[0, 0, 0], [0, 0, 0], [8, 0, 2]]),
                 np.array([[0, 0, 0], [0, 0, 0], [0, 0, 10]])]
    result = paired_delta(baseline, candidate, class_id=2, repetitions=200, seed=2039)
    assert result["baselineIoU"] == pytest.approx(.5)
    assert result["candidateIoU"] == pytest.approx(.6)
    assert result["delta"] == pytest.approx(.1)
    assert result["interval"]["lower"] == pytest.approx(.1)
    assert result["interval"]["upper"] == pytest.approx(.1)
    assert result["interval"]["definedReplicates"] == 200
    assert result["pairedDefinedImages"] == 2
    assert (result["win"], result["tie"], result["loss"]) == (2, 0, 0)
    assert result == paired_delta(baseline, candidate, class_id=2, repetitions=200, seed=2039)


def test_identical_arms_have_zero_paired_difference_and_uncertainty():
    paired_delta = paired_helper()
    matrices = [np.array([[2, 1, 0], [0, 0, 0], [9, 0, 1]]),
                np.array([[5, 0, 1], [0, 0, 0], [1, 0, 9]])]
    result = paired_delta(matrices, matrices, class_id=2, repetitions=200, seed=2039)
    assert result["delta"] == 0
    assert result["interval"]["lower"] == result["interval"]["upper"] == 0
    assert (result["win"], result["tie"], result["loss"]) == (0, 2, 0)


def test_absent_class_pairs_and_resamples_remain_undefined():
    paired_delta = paired_helper()
    empty = [np.zeros((3, 3), dtype=np.int64)] * 2
    result = paired_delta(empty, empty, class_id=2, repetitions=100, seed=2039)
    assert result["delta"] is None
    assert result["interval"]["lower"] is result["interval"]["upper"] is None
    assert result["interval"]["definedReplicates"] == 0
    assert result["pairedDefinedImages"] == 0 and result["undefinedPairedImages"] == 2
    assert (result["win"], result["tie"], result["loss"]) == (0, 0, 0)


def assert_prediction_binding(binding, record):
    expected_checkpoint = read_json(PROJECT / "floorplan_backend/provenance.json")["checkpoint"]["sha256"]
    assert binding["imageSha256"] == record["image_sha256"]
    assert binding["checkpointSha256"] == expected_checkpoint
    assert binding["maxInputSide"] == 768
    assert binding["targetIndices"] == {"Wall": 2, "Door": 2}
    assert binding["device"] == "cpu"
    for relative, expected in binding["sourceSha256"].items():
        actual = hashlib.sha256((PROJECT / relative).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        assert actual == expected, relative


def assert_source_mapping(mapping):
    required = {"floorplan_backend/refine_evaluation.py", "floorplan_backend/prepare_recognition.py",
        "floorplan_backend/refine_inference.py", "floorplan_backend/inference.py", "floorplan_backend/evaluate.py",
        "floorplan_backend/vendor/CubiCasa5k/floortrans/loaders/house.py",
        "floorplan_backend/vendor/CubiCasa5k/floortrans/loaders/svg_utils.py"}
    assert required <= set(mapping)
    for relative, expected in mapping.items():
        assert hashlib.sha256((PROJECT / relative).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == expected


def independently_check_conditions(before, after, protocol, development):
    result = {}
    for head, label in (("rooms", "Wall"), ("icons", "Door")):
        original, changed = before[head], after[head]
        gain = changed["classIoU"][label] - original["classIoU"][label]
        result[label + "Gain"] = gain >= protocol["minimum_development_gain"][label] if development else gain > 0
        precision_floor = max(protocol["minimum_precision"][label],
            original["classPrecision"][label] - protocol["maximum_precision_drop"][label])
        result[label + "Precision"] = changed["classPrecision"][label] >= precision_floor
        means = []
        for metric in (original, changed):
            non_target = [value for name, value in metric["classIoU"].items()
                if name not in ("Background", "Empty", label) and value is not None]
            means.append(sum(non_target) / len(non_target))
        result[label + "NonTargetBudget"] = means[1] >= means[0] - protocol["maximum_non_target_miou_drop"]
    return result


def test_development_grid_and_selection_follow_only_declared_development_rules():
    from test_evaluation_protocol import assert_metric_record
    manifest, protocol = artifact("development_manifest.json"), artifact("protocol.json")
    grid, selection = artifact("development_grid.json"), artifact("selection.json")
    assert protocol["max_side"] == 768 and protocol["target_class_ids"] == {"rooms": 2, "icons": 2}
    assert selection["manifestSha256"] == grid["manifestSha256"] == sha256(DIRECTORY / "development_manifest.json")
    assert selection["protocolSha256"] == grid["protocolSha256"] == sha256(DIRECTORY / "protocol.json")
    assert selection["developmentReportSha256"] == sha256(DIRECTORY / "development_grid.json")
    assert selection["partition"] == grid["partition"] == "development"
    assert selection["testPlanSha256"] == grid["testPlanSha256"] == sha256(DIRECTORY / "test_plan.json")
    assert selection["sourceSha256"] == grid["sourceSha256"]
    assert_source_mapping(grid["sourceSha256"])
    assert grid["imageCount"] == len(grid["samples"]) == 20
    expected = {s["id"]: s for s in manifest["samples"] if s["partition"] == "development"}
    assert {s["id"] for s in grid["samples"]} == set(expected)
    for sample in grid["samples"]:
        assert_prediction_binding(sample["evidenceBinding"], expected[sample["id"]])
        assert sample["annotationSha256"] == expected[sample["id"]]["annotation_sha256"]
        assert sample["baselineMasksExact"] is True
    for head in ("rooms", "icons"):
        variants = grid["headResults"][head]
        assert set(variants) == {format(bias, "g") for bias in protocol["bias_grid"]}
        for variant in variants.values():
            assert len(variant["perImage"]) == 20
            assert {sample["id"] for sample in variant["perImage"]} == set(expected)
            for sample in variant["perImage"]:
                assert_metric_record(sample["metrics"])
            assert_metric_record(variant["aggregate"])
            count = len(variant["aggregate"]["confusionMatrix"])
            pooled = [[sum(sample["metrics"]["confusionMatrix"][r][c] for sample in variant["perImage"])
                for c in range(count)] for r in range(count)]
            assert pooled == variant["aggregate"]["confusionMatrix"]
    eligible = []
    for candidate in grid["grid"]:
        profile = candidate["profile"]
        assert profile["max_side"] == 768
        after = {"rooms": grid["headResults"]["rooms"][format(profile["wall_bias"], "g")]["aggregate"],
                 "icons": grid["headResults"]["icons"][format(profile["door_bias"], "g")]["aggregate"]}
        checks = independently_check_conditions(grid["baseline"]["aggregate"], after, protocol, True)
        assert candidate["targetScore"] == pytest.approx((after["rooms"]["classIoU"]["Wall"] + after["icons"]["classIoU"]["Door"]) / 2)
        assert checks == candidate["conditions"]
        assert candidate["eligible"] == all(checks.values())
        if candidate["eligible"]:
            eligible.append(candidate)
    assert selection["eligible"] == bool(eligible)
    assert selection["profile"] == grid["selected"]["profile"]
    if eligible:
        selected = next(c for c in eligible if c["profile"] == selection["profile"])
        assert all(selected["targetScore"] >= c["targetScore"] for c in eligible)
        for tied in [c for c in eligible if c["targetScore"] == selected["targetScore"]]:
            assert sum(abs(selected["profile"][key]) for key in ("wall_bias", "door_bias")) <= sum(abs(tied["profile"][key]) for key in ("wall_bias", "door_bias"))
    else:
        assert selection["profile"] == {"max_side": 768, "wall_bias": 0, "door_bias": 0}
    assert datetime.fromisoformat(grid["generatedAtUtc"]) <= datetime.fromisoformat(selection["frozen_at_utc"])


def test_available_cached_baseline_masks_equal_the_retained_original_predictions():
    """Read existing PNG/NPZ bytes only; no model call or cache regeneration."""
    from PIL import Image
    grid = artifact("development_grid.json")
    original = {s["id"]: s for s in read_json(PROJECT / "docs/model_evaluation/development_768.json")["samples"]}
    cache_paths = list(DATA.rglob("*.npz")) if DATA.is_dir() else []
    if not cache_paths:
        pytest.skip("Optional local prediction-evidence caches are absent")
    caches = {}
    for path in cache_paths:
        with np.load(path, allow_pickle=False) as archive:
            if "metadata_json" in archive:
                binding = json.loads(str(archive["metadata_json"].item()))
                caches.setdefault(binding.get("imageSha256"), []).append((path, binding))
    checked = 0
    for sample in grid["samples"]:
        matches = [(path, binding) for path, binding in caches.get(sample["imageSha256"], [])
                   if binding == sample["evidenceBinding"]]
        if not matches:
            pytest.skip(f"Matching optional prediction cache absent for {sample['id']}")
        with np.load(matches[0][0], allow_pickle=False) as archive:
            for group, field in (("room", "predictedRooms"), ("icon", "predictedIcons")):
                path = PROJECT / original[sample["id"]]["artifacts"][field]
                if not path.is_file():
                    pytest.skip("Optional original prediction PNGs are absent")
                with Image.open(path) as image:
                    assert np.array_equal(archive[group + "_baseline_mask"], np.asarray(image))
        checked += 1
    assert checked == 20


def target_counts(matrix):
    return (int(matrix[2][2]), sum(matrix[2]), sum(row[2] for row in matrix))


def target_iou(counts):
    correct, truth, predicted = counts
    return correct / (truth + predicted - correct) if truth + predicted - correct else None


def test_actual_paired_report_metrics_hashes_and_resampling_are_recomputable():
    from test_evaluation_protocol import assert_metric_record
    manifest, protocol = artifact("manifest.json"), artifact("protocol.json")
    selection, report = artifact("selection.json"), artifact("paired_test.json")
    assert report["manifestSha256"] == sha256(DIRECTORY / "manifest.json")
    assert report["protocolSha256"] == sha256(DIRECTORY / "protocol.json")
    assert report["selectionSha256"] == sha256(DIRECTORY / "selection.json")
    assert report["developmentReportSha256"] == sha256(DIRECTORY / "development_grid.json")
    assert report["developmentManifestSha256"] == selection["manifestSha256"] == sha256(DIRECTORY / "development_manifest.json")
    assert report["testPlanSha256"] == selection["testPlanSha256"] == sha256(DIRECTORY / "test_plan.json")
    assert report["sourceSha256"] == selection["sourceSha256"]
    assert_source_mapping(report["sourceSha256"])
    assert report["profile"] == selection["profile"] and selection["eligible"]
    assert datetime.fromisoformat(selection["frozen_at_utc"]) <= datetime.fromisoformat(report["generatedAtUtc"])
    expected = {s["id"]: s for s in manifest["samples"] if s["partition"] == "holdout"}
    assert report["imageCount"] == len(report["samples"]) == len(expected) == 20
    assert {s["id"] for s in report["samples"]} == set(expected)
    for sample in report["samples"]:
        original = expected[sample["id"]]
        assert sample["officialFolder"] == original["official_folder"]
        assert sample["annotationSha256"] == original["annotation_sha256"]
        assert_prediction_binding(sample["evidenceBinding"], original)
        for side in ("baseline", "candidate"):
            for head in ("rooms", "icons"):
                assert_metric_record(sample[side][head])
        for head, label, key in (("rooms", "Wall", "wall"), ("icons", "Door", "door")):
            before, after = sample["baseline"][head], sample["candidate"][head]
            recorded = sample["targetDelta"][key]
            assert recorded["baselineIoU"] == before["classIoU"][label]
            assert recorded["candidateIoU"] == after["classIoU"][label]
            for field, delta_key in (("classIoU", "delta"), ("classPrecision", "precisionDelta"), ("classRecall", "recallDelta")):
                expected_delta = after[field][label] - before[field][label] if after[field][label] is not None and before[field][label] is not None else None
                if expected_delta is None:
                    assert recorded[delta_key] is None
                else:
                    assert recorded[delta_key] == pytest.approx(expected_delta, abs=1e-12)
    for head, label in (("rooms", "wall"), ("icons", "door")):
        counts = {}
        for side in ("baseline", "candidate"):
            aggregate = report[side]["aggregate"][head]
            assert_metric_record(aggregate)
            size = len(aggregate["confusionMatrix"])
            pooled = [[sum(s[side][head]["confusionMatrix"][r][c] for s in report["samples"])
                       for c in range(size)] for r in range(size)]
            assert pooled == aggregate["confusionMatrix"]
            counts[side] = [target_counts(s[side][head]["confusionMatrix"]) for s in report["samples"]]
        paired = report["paired"][label]
        pooled_iou = {side: target_iou(tuple(sum(row[column] for row in counts[side]) for column in range(3)))
                      for side in ("baseline", "candidate")}
        assert paired["baselineIoU"] == pytest.approx(pooled_iou["baseline"])
        assert paired["candidateIoU"] == pytest.approx(pooled_iou["candidate"])
        assert paired["delta"] == pytest.approx(pooled_iou["candidate"] - pooled_iou["baseline"])
        differences = [target_iou(a)-target_iou(b) for b, a in zip(counts["baseline"], counts["candidate"])
                       if target_iou(a) is not None and target_iou(b) is not None]
        assert paired["pairedDefinedImages"] == len(differences)
        assert paired["undefinedPairedImages"] == len(report["samples"]) - len(differences)
        assert (paired["win"], paired["tie"], paired["loss"]) == (
            sum(d > 1e-12 for d in differences), sum(abs(d) <= 1e-12 for d in differences), sum(d < -1e-12 for d in differences))
        generator = np.random.default_rng(paired["seed"])
        sampled = []
        for _ in range(paired["repetitions"]):
            indices = generator.integers(0, len(report["samples"]), len(report["samples"]))
            values = [target_iou(tuple(sum(counts[side][i][column] for i in indices) for column in range(3)))
                      for side in ("baseline", "candidate")]
            if all(value is not None for value in values):
                sampled.append(values[1]-values[0])
        assert paired["interval"]["definedReplicates"] == len(sampled)
        if sampled:
            assert paired["interval"]["lower"] == pytest.approx(float(np.percentile(sampled, 2.5)), abs=1e-12)
            assert paired["interval"]["upper"] == pytest.approx(float(np.percentile(sampled, 97.5)), abs=1e-12)
    checks = independently_check_conditions(report["baseline"]["aggregate"], report["candidate"]["aggregate"], protocol, False)
    assert checks == report["promotion"]["conditions"]
    assert report["promotion"]["eligible"] == all(checks.values())
