"""Independent checks of recorded evaluation membership, assets and evidence.

These tests never download data, load a checkpoint or tune on holdout images.
Optional local asset verification skips explicitly when developer data is absent.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
REPORTS = PROJECT / "docs/model_evaluation"
BACKEND = PROJECT / "floorplan_backend"
DATA = BACKEND / "data/evaluation"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def within(path, parent):
    resolved = path.resolve()
    assert resolved.is_relative_to(parent.resolve()), f"Path escapes its data root: {path}"
    return resolved


def test_official_split_counts_categories_and_path_separation():
    """Review recorded source lists without importing the selection algorithm."""
    splits = read_json(REPORTS / "official_splits.json")["splits"]
    expected = {"train": 4200, "val": 400, "test": 400}
    sets = {}
    for name, count in expected.items():
        record = splits[name]
        folders = record["folders"]
        assert len(folders) == record["count"] == count
        assert len(set(folders)) == count
        assert dict(Counter(f.split("/")[0] for f in folders)) == record["categories"]
        assert len(record["sha256"]) == 64
        sets[name] = set(folders)
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not sets[first] & sets[second], (first, second)
    retained_test = {line.strip().strip("/") for line in
        (BACKEND / "samples/official_test_split.txt").read_text(encoding="utf-8").splitlines() if line.strip()}
    assert sets["test"] == retained_test


def test_selected_manifest_has_twenty_per_partition_and_excludes_legacy():
    """The final test subset cannot contain the three already inspected demos."""
    manifest = read_json(REPORTS / "manifest.json")
    splits = read_json(REPORTS / "official_splits.json")["splits"]
    legacy = {record["official_folder"] for record in
        read_json(BACKEND / "provenance.json")["dataset"]["samples"]}
    assert manifest["schemaVersion"] == 1
    assert manifest["selection"]["seed"] == 2039
    assert manifest["selection"]["count_per_partition"] == 20
    assert legacy <= set(manifest["selection"]["excluded_legacy_test_folders"])
    samples = manifest["samples"]
    assert Counter(s["partition"] for s in samples) == {"development": 20, "holdout": 20}
    assert len({s["id"] for s in samples}) == len({s["official_folder"] for s in samples}) == 40
    partition_hashes = {}
    for partition, official_split in (("development", "val"), ("holdout", "test")):
        chosen = [s for s in samples if s["partition"] == partition]
        for sample in chosen:
            assert sample["split"] == official_split
            assert sample["official_folder"] in splits[official_split]["folders"]
            assert sample["category"] == sample["official_folder"].split("/")[0]
            assert len(sample["image_sha256"]) == len(sample["annotation_sha256"]) == 64
        counts = Counter(s["category"] for s in chosen)
        assert set(counts) == set(splits[official_split]["categories"])
        assert max(counts.values()) - min(counts.values()) <= 1
        partition_hashes[partition] = {s["image_sha256"] for s in chosen}
        if partition == "holdout":
            assert not {s["official_folder"] for s in chosen} & legacy
    assert not partition_hashes["development"] & partition_hashes["holdout"], "Exact image-byte leakage"


def test_downloaded_evaluation_assets_match_manifest_when_available():
    """A Git clone without optional developer data cannot claim asset checks."""
    manifest = read_json(REPORTS / "manifest.json")
    files = []
    for sample in manifest["samples"]:
        for key in ("image", "annotation"):
            path = within(DATA / sample[key], DATA)
            files.append((path, sample[f"{key}_sha256"]))
    missing = [str(path.relative_to(PROJECT)) for path, _ in files if not path.is_file()]
    if missing:
        pytest.skip(f"Optional evaluation assets absent ({len(missing)} files); run prepare_evaluation.py")
    for path, expected in files:
        assert digest(path) == expected, path


def independent_ratios(matrix):
    """Calculate class ratios using Python integers/Fractions, not model helpers."""
    count = len(matrix)
    support = [sum(row) for row in matrix]
    predicted = [sum(matrix[row][column] for row in range(count)) for column in range(count)]
    result = {"iou": [], "precision": [], "recall": [], "support": support, "predicted": predicted}
    for index in range(count):
        correct = matrix[index][index]
        denominators = {"iou": support[index] + predicted[index] - correct,
                        "precision": predicted[index], "recall": support[index]}
        for key, denominator in denominators.items():
            result[key].append(Fraction(correct, denominator) if denominator else None)
    total = sum(support)
    result["accuracy"] = Fraction(sum(matrix[i][i] for i in range(count)), total) if total else None
    return result


def assert_ratio(actual, expected):
    if expected is None:
        assert actual is None
    else:
        assert actual == pytest.approx(float(expected), abs=0.0000011)


def assert_metric_record(metric):
    matrix = metric["confusionMatrix"]
    assert all(isinstance(value, int) and value >= 0 for row in matrix for value in row)
    names = list(metric["classIoU"])
    assert len(matrix) == len(names) and all(len(row) == len(names) for row in matrix)
    oracle = independent_ratios(matrix)
    for index, name in enumerate(names):
        for field, key in (("classIoU", "iou"), ("classPrecision", "precision"), ("classRecall", "recall")):
            assert_ratio(metric[field][name], oracle[key][index])
        assert metric["classSupportPixels"][name] == oracle["support"][index]
        assert metric["classPredictedPixels"][name] == oracle["predicted"][index]
    assert metric["evaluatedPixels"] == sum(oracle["support"])
    assert_ratio(metric["pixelAccuracy"], oracle["accuracy"])
    for field, values in (("meanIoU", oracle["iou"]),
                          ("meanIoUExcludingBackground", oracle["iou"][1:]),
                          ("macroPrecision", oracle["precision"]), ("macroRecall", oracle["recall"])):
        defined = [value for value in values if value is not None]
        assert_ratio(metric[field], sum(defined) / len(defined) if defined else None)


def test_metric_example_separates_absent_and_prediction_only_classes():
    """Prediction-only errors belong in mIoU; absent classes remain undefined."""
    from floorplan_backend.evaluate import metrics_from_confusion
    metric = metrics_from_confusion([[8, 1, 0, 0], [2, 3, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0]],
                                   ["Background", "Room", "Absent", "Prediction only"])
    assert_metric_record(metric)
    assert metric["classIoU"]["Absent"] is None
    assert metric["classIoU"]["Prediction only"] == 0
    assert metric["classRecall"]["Prediction only"] is None
    assert metric["classesInMean"] == 3


def test_pixel_pooling_is_distinct_from_equal_image_weighting():
    from floorplan_backend.evaluate import aggregate_confusions, metrics_from_confusion
    names = ["Background", "Room"]
    first, second = [[90, 10], [0, 0]], [[0, 0], [4, 0]]
    pooled = aggregate_confusions([first, second], names)
    assert_metric_record(pooled)
    assert_ratio(pooled["meanIoU"], Fraction(90, 104) / 2)
    image_mean = sum(metrics_from_confusion(matrix, names)["meanIoU"] for matrix in (first, second)) / 2
    assert image_mean == pytest.approx(0.225)
    assert pooled["meanIoU"] != pytest.approx(image_mean)


@pytest.mark.parametrize("filename,partition", [("development_768.json", "development"),
    ("development_1024.json", "development"), ("holdout_selected.json", "holdout")])
def test_recorded_metrics_are_independently_recomputable(filename, partition):
    path = REPORTS / filename
    if not path.is_file():
        pytest.skip(f"Actual {partition} evaluation report not generated: {filename}")
    report = read_json(path)
    manifest_path = REPORTS / "manifest.json"
    selected = {s["id"]: s for s in read_json(manifest_path)["samples"] if s["partition"] == partition}
    assert report["manifestSha256"] == digest(manifest_path)
    assert report["partition"] == partition
    assert report["imageCount"] == len(report["samples"]) == len(selected) == 20
    assert {s["id"] for s in report["samples"]} == set(selected)
    for sample in report["samples"]:
        original = selected[sample["id"]]
        assert sample["officialFolder"] == original["official_folder"]
        assert sample["imageSha256"] == original["image_sha256"]
        assert sample["annotationSha256"] == original["annotation_sha256"]
        for head in ("rooms", "icons"):
            assert_metric_record(sample[head])
            size = sample["runtime"]["outputSize"]
            assert sample[head]["evaluatedPixels"] + sample["ignoredGroundTruthPixels"][head] == size["width"] * size["height"]
    for head in ("rooms", "icons"):
        aggregate = report["aggregate"][head]
        assert_metric_record(aggregate)
        count = len(aggregate["confusionMatrix"])
        expected = [[sum(s[head]["confusionMatrix"][row][column] for s in report["samples"])
                     for column in range(count)] for row in range(count)]
        assert aggregate["confusionMatrix"] == expected


def test_holdout_references_frozen_development_evidence():
    holdout_path = REPORTS / "holdout_selected.json"
    if not holdout_path.is_file():
        pytest.skip("Actual holdout report not generated; no selection chronology is claimed")
    selection_path = REPORTS / "selection.json"
    selection, holdout = read_json(selection_path), read_json(holdout_path)
    assert selection["partition"] == "development"
    assert selection["rationale"].strip()
    assert holdout["selectionSha256"] == digest(selection_path)
    assert holdout["frozenDevelopmentSelection"] == selection
    assert holdout["maxInputSide"] == selection["selected_max_side"]
    manifest_hash = digest(REPORTS / "manifest.json")
    development = []
    for reference in selection["development_reports"]:
        path = within(REPORTS / reference["path"], REPORTS)
        assert digest(path) == reference["sha256"]
        report = read_json(path)
        assert report["partition"] == "development" and report["manifestSha256"] == manifest_hash
        development.append(report)
    assert {report["maxInputSide"] for report in development} == {768, 1024}
    frozen = datetime.fromisoformat(selection["frozen_at_utc"])
    assert all(datetime.fromisoformat(report["generatedAtUtc"]) <= frozen for report in development)
    assert frozen <= datetime.fromisoformat(holdout["generatedAtUtc"])
