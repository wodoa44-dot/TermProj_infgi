"""Independent V3 checks of reused development evidence and a third new test.

No predictions, downloads, artifact rewrites or timing measurements occur here.
The original V1/V2 metric and paired-resampling oracles are reused as checks.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
from statistics import median

import pytest
from test_rotation_protocol import assert_source_mapping as check_rotation_sources

PROJECT = Path(__file__).resolve().parents[1]
DIRECTORY = PROJECT / "docs/conservative_improvement"
PARENT = PROJECT / "docs/rotation_improvement"
DATA = PROJECT / "floorplan_backend/data/evaluation"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact(name):
    path = DIRECTORY / name
    if not path.is_file():
        pytest.skip(f"Actual conservative experiment artifact not generated: {name}")
    return read_json(path)


def assert_source_mapping(mapping):
    check_rotation_sources(mapping)
    required = {"floorplan_backend/conservative_evaluation.py", "floorplan_backend/prepare_conservative.py",
                "floorplan_backend/acquire_recognition_mirror.py", "floorplan_backend/prepare_evaluation.py"}
    assert required <= set(mapping)
    for relative, expected in mapping.items():
        assert hashlib.sha256((PROJECT / relative).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == expected


def test_third_plan_excludes_all_eighty_three_prior_images():
    development, plan = artifact("development_manifest.json"), artifact("test_plan.json")
    previous = read_json(PARENT / "manifest.json")
    seen = set(previous["selection"]["excluded_previous_folders"]) | {s["official_folder"] for s in previous["samples"]}
    hashes = set(previous["selection"]["excluded_previous_image_hashes"]) | {s["image_sha256"] for s in previous["samples"]}
    assert len(seen) == len(hashes) == 83
    assert plan["selection"]["previous_manifest_sha256"] == digest(PARENT / "manifest.json")
    assert seen <= set(plan["selection"]["excluded_previous_folders"])
    assert hashes <= set(plan["selection"]["excluded_previous_image_hashes"])
    assert plan["seed"] == 2042
    assert len(development["samples"]) == len(plan["samples"]) == 20
    assert {s["partition"] for s in development["samples"]} == {"development"}
    assert all(s["partition"] == "holdout" and s["split"] == "test" for s in plan["samples"])
    planned = {s["official_folder"] for s in plan["samples"]}
    assert len(planned) == 20 and not planned & seen
    official_path = PROJECT / "docs/model_evaluation/official_splits.json"
    official = read_json(official_path)["splits"]["test"]
    # The historical Windows record hashed CRLF bytes; Git checks out LF on Linux.
    # Verify only the two exact line-ending encodings, never arbitrary JSON changes.
    raw_split = official_path.read_bytes()
    windows_split = raw_split.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    assert plan["selection"]["officialSplitsSha256"] in {
        hashlib.sha256(raw_split).hexdigest(), hashlib.sha256(windows_split).hexdigest()}
    assert planned <= set(official["folders"])
    counts = Counter(s["category"] for s in plan["samples"])
    assert dict(counts) == plan["selection"]["testCategoryCounts"]
    assert sorted(counts.values()) == [6, 7, 7]
    identity = lambda samples: {(s["id"], s["official_folder"], s["image_sha256"], s["annotation_sha256"]) for s in samples}
    assert identity(development["samples"]) == identity(s for s in previous["samples"] if s["partition"] == "development")


def test_acquired_third_test_members_and_bytes_match_the_plan():
    manifest, plan = artifact("manifest.json"), artifact("test_plan.json")
    assert manifest["selection"]["testPlanSha256"] == digest(DIRECTORY / "test_plan.json")
    assert Counter(s["partition"] for s in manifest["samples"]) == {"development": 20, "holdout": 20}
    fresh = [s for s in manifest["samples"] if s["partition"] == "holdout"]
    assert {(s["id"], s["official_folder"]) for s in fresh} == {(s["id"], s["official_folder"]) for s in plan["samples"]}
    assert not {s["image_sha256"] for s in fresh} & set(plan["selection"]["excluded_previous_image_hashes"])
    assert len({s["image_sha256"] for s in fresh}) == 20
    files = []
    for sample in manifest["samples"]:
        for key in ("image", "annotation"):
            path = (DATA / sample[key]).resolve()
            assert path.is_relative_to(DATA.resolve())
            files.append((path, sample[key + "_sha256"]))
    if any(not path.is_file() for path, _ in files):
        pytest.skip("Optional local conservative image/SVG assets absent")
    for path, expected in files:
        assert digest(path) == expected


def test_reused_development_metrics_and_measurement_provenance_are_exact():
    grid, selection, protocol = artifact("development_grid.json"), artifact("selection.json"), artifact("protocol.json")
    parent_path = PARENT / "development_grid.json"
    parent = read_json(parent_path)
    reuse = grid["developmentReuse"]
    assert grid["predictionRecomputed"] is False
    assert reuse == selection["developmentReuse"]
    assert reuse["reportPath"] == protocol["development_reuse"]["reportPath"] == "docs/rotation_improvement/development_grid.json"
    assert reuse["reportSha256"] == protocol["development_reuse"]["reportSha256"] == digest(parent_path)
    assert reuse["measurementManifestSha256"] == parent["manifestSha256"]
    assert reuse["measurementProtocolSha256"] == parent["protocolSha256"]
    assert reuse["measurementSourceSha256"] == grid["measuredDevelopmentSourceSha256"] == parent["sourceSha256"]
    assert reuse["measurementEnvironment"] == parent["environment"]
    assert reuse["measurementGeneratedAtUtc"] == parent["generatedAtUtc"]
    for key in ("headResults", "baseline", "samples", "sourceBinding", "checkpointSha256"):
        assert grid[key] == parent[key], key
    assert datetime.fromisoformat(parent["generatedAtUtc"]) <= datetime.fromisoformat(grid["generatedAtUtc"])
    assert_source_mapping(grid["sourceSha256"])
    assert selection["sourceSha256"] == grid["sourceSha256"]


def test_conservative_reselection_obeys_frozen_development_budget(monkeypatch):
    import test_rotation_protocol as rotation
    protocol, previous = artifact("protocol.json"), read_json(PARENT / "protocol.json")
    assert protocol["maximum_precision_drop"] == {"Wall": .05, "Door": .04}
    assert previous["maximum_precision_drop"] == {"Wall": .05, "Door": .08}
    assert protocol["minimum_development_gain"] == previous["minimum_development_gain"]
    assert protocol["bias_grid"] == previous["bias_grid"] == [0., .25, .5, .75, 1.]
    monkeypatch.setattr(rotation, "DIRECTORY", DIRECTORY)
    monkeypatch.setattr(rotation, "assert_source_mapping", assert_source_mapping)
    rotation.test_rotation_development_decision_and_compute_metadata_are_reproducible()


def test_third_fresh_paired_result_has_independent_metrics_and_difference_intervals(monkeypatch):
    import test_recognition_protocol as first
    report, selection = artifact("paired_test.json"), artifact("selection.json")
    assert report["developmentReuse"] == selection["developmentReuse"]
    monkeypatch.setattr(first, "DIRECTORY", DIRECTORY)
    monkeypatch.setattr(first, "assert_source_mapping", assert_source_mapping)
    first.test_actual_paired_report_metrics_hashes_and_resampling_are_recomputable()


def test_recorded_complete_call_timing_is_paired_and_recomputable():
    timing = artifact("timing.json")
    assert timing["selectionSha256"] == digest(DIRECTORY / "selection.json")
    development = artifact("development_manifest.json")["samples"]
    expected = [development[index] for index in (0, 9, 19)]
    assert len(timing["samples"]) == 3
    assert [row["id"] for row in timing["samples"]] == [row["id"] for row in expected]
    for row, original in zip(timing["samples"], expected):
        assert row["imageSha256"] == original["image_sha256"]
        assert row["baselineSeconds"] > 0 and row["candidateSeconds"] > 0
    baseline = median(row["baselineSeconds"] for row in timing["samples"])
    candidate = median(row["candidateSeconds"] for row in timing["samples"])
    assert timing["baselineMedianSeconds"] == pytest.approx(baseline, abs=1e-12)
    assert timing["candidateMedianSeconds"] == pytest.approx(candidate, abs=1e-12)
    assert timing["medianRatio"] == pytest.approx(candidate / baseline, abs=1e-12)
