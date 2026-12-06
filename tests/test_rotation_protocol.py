"""Independent rotation/blending and second-unseen-test protocol checks.

Known score maps and paired-bootstrap fixtures are not model measurements.
No downloads, new neural forwards or report mutations occur in these tests.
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
DIRECTORY = PROJECT / "docs/rotation_improvement"
DATA = PROJECT / "floorplan_backend/data/evaluation"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact(name):
    path = DIRECTORY / name
    if not path.is_file():
        pytest.skip(f"Actual rotation experiment artifact not generated: {name}")
    return read_json(path)


def test_second_test_excludes_all_sixty_three_previously_seen_images():
    manifest, plan = artifact("manifest.json"), artifact("test_plan.json")
    previous_path = PROJECT / "docs/recognition_improvement/manifest.json"
    previous = read_json(previous_path)
    seen = set(previous["selection"]["excluded_previous_folders"]) | {s["official_folder"] for s in previous["samples"]}
    hashes = set(previous["selection"]["excluded_previous_image_hashes"]) | {s["image_sha256"] for s in previous["samples"]}
    assert len(seen) == len(hashes) == 63
    assert manifest["selection"]["previous_manifest_sha256"] == digest(previous_path)
    assert seen <= set(manifest["selection"]["excluded_previous_folders"])
    assert hashes <= set(manifest["selection"]["excluded_previous_image_hashes"])
    assert manifest["selection"]["testPlanSha256"] == digest(DIRECTORY / "test_plan.json")
    samples = manifest["samples"]
    assert Counter(s["partition"] for s in samples) == {"development": 20, "holdout": 20}
    identity = lambda rows: {(s["id"], s["official_folder"], s["image_sha256"], s["annotation_sha256"]) for s in rows}
    assert identity(s for s in samples if s["partition"] == "development") == identity(s for s in previous["samples"] if s["partition"] == "development")
    fresh = [s for s in samples if s["partition"] == "holdout"]
    assert len({s["id"] for s in fresh}) == len({s["official_folder"] for s in fresh}) == 20
    assert not {s["official_folder"] for s in fresh} & seen
    assert not {s["image_sha256"] for s in fresh} & hashes
    assert {(s["id"], s["official_folder"]) for s in fresh} == {(s["id"], s["official_folder"]) for s in plan["samples"]}
    official = read_json(PROJECT / "docs/model_evaluation/official_splits.json")["splits"]["test"]
    assert all(s["split"] == "test" and s["official_folder"] in official["folders"] for s in fresh)
    categories = Counter(s["category"] for s in fresh)
    assert set(categories) == set(official["categories"])
    assert max(categories.values()) - min(categories.values()) <= 1


def test_acquired_rotation_images_and_annotations_match_recorded_hashes():
    manifest = artifact("manifest.json")
    files = []
    for sample in manifest["samples"]:
        for key in ("image", "annotation"):
            path = (DATA / sample[key]).resolve()
            assert path.is_relative_to(DATA.resolve())
            files.append((path, sample[key + "_sha256"]))
    if any(not path.is_file() for path, _ in files):
        pytest.skip("Optional developer rotation-evaluation data is absent")
    for path, expected in files:
        assert digest(path) == expected


@pytest.mark.parametrize("turns,rotated", [
    (0, [[.1, .2, .3], [.4, .5, .6]]),
    (1, [[.3, .6], [.2, .5], [.1, .4]]),
    (2, [[.6, .5, .4], [.3, .2, .1]]),
    (3, [[.4, .1], [.5, .2], [.6, .3]])])
def test_asymmetric_original_grid_is_restored_from_each_quarter_turn(turns, rotated):
    from floorplan_backend.rotation_wall import invert_wall_view
    expected = np.array([[.1, .2, .3], [.4, .5, .6]], dtype=np.float32)
    assert np.array_equal(invert_wall_view(np.array(rotated, dtype=np.float32), turns, (2, 3)), expected)


@pytest.mark.parametrize("alpha", [0., .25, .5, .75, 1.])
def test_wall_blend_matches_an_independent_full_class_distribution(alpha):
    import torch
    from floorplan_backend.refine_inference import head_evidence
    from floorplan_backend.rotation_wall import decode_rotation
    logits = torch.full((12, 1, 4), -100., dtype=torch.float32)
    logits[1, 0, 0] = np.log(.8)
    logits[2, 0, 0] = np.log(.2)
    logits[1, 0, 1] = logits[2, 0, 1] = 0
    logits[3, 0, 2] = logits[2, 0, 2] = 0
    for label, probability in ((0, .4), (2, .2), (3, .2), (4, .2)):
        logits[label, 0, 3] = np.log(probability)
    room = head_evidence(logits)
    icon = head_evidence(torch.zeros((11, 1, 4), dtype=torch.float32))
    evidence = {"binding": {"schemaVersion": 1, "imageSize": {"width": 4, "height": 1}},
                "wall_ensemble_probability": np.array([[.6, .5, .5, .6]], dtype=np.float32)}
    for prefix, group, head in (("wall", "room", room), ("door", "icon", icon)):
        for key, value in head.items():
            evidence[f"{group}_{key}" if key.startswith("baseline_") else f"{prefix}_{key}"] = value
    actual = decode_rotation(evidence, wall_alpha=alpha, door_bias=0)
    assert np.array_equal(actual["icon_mask"], evidence["icon_baseline_mask"])
    if alpha == 0:
        assert np.array_equal(actual["room_mask"], evidence["room_baseline_mask"])
        assert np.array_equal(actual["room_confidence"], evidence["room_baseline_confidence"])
    else:
        score = (np.float32(1-alpha) * room["target_probability"] + np.float32(alpha) * evidence["wall_ensemble_probability"]).astype(np.float32)
        non_target = [label for label in range(12) if label != 2]
        relative = logits[non_target].double().softmax(0).numpy()
        distribution = np.zeros((12, 1, 4), dtype=np.float64)
        distribution[non_target] = relative * (1-score.astype(np.float64))
        distribution[2] = score
        assert np.allclose(distribution.sum(0), 1., atol=1e-12)
        assert np.array_equal(actual["room_mask"], distribution.argmax(0).astype(np.uint8))
        assert np.allclose(actual["room_confidence"], distribution.max(0), atol=1e-6)
        assert actual["room_mask"][0, 1] == 1  # Lower non-target index wins an exact .5 tie.
        assert actual["room_mask"][0, 2] == 2  # Target precedes the equally scored class 3.


@pytest.mark.parametrize("case", ["test_matched_image_bootstrap_uses_the_same_resampled_indices",
    "test_identical_arms_have_zero_paired_difference_and_uncertainty",
    "test_absent_class_pairs_and_resamples_remain_undefined"])
def test_rotation_runner_preserves_independently_checked_paired_resampling(monkeypatch, case):
    import test_recognition_protocol as first
    from floorplan_backend.rotation_evaluation import paired_delta
    monkeypatch.setattr(first, "paired_helper", lambda: paired_delta)
    getattr(first, case)()


def assert_source_mapping(mapping):
    required = {"floorplan_backend/rotation_evaluation.py", "floorplan_backend/prepare_rotation.py",
        "floorplan_backend/rotation_wall.py", "floorplan_backend/refine_inference.py",
        "floorplan_backend/inference.py", "floorplan_backend/evaluate.py",
        "floorplan_backend/vendor/CubiCasa5k/floortrans/loaders/house.py",
        "floorplan_backend/vendor/CubiCasa5k/floortrans/loaders/svg_utils.py"}
    assert required <= set(mapping)
    for relative, expected in mapping.items():
        assert hashlib.sha256((PROJECT / relative).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == expected


def test_rotation_development_decision_and_compute_metadata_are_reproducible():
    from test_evaluation_protocol import assert_metric_record
    from test_recognition_protocol import assert_prediction_binding, independently_check_conditions
    grid, selection, protocol = artifact("development_grid.json"), artifact("selection.json"), artifact("protocol.json")
    manifest = artifact("development_manifest.json")
    assert selection["manifestSha256"] == grid["manifestSha256"] == digest(DIRECTORY / "development_manifest.json")
    assert selection["protocolSha256"] == grid["protocolSha256"] == digest(DIRECTORY / "protocol.json")
    assert selection["testPlanSha256"] == grid["testPlanSha256"] == digest(DIRECTORY / "test_plan.json")
    assert selection["developmentReportSha256"] == digest(DIRECTORY / "development_grid.json")
    assert selection["sourceSha256"] == grid["sourceSha256"]
    assert_source_mapping(grid["sourceSha256"])
    expected = {s["id"]: s for s in manifest["samples"]}
    assert grid["imageCount"] == len(grid["samples"]) == 20
    assert {s["id"] for s in grid["samples"]} == set(expected)
    for sample in grid["samples"]:
        assert sample["baselineMasksExact"] is True
        assert_prediction_binding(sample["evidenceBinding"], expected[sample["id"]])
        views = sample["rotationViews"]
        assert [view["quarterTurns"] for view in views] == [0, 1, 2, 3]
        width, height = (sample["evidenceBinding"]["imageSize"][axis] for axis in ("width", "height"))
        for view in views:
            assert view["originalOutputSize"] == ({"width": height, "height": width} if view["quarterTurns"] % 2 else {"width": width, "height": height})
        extra = sample["runtime"]["wallRotation"]
        assert extra["viewCount"] == 4
        assert extra["additionalViewsSeconds"] == pytest.approx(sum(v["seconds"] for v in views[1:]), abs=0.00001)
        assert extra["wholeEvidenceSeconds"] >= extra["additionalViewsSeconds"]
    for head in ("rooms", "icons"):
        assert set(grid["headResults"][head]) == {"0", "0.25", "0.5", "0.75", "1"}
        for variant in grid["headResults"][head].values():
            assert {row["id"] for row in variant["perImage"]} == set(expected)
            for row in variant["perImage"]:
                assert_metric_record(row["metrics"])
            assert_metric_record(variant["aggregate"])
            count = len(variant["aggregate"]["confusionMatrix"])
            pooled = [[sum(row["metrics"]["confusionMatrix"][r][c] for row in variant["perImage"])
                for c in range(count)] for r in range(count)]
            assert pooled == variant["aggregate"]["confusionMatrix"]
    eligible = []
    assert len(grid["grid"]) == 25
    for candidate in grid["grid"]:
        profile = candidate["profile"]
        assert profile["max_side"] == 768
        after = {"rooms": grid["headResults"]["rooms"][format(profile["wall_alpha"], "g")]["aggregate"],
                 "icons": grid["headResults"]["icons"][format(profile["door_bias"], "g")]["aggregate"]}
        checks = independently_check_conditions(grid["baseline"]["aggregate"], after, protocol, True)
        assert candidate["targetScore"] == pytest.approx((after["rooms"]["classIoU"]["Wall"] + after["icons"]["classIoU"]["Door"]) / 2)
        assert candidate["conditions"] == checks and candidate["eligible"] == all(checks.values())
        if candidate["eligible"]:
            eligible.append(candidate)
    assert selection["eligible"] == bool(eligible)
    assert selection["profile"] == grid["selected"]["profile"]
    if eligible:
        selected = next(c for c in eligible if c["profile"] == selection["profile"])
        assert all(selected["targetScore"] >= c["targetScore"] for c in eligible)
        for tied in [c for c in eligible if c["targetScore"] == selected["targetScore"]]:
            assert sum(abs(selected["profile"][key]) for key in ("wall_alpha", "door_bias")) <= sum(abs(tied["profile"][key]) for key in ("wall_alpha", "door_bias"))
    assert datetime.fromisoformat(grid["generatedAtUtc"]) <= datetime.fromisoformat(selection["frozen_at_utc"])


def test_second_fresh_paired_report_reuses_independent_metric_and_ci_oracle(monkeypatch):
    import test_recognition_protocol as first
    artifact("paired_test.json")
    monkeypatch.setattr(first, "DIRECTORY", DIRECTORY)
    monkeypatch.setattr(first, "assert_source_mapping", assert_source_mapping)
    first.test_actual_paired_report_metrics_hashes_and_resampling_are_recomputable()
