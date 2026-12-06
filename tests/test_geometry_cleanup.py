"""Topology tests and read-only checks of actual exported CNN polygons.

Synthetic geometry fixtures verify repairs, not recognition or physical safety.
No neural forward, model download or real manifest rewrite occurs here.
"""
from copy import deepcopy
import json
from pathlib import Path

import pytest
from shapely import make_valid
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from floorplan_backend.geometry_cleanup import cleanup_sample, cleanup_manifest, sha256_bytes

ROOT = Path(__file__).resolve().parents[1]


def rectangle(x, y, width, height):
    return [[x, y], [x + width, y], [x + width, y + height], [x, y + height]]


def sample(regions):
    return {"id": "EXPLICIT_SYNTHETIC", "imageSize": {"width": 101, "height": 101},
            "rooms": regions, "walls": [], "doors": [], "windows": [], "fixtures": [],
            "evaluation": {"unchangedPixelMetric": .123}, "masks": {"rooms": "unaltered.png"}}


def shapes(value):
    return [Polygon(region["polygon"], region.get("holes", []))
            for group in ("rooms", "walls", "doors", "windows", "fixtures")
            for region in value.get(group, [])]


def test_valid_hole_ids_areas_and_pixel_metadata_are_preserved():
    original = sample([{"id": "room", "polygon": rectangle(10, 10, 10, 10),
                        "holes": [rectangle(12, 12, 6, 6)], "areaPixels": 123}])
    snapshot = deepcopy(original)
    cleaned, report = cleanup_sample(original)
    assert original == snapshot
    room = cleaned["rooms"][0]
    assert room["id"] == "room" and room["polygon"] == original["rooms"][0]["polygon"]
    assert room["holes"] == original["rooms"][0]["holes"]
    assert room["areaPixels"] == 100 and room["netAreaPixels"] == 64
    assert cleaned["evaluation"] == original["evaluation"] and cleaned["masks"] == original["masks"]
    assert report["counts"]["changedRegions"] == 0
    second, repeated = cleanup_sample(cleaned)
    assert second == cleaned and repeated["alreadyCleaned"]


def test_self_crossing_ring_splits_with_collision_free_deterministic_ids():
    invalid = {"id": "room", "polygon": [[10, 10], [30, 30], [10, 30], [30, 10]],
               "meanModelProbability": .82}
    reserved = {"id": "room--part-1", "polygon": rectangle(50, 50, 10, 10)}
    cleaned, report = cleanup_sample(sample([invalid, reserved]))
    output = cleaned["rooms"]
    assert [r["id"] for r in output] == ["room--part-1-2", "room--part-2", "room--part-1"]
    assert all(p.is_valid and p.area > 0 for p in shapes(cleaned))
    assert all("meanModelProbability" not in r and r["sourceMeanModelProbability"] == .82
               and "not recomputed" in r["meanModelProbabilityScope"] for r in output[:2])
    assert unary_union(shapes(cleaned)[:2]).equals(make_valid(Polygon(invalid["polygon"])))
    assert report["counts"]["splitRegions"] == report["counts"]["additionalPolygonParts"] == 1
    assert cleanup_sample(sample([invalid, reserved]))[0] == cleaned


def test_invalid_hole_preserves_positive_polygon_parts_and_interior_holes():
    # One valid hole and one self-crossing hole; make_valid retains all area
    # topology rather than filling the entire region with buffer(0).
    invalid = {"id": "room", "polygon": rectangle(0, 0, 90, 90),
               "holes": [rectangle(5, 5, 10, 10), [[20, 20], [40, 40], [20, 40], [40, 20]]]}
    cleaned, report = cleanup_sample(sample([invalid]))
    actual = unary_union(shapes(cleaned))
    assert actual.equals(make_valid(Polygon(invalid["polygon"], invalid["holes"])))
    assert actual.is_valid and not actual.covers(box(6, 6, 14, 14))
    assert sum(len(p.interiors) for p in shapes(cleaned)) >= 1
    assert report["counts"]["invalidBefore"] == 1 and report["counts"]["invalidAfter"] == 0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "10"])
def test_nonfinite_or_nonnumeric_coordinates_drop_region_explicitly(bad):
    cleaned, report = cleanup_sample(sample([{"id": "bad", "polygon": [[0, 0], [bad, 5], [5, 0]]}]))
    assert cleaned["rooms"] == []
    assert report["counts"]["droppedRegions"] == report["counts"]["invalidCoordinateRegions"] == 1


def test_degenerate_geometry_and_outside_coordinates_have_explicit_counts():
    original = sample([{"id": "line", "polygon": [[1, 1], [2, 2], [3, 3]]},
                       {"id": "edge", "polygon": rectangle(-2, -3, 10, 10)},
                       {"id": "outside", "polygon": rectangle(110, 110, 10, 10)}])
    cleaned, report = cleanup_sample(original)
    assert [r["id"] for r in cleaned["rooms"]] == ["edge"]
    assert shapes(cleaned)[0].bounds == (0, 0, 8, 7)
    assert report["counts"]["droppedRegions"] == 2
    assert report["counts"]["discardedNonPolygonParts"] >= 1
    assert report["counts"]["clippedRegions"] == 2


def test_duplicate_original_ids_and_invalid_image_bounds_are_rejected():
    region = {"id": "same", "polygon": rectangle(0, 0, 10, 10)}
    with pytest.raises(ValueError, match="unique"):
        cleanup_sample(sample([region, region]))
    value = sample([region]); value["imageSize"]["width"] = True
    with pytest.raises(ValueError, match="integer image"):
        cleanup_sample(value)


def test_actual_three_exports_clean_to_valid_bounded_polygons_without_model_forward():
    path = ROOT / "docs/conservative_improvement/floorplans_before_cleanup.json"
    before = path.read_bytes(); manifest = json.loads(before)
    assert len(manifest["samples"]) == 3
    for original in manifest["samples"]:
        cleaned, report = cleanup_sample(original)
        width, height = original["imageSize"].values()
        bounds = box(0, 0, width - 1, height - 1)
        assert all(p.is_valid and p.area > 0 and bounds.covers(p) for p in shapes(cleaned))
        ids = [r["id"] for group in ("rooms", "walls", "doors", "windows", "fixtures")
               for r in cleaned.get(group, []) if "id" in r]
        assert len(ids) == len(set(ids))
        assert report["counts"]["invalidAfter"] == 0
        for key in ("evaluation", "historicalBaselineEvaluation", "masks", "provenance", "inference"):
            assert cleaned.get(key) == original.get(key)
    assert path.read_bytes() == before


def test_published_cleanup_keeps_the_evaluated_masks_and_original_records():
    """Bind shipped polygons to real source masks, not a fabricated region set."""
    directory=ROOT/"docs/conservative_improvement"
    read=lambda path:json.loads(path.read_text(encoding="utf-8"))
    report=read(directory/"geometry_cleanup.json")
    refresh=read(directory/"demo_refresh.json")
    before=directory/"floorplans_before_cleanup.json"
    after=ROOT/"dist/data/floorplans.json"
    assert sha256_bytes(before.read_bytes())==report["beforeManifestSha256"]==refresh["refreshedManifestSha256"]
    assert sha256_bytes(after.read_bytes())==report["afterManifestSha256"]
    assert sha256_bytes((directory/"demo_refresh.json").read_bytes())==report["demoRefreshSha256"]
    assert sha256_bytes((ROOT/"dist/data/floorplans_baseline.json").read_bytes())==refresh["baselineManifestSha256"]
    assert sha256_bytes((ROOT/"RoomPlannerBaseline.html").read_bytes())==refresh["baselineHtmlSha256"]
    assert report["counts"]["invalidBefore"]>0 and report["counts"]["invalidAfter"]==0
    originals={s["id"]:s for s in read(before)["samples"]}
    for delivered in read(after)["samples"]:
        for key in ("evaluation","historicalBaselineEvaluation","masks","provenance","inference"):
            assert delivered.get(key)==originals[delivered["id"]].get(key)
    for sample in refresh["samples"]:
        for artifact in sample["artifacts"].values():
            path=ROOT/artifact["path"]
            assert path.stat().st_size==artifact["bytes"]
            assert sha256_bytes(path.read_bytes())==artifact["sha256"]


def test_manifest_cli_hash_binding_idempotence_and_frozen_report_guard(tmp_path):
    manifest = tmp_path / "floorplans.json"; report = tmp_path / "geometry_cleanup.json"
    refresh = tmp_path / "demo_refresh.json"
    original = {"model": {"fixture": "No neural output"}, "samples": [sample([
        {"id": "crossing", "polygon": [[10, 10], [30, 30], [10, 30], [30, 10]]}])]}
    manifest.write_text(json.dumps(original), encoding="utf-8")
    before = manifest.read_bytes()
    refresh.write_text(json.dumps({"refreshedManifestSha256": sha256_bytes(before)}), encoding="utf-8")
    frozen_refresh = refresh.read_bytes()
    output = cleanup_manifest(manifest, report, refresh)
    assert output["beforeManifestSha256"] == sha256_bytes(before)
    assert output["afterManifestSha256"] == sha256_bytes(manifest.read_bytes())
    assert output["demoRefreshSha256"] == sha256_bytes(frozen_refresh)
    frozen_report, frozen_manifest = report.read_bytes(), manifest.read_bytes()
    assert cleanup_manifest(manifest, report, refresh) == output
    assert (report.read_bytes(), manifest.read_bytes(), refresh.read_bytes()) == (frozen_report, frozen_manifest, frozen_refresh)
    refresh.write_text("{}")
    with pytest.raises(FileExistsError):
        cleanup_manifest(manifest, report, refresh)
    assert report.read_bytes() == frozen_report and manifest.read_bytes() == frozen_manifest


def test_manifest_must_match_previous_inference_report_before_any_write(tmp_path):
    manifest, report, refresh = [tmp_path / name for name in ("manifest.json", "report.json", "refresh.json")]
    manifest.write_text(json.dumps({"samples": [sample([])]}))
    refresh.write_text(json.dumps({"refreshedManifestSha256": "incorrect"}))
    before = manifest.read_bytes()
    with pytest.raises(ValueError, match="frozen demo_refresh"):
        cleanup_manifest(manifest, report, refresh)
    assert manifest.read_bytes() == before and not report.exists()
