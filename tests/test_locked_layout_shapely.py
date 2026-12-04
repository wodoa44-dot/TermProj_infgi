"""Independent known-scale lock-pose, footprint and walking-corridor checks.

Regenerate inputs with `node scripts/validate_locked_layouts.cjs` after an
optimizer change. GEOS calculations are independent of the JavaScript solver.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from shapely.geometry import Point
from shapely.ops import unary_union

from test_layout_shapely import assess, footprint, region

ROOT = Path(__file__).resolve().parents[1]


def current_report():
    report = json.loads((ROOT / "docs/locked_layout_validation.json").read_text(encoding="utf-8"))
    # Match the generator across Git checkouts with LF or CRLF line endings.
    source = (ROOT / "dist/optimizer.js").read_text(encoding="utf-8").replace("\r\n", "\n")
    actual_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
    assert report["optimizer_sha256"] == actual_hash, "Regenerate: node scripts/validate_locked_layouts.cjs"
    return report


def test_locked_layouts_preserve_pose_and_pass_independent_geometry():
    """Inspect every returned layout, without trusting solver validity flags."""
    results = []
    for case in current_report()["cases"]:
        if not case["expectedValid"]:
            continue
        assert case["alternatives"], case["id"]
        if "expectedAlternatives" in case:
            assert len(case["alternatives"]) == case["expectedAlternatives"]
        fixed = {item["id"]: item for item in case["input"] if item.get("locked") is True}
        for alternative in case["alternatives"]:
            actual = {item["id"]: item for item in alternative["items"]}
            for identifier, original in fixed.items():
                assert identifier in actual, (case["id"], identifier)
                for key in ("x", "y", "rotation", "widthM", "depthM", "locked"):
                    assert actual[identifier][key] == original[key], (case["id"], identifier, key)
        result = assess(case)
        for alternative in result["alternatives"]:
            assert alternative["hard_constraints_valid"], (case["id"], alternative)
            assert not alternative["continuous_clearance_route_violations"], (case["id"], alternative)
        results.append(result)
    assert len(results) == 4
    assert sum(len(r["alternatives"]) for r in results) >= 3
    (ROOT / "docs/locked_layout_oracle.json").write_text(json.dumps({
        "scope": "Independent GEOS footprints and continuous corridors for synthetic locked layouts.",
        "results": results,
    }, indent=2) + "\n", encoding="utf-8")


def test_invalid_locked_inputs_return_no_false_feasible_layout():
    """Confirm geometry failures independently; reject a blocked walking route."""
    negative_cases = [c for c in current_report()["cases"] if not c["expectedValid"]]
    assert len(negative_cases) == 6
    for case in negative_cases:
        assert case["alternatives"] == [], case["id"]
        assert case["blockedByLockedItems"], case["id"]
        assert case["lockedErrors"], case["id"]
        if case.get("expectedFailure") == "circulation":
            # In this rectangular corridor, independently erode by half the
            # requested width and inflate the barrier by that same radius.
            radius = case["walkwayM"] * case["calibration"]["pixelsPerMeter"] / 2
            rooms = unary_union([region(r) for r in case["plan"]["rooms"]])
            obstacles = unary_union([footprint(i, 100) for i in case["input"]])
            free_centers = rooms.buffer(-radius).difference(obstacles.buffer(radius, join_style=2))
            assert free_centers.geom_type == "MultiPolygon", case["id"]
            left, right = Point(100, 100), Point(500, 100)
            assert free_centers.contains(left) and free_centers.contains(right)
            assert not any(p.contains(left) and p.contains(right) for p in free_centers.geoms)
        else:
            invalid_reference = {**case, "alternatives": [{"objective": "invalid-reference",
                "items": case["input"], "navigation": {"walkwayM": case["walkwayM"], "routes": []}}]}
            assert not assess(invalid_reference)["alternatives"][0]["hard_constraints_valid"], case["id"]


if __name__ == "__main__":
    test_locked_layouts_preserve_pose_and_pass_independent_geometry()
    test_invalid_locked_inputs_return_no_false_feasible_layout()
    print("PASS: fixed poses, independent footprints/corridors, and six invalid locked inputs")
