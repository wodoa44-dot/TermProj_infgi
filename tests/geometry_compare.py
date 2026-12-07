"""Portable comparison: exact learned-task Walls, bounded non-Wall contours.

The unchanged pretrained Railing head varies by one raster pixel across CPU
runtimes (recorded IoU 0.999198). Frozen Wall objects must still be exactly equal.
This helper never changes stored artifacts, model outputs or evaluation scores.
"""
from shapely.geometry import Polygon
from shapely.ops import unary_union


def assert_frozen_wall_geometry(actual, expected):
    assert [w for w in actual if w["classId"] == 2] == [w for w in expected if w["classId"] == 2]
    classes = {w["classId"] for w in expected}
    assert {w["classId"] for w in actual} == classes
    for category in classes - {2}:
        def merge(values):
            polygons = [Polygon(w["polygon"], w.get("holes", [])) for w in values if w["classId"] == category]
            assert all(p.is_valid and p.area > 0 for p in polygons)
            return unary_union(polygons)
        first, second = merge(actual), merge(expected)
        assert first.hausdorff_distance(second) <= 1.0
        assert first.intersection(second).area / first.union(second).area >= .995
