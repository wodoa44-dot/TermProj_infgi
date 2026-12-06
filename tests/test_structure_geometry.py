"""Independent synthetic checks for structure fusion and metric denominators."""
from __future__ import annotations

import numpy as np
import pytest

from floorplan_backend.structure_decoder import fill_bracketed_gaps, regularize_wall_vectors
from floorplan_backend.structure_metrics import common_skeleton, match_points, skeleton_measures


def test_bracketed_gap_requires_two_observed_sides_and_protects_openings():
    wall = np.zeros((35, 70), np.uint8)
    wall[14:19, 5:60] = 1
    wall[:, 29:33] = 0
    graph = {"lines": [{"points": [[7, 16], [57, 16]], "source": "tested"}], "openingPoints": []}
    added, repairs = fill_bracketed_gaps(wall, np.zeros_like(wall), graph)
    assert repairs and added[16, 30]
    openings = np.zeros_like(wall)
    openings[14:19, 29:33] = 1
    protected, _ = fill_bracketed_gaps(wall, openings, graph)
    assert not protected.any()
    graph["openingPoints"] = [{"point": [31, 16]}]
    protected, _ = fill_bracketed_gaps(wall, np.zeros_like(wall), graph)
    assert not protected.any()


def test_unbracketed_or_large_gap_does_not_grow_a_wall():
    wall = np.zeros((35, 70), np.uint8)
    wall[14:19, 5:25] = 1
    graph = {"lines": [{"points": [[7, 16], [57, 16]], "source": "tested"}], "openingPoints": []}
    assert not fill_bracketed_gaps(wall, np.zeros_like(wall), graph)[0].any()
    wall[14:19, 50:60] = 1
    assert not fill_bracketed_gaps(wall, np.zeros_like(wall), graph)[0].any()


def test_vector_reconstruction_preserves_unmodeled_region_and_predicted_opening():
    wall = np.zeros((60, 70), np.uint8)
    wall[14:19, 5:60] = 1
    wall[40:45, 5:60] = 1
    opening = np.zeros_like(wall)
    opening[14:19, 30:35] = 1
    graph = {"lines": [{"points": [[7, 16], [57, 16]], "source": "tested"}]}
    result, widths = regularize_wall_vectors(wall, opening, graph)
    assert widths
    assert np.array_equal(result[40:45], wall[40:45])
    assert np.array_equal(result[opening.astype(bool)], wall[opening.astype(bool)])


def test_one_to_one_junction_matching_penalizes_duplicate_and_empty_predictions():
    matches, metric = match_points([[1, 1], [1.1, 1], [30, 30]], [[1, 1], [50, 50]], 1)
    assert len(matches) == 1
    assert metric["predicted"] == 3 and metric["actual"] == 2
    assert metric["precision"] == pytest.approx(1 / 3)
    assert match_points([], [[1, 1]], 1)[1]["f1"] == 0
    assert match_points([], [], 1)[1]["f1"] is None


def test_shared_structural_metric_is_exact_on_identical_cross_and_detects_break():
    wall = np.zeros((50, 50), bool)
    wall[23:28, 5:45] = True
    wall[5:45, 23:28] = True
    truth = common_skeleton(wall)
    same = skeleton_measures(common_skeleton(wall), truth, 1)
    assert same["centerline"]["f1"] == 1
    assert same["junctions"]["f1"] == 1
    broken = wall.copy()
    broken[:, 20:30] = False
    measured = skeleton_measures(common_skeleton(broken), truth, 1)
    assert measured["centerline"]["recall"] < 1
    assert measured["components"] > same["components"]
