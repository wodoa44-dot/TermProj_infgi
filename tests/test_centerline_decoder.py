"""Independent synthetic graph checks for short-wall restoration."""
from copy import deepcopy

import numpy as np

from test_fragment_decoder import fixture
from floorplan_backend.centerline_decoder import decode_centerline, local_nodes, graph_budget


def test_collinear_fragment_restores_real_stroke_without_extra_graph_nodes():
    evidence, image, context = fixture()
    result = decode_centerline(evidence, image, rule="combined", distance=9,
                               budget="separate", two_ended=True, prepared=context)
    assert result["graph"]["fragmentCounts"]["retained"] == 1
    assert np.all(result["room_mask"][21, 24:34] == 2)
    review = next(item for item in result["graph"]["fragmentReviews"] if item["decision"] == "retained")
    assert graph_budget(review["beforeLocalNodes"], review["afterLocalNodes"], "separate")
    assert result["room_mask"][43, 61] == 0


def test_opening_prevents_attachment_and_no_isolated_fragment_is_silently_added():
    evidence, image, context = fixture()
    context["protected"][21, 26] = True
    result = decode_centerline(evidence, image, rule="combined", distance=9,
                               budget="separate", prepared=context)
    assert result["graph"]["fragmentCounts"]["retained"] == 0
    assert result["room_mask"][21, 26] == 0
    assert np.array_equal(result["icon_mask"], evidence["icon_mask"])


def test_graph_budgets_distinguish_new_branches_from_simple_endpoint_extension():
    wall = np.zeros((80, 90), bool)
    wall[38:41, 10:70] = True
    extension = wall.copy()
    extension[39, 70:78] = True
    branch = wall.copy()
    branch[29:40, 40] = True
    before = local_nodes(wall, [30, 30, 50, 45])
    assert graph_budget(before, local_nodes(extension, [30, 30, 50, 45]), "separate")
    assert not graph_budget(before, local_nodes(branch, [30, 30, 50, 45]), "separate")


def test_source_masks_and_shared_neural_evidence_remain_unchanged():
    evidence, image, context = fixture()
    original = deepcopy(evidence)
    first = decode_centerline(evidence, image, rule="combined", distance=9,
                              budget="total", two_ended=True, prepared=context)
    second = decode_centerline(evidence, image, rule="combined", distance=9,
                               budget="total", two_ended=True, prepared=context)
    assert np.array_equal(first["room_mask"], second["room_mask"])
    assert np.array_equal(original["room_mask"], evidence["room_mask"])
    assert context["graph"]["lines"] == []
