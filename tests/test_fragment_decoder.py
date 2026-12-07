"""Known synthetic strokes independently check safe tiny-wall handling."""
from copy import deepcopy

import numpy as np
from PIL import Image
from scipy import ndimage

from floorplan_backend.fragment_features import fragment_context
from floorplan_backend.fragment_decoder import decode_fragments, retention_reasons


def fixture():
    rooms = np.zeros((55, 75), np.uint8)
    rooms[20:23, 5:25] = 2
    rooms[21, 28:34] = 2
    rooms[43, 60:64] = 2
    icons = np.zeros_like(rooms)
    pixels = np.full((55, 75, 3), 255, np.uint8)
    pixels[rooms == 2] = 0
    pixels[21, 25:28] = 0
    evidence = {"room_mask": rooms, "icon_mask": icons, "heatmaps": np.zeros((21, 55, 75), np.float32),
                "hawp": {"lines": []}}
    graph = {"lines": [], "junctions": [], "openingPoints": [], "rawHawpLines": 0,
             "acceptedHawpLines": 0, "workSize": {"width": 75, "height": 55}}
    image = Image.fromarray(pixels)
    context = fragment_context(evidence, image, graph)
    sizes = np.bincount(context["labels"].ravel())
    context["largeWall"] = context["wall"] & (sizes[context["labels"]] > 16)
    context["graph"] = graph
    return evidence, image, context


def test_short_true_stroke_is_kept_and_collinearly_attached_without_deleting_its_pixels():
    evidence, image, context = fixture()
    result = decode_fragments(evidence, image, rule="stroke", distance=9, attach=True, prepared=context)
    assert np.all(result["room_mask"][21, 28:34] == 2)
    assert np.all(result["room_mask"][21, 24:34] == 2)
    assert result["graph"]["fragmentCounts"]["attached"] == 1
    assert result["room_mask"][43, 61] == 0
    assert ndimage.label(result["room_mask"] == 2, np.ones((3, 3)))[1] == 1
    assert np.array_equal(result["room_mask"][20:23, 5:25], evidence["room_mask"][20:23, 5:25])


def test_predicted_opening_blocks_attachment_while_retained_fragment_survives():
    evidence, image, context = fixture()
    context["protected"][21, 26] = True
    result = decode_fragments(evidence, image, rule="stroke", distance=9, attach=True, prepared=context)
    assert result["graph"]["fragmentCounts"]["attached"] == 0
    assert result["room_mask"][21, 26] == 0
    assert np.all(result["room_mask"][21, 28:34] == 2)
    assert np.array_equal(result["icon_mask"], evidence["icon_mask"])


def test_retention_uses_more_than_size_or_darkness_and_raw_score_alone_is_insufficient():
    evidence, _, context = fixture()
    near, far = sorted(context["candidates"], key=lambda item: item["nearestWallDistance"])
    assert retention_reasons(near, rule="stroke", distance=9)
    assert not retention_reasons(far, rule="stroke", distance=9)
    far["hawpScore"] = 1.0
    assert not retention_reasons(far, rule="neural", distance=9)
    near["hawpScore"] = 0.8
    assert retention_reasons(near, rule="neural", distance=9)


def test_never_delete_control_and_no_attachment_profile_are_explicit():
    evidence, image, context = fixture()
    kept = decode_fragments(evidence, image, rule="keep_all", distance=3, attach=False, prepared=context)
    assert np.array_equal(kept["room_mask"], evidence["room_mask"])
    retained = decode_fragments(evidence, image, rule="stroke", distance=9, attach=False, prepared=context)
    assert retained["room_mask"][21, 26] == 0
    assert retained["graph"]["fragmentCounts"]["attached"] == 0
    assert retained["graph"]["fragmentCounts"]["retained"] == 1


def test_other_profiles_cannot_mutate_shared_prepared_features_or_source_masks():
    evidence, image, context = fixture()
    original = deepcopy(evidence)
    first = decode_fragments(evidence, image, rule="stroke", distance=9, attach=True, prepared=context)
    decode_fragments(evidence, image, rule="neural", distance=3, attach=False, prepared=context)
    repeat = decode_fragments(evidence, image, rule="stroke", distance=9, attach=True, prepared=context)
    assert np.array_equal(evidence["room_mask"], original["room_mask"])
    assert np.array_equal(first["room_mask"], repeat["room_mask"])
    assert context["graph"]["lines"] == []
