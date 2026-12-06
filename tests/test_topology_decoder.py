"""Independent geometry cases for topology-preserving edits and HAWP isolation."""
from copy import deepcopy

import cv2
import numpy as np

from floorplan_backend.topology_decoder import (
    same_topology, protected_masks, local_boundary_cleanup, supported_gaps,
    decode_hawp_only, project_wall_mask,
)


def graph(lines=None):
    return {"junctions": [], "openingPoints": [], "lines": lines or []}


def test_topology_guard_rejects_merge_split_and_room_sealing():
    wall = np.zeros((45, 60), bool)
    wall[10:14, 5:22] = True
    wall[10:14, 30:50] = True
    merged = wall.copy()
    merged[10:14, 22:30] = True
    assert not same_topology(wall, merged)
    assert not same_topology(merged, wall)
    room = np.zeros((45, 60), np.uint8)
    cv2.rectangle(room, (7, 7), (45, 35), 1, 3)
    room[5:10, 24:29] = 0
    sealed = room.copy()
    sealed[5:10, 24:29] = 1
    assert not same_topology(room.astype(bool), sealed.astype(bool))
    assert same_topology(wall, wall.copy())


def test_equal_component_count_cannot_hide_one_merge_and_one_split():
    before = np.zeros((50, 70), bool)
    before[8:12, 5:15] = True
    before[8:12, 22:32] = True
    before[33:37, 5:45] = True
    after = before.copy()
    after[8:12, 15:22] = True
    after[30:40, 23:27] = False
    assert not same_topology(before, after)


def test_gap_needs_ink_two_observed_sides_and_preserves_openings():
    wall = np.zeros((40, 80), bool)
    wall[16:21, 7:70] = True
    wall[:, 36:39] = False
    line = {"points": [[10, 18], [65, 18]], "source": "synthetic measured line"}
    evidence = graph([line])
    no_opening = np.zeros_like(wall)
    assert not supported_gaps(wall, evidence, no_opening, no_opening, 3)[0].any()
    ink = wall.copy()
    ink[18, 36:39] = True
    added, repairs = supported_gaps(wall, evidence, no_opening, ink, 3)
    assert added[18, 37] and len(repairs) == 1
    opening = no_opening.copy()
    opening[16:21, 36:39] = True
    assert not supported_gaps(wall, evidence, opening, ink, 3)[0].any()
    wall[:, 39:43] = False
    assert not supported_gaps(wall, evidence, no_opening, ink, 3)[0].any()


def test_boundary_cleanup_keeps_variable_width_and_t_junction_neighborhood():
    wall = np.zeros((70, 90), bool)
    wall[23:28, 8:40] = True
    wall[21:30, 40:80] = True
    wall[25:58, 44:51] = True
    lines = [{"points": [[10, 25], [76, 25]], "source": "test"},
             {"points": [[47, 25], [47, 55]], "source": "test"}]
    evidence = graph(lines)
    evidence["junctions"] = [{"point": [47, 25]}]
    protected, junctions = protected_masks(np.zeros_like(wall, np.uint8), evidence)
    result, _, _ = local_boundary_cleanup(wall, evidence, protected, junctions, wall)
    assert np.array_equal(result[junctions], wall[junctions])
    assert result[20:31, 65].sum() == wall[20:31, 65].sum()
    assert same_topology(wall, result)


def test_hawp_only_never_calls_cubicasa_or_uses_its_semantics(monkeypatch):
    from floorplan_backend import topology_decoder
    def forbidden(*args, **kwargs):
        raise AssertionError("HAWP-only may not call the semantic/junction decoder")
    monkeypatch.setattr(topology_decoder, "learned_graph", forbidden)
    monkeypatch.setattr(topology_decoder, "work_maps", forbidden)
    lines = [{"points": [[5, 20], [75, 20]], "score": 0.8},
             {"points": [[40, 20], [40, 60]], "score": 0.2}]
    size = {"width": 80, "height": 70}
    raw = decode_hawp_only(lines, size, size)
    filtered = decode_hawp_only(lines, size, size, score_threshold=0.5)
    assert len(raw["graph"]["lines"]) == 2
    assert len(filtered["graph"]["lines"]) == 1
    assert raw["room_mask"][40, 40] == 2 and filtered["room_mask"][40, 40] == 0
    assert not raw["icon_mask"].any()
    assert raw["graph"]["openingPoints"] == []
    assert raw["graph"]["wallProxyBrushWorkPixels"] == 3


def test_work_projection_preserves_ruling_and_actual_predicted_opening_pixels():
    rooms = np.zeros((40, 60), np.uint8)
    rooms[12:17, 5:50] = 2
    rooms[30:34, 5:50] = 8
    icons = np.zeros_like(rooms)
    icons[12:17, 25:28] = 2
    evidence = {"room_mask": rooms, "icon_mask": icons, "heatmaps": np.zeros((21, 40, 60), np.float32)}
    refined = np.isin(rooms, (2, 8))
    refined[12:17, 25:28] = False
    refined[10:12, 25:28] = True
    refined[30:34] = False
    result, _, _ = project_wall_mask(evidence, refined)
    assert np.all(result[rooms == 8] == 8)
    # Projection refuses additions to actual predicted Door/Window pixels.
    blank = deepcopy(evidence)
    blank["room_mask"][12:17, 25:28] = 0
    result, _, _ = project_wall_mask(blank, np.ones_like(refined))
    assert np.all(result[icons == 2] != 2)
