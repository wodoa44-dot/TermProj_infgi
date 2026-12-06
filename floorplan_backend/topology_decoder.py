"""Preserve floorplan wall contours while fusing learned line topology.

No neural weights are changed. The previous constant-width strip replacement
is deliberately absent. Existing wall widths and junction neighborhoods remain
the reference; independently predicted lines may support small local edits.
The HAWP-only control below never reads CubiCasa semantics or junctions.
"""
from __future__ import annotations

from copy import deepcopy
import math

import cv2
import numpy as np
from scipy import ndimage

from .structure_decoder import work_maps, learned_graph, line_samples, pixel_values
from .structure_metrics import common_skeleton


def project_wall_mask(evidence, refined):
    """Transfer only work-grid changes; retain the original Railing class."""
    rooms, _ = work_maps(evidence)
    before = np.isin(rooms, (2, 8))
    height, width = evidence["room_mask"].shape
    resize = lambda mask: cv2.resize(mask.astype(np.uint8), (width, height),
                                    interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
    added = resize(refined & ~before) & ~np.isin(evidence["room_mask"], (2, 8))
    added &= ~np.isin(evidence["icon_mask"], (1, 2))
    removed = resize(before & ~refined) & (evidence["room_mask"] == 2)
    result = evidence["room_mask"].copy()
    if removed.any():
        _, nearest = ndimage.distance_transform_edt(result == 2, return_indices=True)
        result[removed] = result[nearest[0][removed], nearest[1][removed]]
    result[added] = 2
    return result, int(added.sum()), int(removed.sum())


def same_topology(before, after):
    """Disallow merges, splits, vanished components and new enclosed regions.

    Equal component counts alone are insufficient: one merge can hide a split.
    The full overlap correspondence is checked in both directions. Background
    components additionally protect holes/room enclosures during edge cleanup.
    This is a mask-topology guard, not a prediction of physical door operation.
    """
    neighborhood = np.ones((3, 3), np.uint8)
    old, old_count = ndimage.label(before, neighborhood)
    new, new_count = ndimage.label(after, neighborhood)
    if old_count != new_count:
        return False
    overlap = (old > 0) & (new > 0)
    pairs = np.unique(np.column_stack((old[overlap], new[overlap])), axis=0)
    if len(pairs) != old_count:
        return False
    if len(np.unique(pairs[:, 0])) != old_count or len(np.unique(pairs[:, 1])) != new_count:
        return False
    # Four-neighbor background complements eight-neighbor foreground.
    return ndimage.label(~before)[1] == ndimage.label(~after)[1]


def topology_graph(evidence, *, ensemble):
    """Add independent lines without snapping their endpoints to unrelated nodes."""
    graph = learned_graph(evidence, junction_threshold=0.4, line_support=0.85)
    if not ensemble:
        graph["rejectedHawp"] = {}
        return graph
    rooms, icons = work_maps(evidence)
    height, width = rooms.shape
    original_height, original_width = evidence["room_mask"].shape
    scale = np.array([width / original_width, height / original_height])
    wall = np.isin(rooms, (2, 8)).astype(np.uint8)
    support_mask = cv2.dilate(wall, np.ones((3, 3), np.uint8))
    skeleton = common_skeleton(wall)["skeleton"]
    distance = ndimage.distance_transform_edt(~skeleton)
    rejected = {"scoreOrLength": 0, "semanticSupport": 0, "opening": 0,
                "alignment": 0, "centerlineDistance": 0, "duplicate": 0}
    for raw in evidence["hawp"]["lines"]:
        endpoints = np.asarray(raw["points"], dtype=float) * scale
        delta = endpoints[1] - endpoints[0]
        length = float(np.linalg.norm(delta))
        if raw["score"] < 0.5 or length < 12:
            rejected["scoreOrLength"] += 1
            continue
        samples = line_samples(endpoints)
        support = float(pixel_values(support_mask, samples).mean())
        if support < 0.85:
            rejected["semanticSupport"] += 1
            continue
        if pixel_values(np.isin(icons, (1, 2)), samples).any():
            rejected["opening"] += 1
            continue
        # A generic boundary stroke should not bridge distant structures merely
        # because each endpoint has some nearby high-scoring junction. Require
        # local centerline proximity and an aligned supported CubiCasa segment.
        aligned, duplicate = False, False
        for other in graph["lines"]:
            if other["source"].startswith("HAWP"):
                continue
            reference = np.asarray(other["points"], float)
            direction = reference[1] - reference[0]
            reference_length = float(np.linalg.norm(direction))
            if reference_length < 1:
                continue
            unit = direction / reference_length
            if abs(float(np.dot(delta / length, unit))) < math.cos(math.radians(12)):
                continue
            projection = (endpoints - reference[0]) @ unit
            overlap = min(max(projection), reference_length) - max(min(projection), 0)
            perpendicular = np.abs((endpoints - reference[0]) @ np.array([-unit[1], unit[0]]))
            if overlap >= min(length, reference_length) * 0.4 and perpendicular.max() <= 6:
                aligned = True
                if perpendicular.max() <= 1.5 and overlap >= length * 0.95:
                    duplicate = True
                break
        if duplicate:
            rejected["duplicate"] += 1
            continue
        if not aligned:
            rejected["alignment"] += 1
            continue
        if np.median(pixel_values(distance, samples)) > 4:
            rejected["centerlineDistance"] += 1
            continue
        graph["lines"].append({"points": endpoints.tolist(), "score": raw["score"],
                               "support": support, "source": "HAWP original line + CubiCasa topology",
                               "endpointSnappingPixels": 0})
        graph["acceptedHawpLines"] += 1
    graph["rejectedHawp"] = rejected
    return graph


def protected_masks(icons, graph):
    """Separate opening protection from the junction no-erasure neighborhood."""
    openings = cv2.dilate(np.isin(icons, (1, 2)).astype(np.uint8), np.ones((7, 7), np.uint8))
    junctions = np.zeros_like(openings)
    for point in graph["openingPoints"]:
        cv2.circle(openings, tuple(np.rint(point["point"]).astype(int)), 3, 1, -1)
    for point in graph["junctions"]:
        cv2.circle(junctions, tuple(np.rint(point["point"]).astype(int)), 5, 1, -1)
    return openings.astype(bool), junctions.astype(bool)


def local_boundary_cleanup(wall, graph, protected, junctions, ink):
    """Repair one-pixel axial notches while guarding connectivity and junctions."""
    proposed = wall.copy()
    corridor = np.zeros(wall.shape, np.uint8)
    horizontal = cv2.morphologyEx(wall.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
    horizontal = cv2.morphologyEx(horizontal, cv2.MORPH_OPEN, np.ones((1, 3), np.uint8))
    vertical = cv2.morphologyEx(wall.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8))
    vertical = cv2.morphologyEx(vertical, cv2.MORPH_OPEN, np.ones((3, 1), np.uint8))
    ink_near = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    for line in graph["lines"]:
        endpoints = np.asarray(line["points"], float)
        delta = endpoints[1] - endpoints[0]
        length = np.linalg.norm(delta)
        if length < 12:
            continue
        axis_ratio = abs(delta[0]) / length
        if axis_ratio > math.cos(math.radians(12)):
            target = horizontal
        elif axis_ratio < math.sin(math.radians(12)):
            target = vertical
        else:
            continue
        band = np.zeros_like(corridor)
        cv2.line(band, tuple(np.rint(endpoints[0]).astype(int)),
                 tuple(np.rint(endpoints[1]).astype(int)), 1, 9)
        editable = band.astype(bool) & ~protected & ~junctions
        # Additions need actual dark drawing support. Existing solid wall
        # interiors are not rescaled or replaced by a median-width rectangle.
        proposed[editable & (wall | ink_near)] = target[editable & (wall | ink_near)].astype(bool)
        corridor |= band
    accepted = same_topology(wall, proposed)
    return (proposed if accepted else wall.copy()), {
        "accepted": accepted, "proposedChangedWorkPixels": int((proposed != wall).sum()),
        "reason": "Complete component correspondence and background topology preserved" if accepted else "Rejected topology-changing boundary edit"}, corridor.astype(bool)


def supported_gaps(wall, graph, protected, ink, max_gap):
    """Join only short observed breaks using local, bounded side thickness."""
    radius = cv2.distanceTransform(wall.astype(np.uint8), cv2.DIST_L2, 5)
    ink_near = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8))
    additions, repairs = np.zeros_like(wall), []
    for line in graph["lines"]:
        samples = line_samples(line["points"])
        occupied = pixel_values(wall, samples).astype(bool)
        missing = np.flatnonzero(~occupied)
        for run in np.split(missing, np.flatnonzero(np.diff(missing) > 1) + 1):
            if not len(run):
                continue
            first, last = int(run[0]), int(run[-1])
            if first < 3 or last + 3 >= len(samples) or len(run) > max_gap:
                continue
            if not occupied[first - 3:first].all() or not occupied[last + 1:last + 4].all():
                continue
            ink_support = float(pixel_values(ink_near, samples[run]).mean())
            if ink_support < 0.35:
                continue
            first_radius = float(np.median(pixel_values(radius, samples[first - 3:first])))
            last_radius = float(np.median(pixel_values(radius, samples[last + 1:last + 4])))
            if min(first_radius, last_radius) < 1 or max(first_radius, last_radius) > 2 * min(first_radius, last_radius):
                continue
            thickness = int(np.clip(round(2 * min(first_radius, last_radius) - 1), 1, 10))
            brush = np.zeros(wall.shape, np.uint8)
            cv2.line(brush, tuple(np.rint(samples[first - 1]).astype(int)),
                     tuple(np.rint(samples[last + 1]).astype(int)), 1, thickness)
            if (brush.astype(bool) & protected).any():
                continue
            changed = brush.astype(bool) & ~wall & ~additions
            if not changed.any():
                continue
            additions |= changed
            repairs.append({"points": [samples[first].tolist(), samples[last].tolist()],
                            "thicknessWorkPixels": thickness, "source": line["source"],
                            "inkSupport": ink_support, "addedWorkPixels": int(changed.sum())})
    return additions, repairs


def decode_topology(evidence, image, *, max_gap=3, cleanup=False, ensemble=False):
    """Refine only bounded local regions, retaining real learned graph evidence."""
    if max_gap not in (3, 6) or type(cleanup) is not bool:
        raise ValueError("Use the predeclared topology profile grid")
    graph = topology_graph(evidence, ensemble=ensemble)
    rooms, icons = work_maps(evidence)
    height, width = rooms.shape
    gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    ink = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA) < 200
    wall = np.isin(rooms, (2, 8))
    protected, junctions = protected_masks(icons, graph)
    if cleanup:
        refined, cleanup_record, corridor = local_boundary_cleanup(wall, graph, protected, junctions, ink)
    else:
        refined, cleanup_record = wall.copy(), {"accepted": False, "reason": "Profile disables boundary cleanup"}
        corridor = np.zeros_like(wall)
        for line in graph["lines"]:
            ends = np.rint(line["points"]).astype(int)
            cv2.line(corridor.view(np.uint8), tuple(ends[0]), tuple(ends[1]), 1, 9)
    # Isolated unsupported specks are a separate explicit edit. Regions backed
    # by a learned line or junction, and all reviewed opening pixels survive.
    labels, count = ndimage.label(refined, np.ones((3, 3), np.uint8))
    sizes = np.bincount(labels.ravel())
    removed_components = []
    for label in range(1, count + 1):
        if sizes[label] > 16:
            continue
        region = labels == label
        if (region & (corridor | junctions | protected)).any():
            continue
        refined[region] = False
        removed_components.append({"workPixels": int(sizes[label])})
    additions, repairs = supported_gaps(refined, graph, protected, ink, max_gap)
    refined |= additions
    # Even a valid line may not erase any original wall next to a typed node.
    refined[junctions & wall] = True
    refined[protected] = wall[protected]
    room_mask, added_count, removed_count = project_wall_mask(evidence, refined)
    graph.update({"repairs": repairs, "wallVectors": [], "addedWallPixels": added_count,
                  "removedWallPixels": removed_count, "ensemble": ensemble,
                  "junctionThreshold": 0.4, "lineSupport": 0.85,
                  "boundaryCleanup": cleanup_record, "removedUnsupportedComponents": removed_components,
                  "profile": {"max_gap": max_gap, "cleanup": cleanup},
                  "scope": "Local contour/topology refinement; no whole-strip replacement, training, physical scale or room-function recommendation"})
    return {"room_mask": room_mask, "icon_mask": evidence["icon_mask"].copy(), "graph": graph}


def decode_hawp_only(lines, image_size, work_size, *, score_threshold=0.05):
    """Independent generic-line control: no CubiCasa value is an input.

    HAWP does not label Walls or estimate wall thickness. A fixed three-pixel
    work-grid raster is only an explicit proxy for common mask measurements.
    The actual original-image lines, complete false-positive strokes and graph
    denominator remain visible. No door/window protection is invented.
    """
    if score_threshold not in (0.05, 0.5, 0.9):
        raise ValueError("Use the predeclared HAWP score thresholds")
    width, height = work_size["width"], work_size["height"]
    original_width, original_height = image_size["width"], image_size["height"]
    scale = np.array([width / original_width, height / original_height])
    selected = []
    raster = np.zeros((height, width), np.uint8)
    for raw in lines:
        if raw["score"] < score_threshold:
            continue
        points = np.asarray(raw["points"], float) * scale
        cv2.line(raster, tuple(np.rint(points[0]).astype(int)),
                 tuple(np.rint(points[1]).astype(int)), 1, 3)
        selected.append({"points": points.tolist(), "score": raw["score"],
                         "source": "HAWP only; generic line", "support": None})
    nodes = common_skeleton(raster)["junctions"]
    graph = {"junctions": [{"point": point.tolist(), "channel": None, "score": None,
                            "source": "Degree change in HAWP-only raster; not a typed neural junction"} for point in nodes],
             "openingPoints": [], "lines": selected, "rawHawpLines": len(lines),
             "acceptedHawpLines": len(selected), "workSize": deepcopy(work_size),
             "repairs": [], "wallVectors": [], "addedWallPixels": 0, "removedWallPixels": 0,
             "scoreThreshold": score_threshold, "wallProxyBrushWorkPixels": 3,
             "scope": "Independent HAWP-only generic-line probe. Fixed-width Wall proxy; no CubiCasa, openings, wall classification or physical scale."}
    original = cv2.resize(raster, (original_width, original_height), interpolation=cv2.INTER_NEAREST_EXACT)
    return {"room_mask": (original * 2).astype(np.uint8),
            "icon_mask": np.zeros_like(original), "graph": graph}
