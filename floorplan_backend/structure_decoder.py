"""Fuse floorplan semantics, learned typed junctions and optional HAWP lines.

The neural models are unchanged. This decoder activates pretrained geometric
outputs and performs explicit evidence fusion. No room-function furniture rule
is used. Wall vectors regularize supported local corridors; unmodeled areas
retain their semantic prediction. Openings remain explicitly protected.
"""
from __future__ import annotations

from copy import deepcopy
import math

import cv2
import numpy as np

POINT_ORIENTATIONS = [[(2,), (3,), (0,), (1,)],
                      [(0, 3), (0, 1), (1, 2), (2, 3)],
                      [(1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)],
                      [(0, 1, 2, 3)]]


def work_maps(evidence):
    """Use the shared CNN input grid; semantics originate at original resolution."""
    height, width = evidence["heatmaps"].shape[1:]
    rooms = cv2.resize(evidence["room_mask"], (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
    icons = cv2.resize(evidence["icon_mask"], (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
    return rooms, icons


def line_samples(points):
    first, last = np.asarray(points, dtype=float)
    count = max(2, int(math.ceil(np.linalg.norm(last - first))) + 1)
    return np.linspace(first, last, count)


def pixel_values(array, samples):
    coordinates = np.rint(samples).astype(int)
    coordinates[:, 0] = np.clip(coordinates[:, 0], 0, array.shape[1] - 1)
    coordinates[:, 1] = np.clip(coordinates[:, 1], 0, array.shape[0] - 1)
    return array[coordinates[:, 1], coordinates[:, 0]]


def learned_graph(evidence, *, junction_threshold=0.4, line_support=0.7, ensemble=False):
    """Use official oriented-junction matching and semantically filter all lines."""
    from .inference import VENDOR_ROOT
    import sys
    if str(VENDOR_ROOT) not in sys.path:
        sys.path.insert(0, str(VENDOR_ROOT))
    from floortrans.post_prosessing import get_wall_lines, extract_local_max

    rooms, icons = work_maps(evidence)
    height, width = rooms.shape
    wall = np.isin(rooms, (2, 8)).astype(np.uint8)
    semantic_support = cv2.dilate(wall, np.ones((3, 3), np.uint8))
    segmentation = np.eye(12, dtype=np.float32)[rooms].transpose(2, 0, 1)
    ranges = [[width, 0, 0, 0], [width, height, width, 0],
              [width, height, 0, height], [0, height, 0, 0]]
    edges, points, _ = get_wall_lines(evidence["heatmaps"][:13], segmentation,
                                      junction_threshold, [2, 8], POINT_ORIENTATIONS,
                                      ranges, max_num_points=60)
    junctions = [{"point": [float(p[0]), float(p[1])], "channel": int(p[2] * 4 + p[3]),
                  "score": float(p[4]), "source": "CubiCasa typed junction"} for p in points]
    opening_points = []
    for channel in range(13, 17):
        candidates = extract_local_max(evidence["heatmaps"][channel], 60, [0, 0],
                                       junction_threshold, close_point_suppression=True)
        opening_points.extend({"point": [float(p[0]), float(p[1])], "channel": channel,
                               "score": float(p[4])} for p in candidates)

    lines = []
    for first, last, _kind in edges:
        endpoints = [junctions[first]["point"], junctions[last]["point"]]
        support = float(pixel_values(semantic_support, line_samples(endpoints)).mean())
        if support >= line_support:
            lines.append({"points": endpoints, "support": support,
                          "score": min(junctions[first]["score"], junctions[last]["score"]),
                          "source": "CubiCasa junction + semantic"})
    raw_hawp_count = len(evidence["hawp"]["lines"])
    accepted_hawp = 0
    if ensemble:
        original_height, original_width = evidence["room_mask"].shape
        scale = np.array([width / original_width, height / original_height])
        for line in evidence["hawp"]["lines"]:
            endpoints = (np.asarray(line["points"]) * scale).tolist()
            if np.linalg.norm(np.diff(endpoints, axis=0)) < 8:
                continue
            # Require two independently predicted typed-junction anchors.
            # Generic text/furniture strokes cannot enter solely on HAWP score.
            if not junctions:
                continue
            anchors = np.asarray([junction["point"] for junction in junctions])
            distances = np.linalg.norm(np.asarray(endpoints)[:, None] - anchors[None], axis=-1)
            nearest = distances.argmin(axis=1)
            if nearest[0] == nearest[1] or np.any(distances[np.arange(2), nearest] > 10):
                continue
            endpoints = anchors[nearest].tolist()
            if any(min(np.linalg.norm(np.asarray(endpoints) - np.asarray(other["points"])),
                       np.linalg.norm(np.asarray(endpoints)[::-1] - np.asarray(other["points"]))) < 2
                   for other in lines):
                continue
            support = float(pixel_values(semantic_support, line_samples(endpoints)).mean())
            # HAWP's generic line score is not a wall probability. The same
            # semantic requirement applies before its line may repair a wall.
            if support >= line_support:
                lines.append({"points": endpoints, "support": support,
                              "score": line["score"], "source": "HAWP + CubiCasa semantic"})
                accepted_hawp += 1
    return {"junctions": junctions, "openingPoints": opening_points,
            "lines": lines, "rawHawpLines": raw_hawp_count,
            "acceptedHawpLines": accepted_hawp, "workSize": {"width": width, "height": height}}


def regularize_wall_vectors(wall, opening_mask, graph):
    """Recover local constant-width wall strips around learned connected lines.

    Width and alignment come from median perpendicular foreground runs. The
    complete union is constructed before replacement, so supported crossing
    walls remain connected. Regions outside these supported corridors survive.
    """
    wall = np.asarray(wall, dtype=np.uint8)
    protected = cv2.dilate(opening_mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    vectors, corridors = np.zeros_like(wall), np.zeros_like(wall)
    widths = []
    for line in graph["lines"]:
        endpoints = np.asarray(line["points"], dtype=float)
        delta = endpoints[1] - endpoints[0]
        length = float(np.linalg.norm(delta))
        if length < 10:
            continue
        normal = np.array([-delta[1], delta[0]]) / length
        samples = np.linspace(endpoints[0], endpoints[1], min(80, max(8, int(length))))
        runs, offsets = [], []
        for sample in samples[2:-2]:
            profile = pixel_values(wall, sample[None] + np.arange(-20, 21)[:, None] * normal)
            if not profile[20]:
                continue
            first = last = 20
            while first > 0 and profile[first - 1]:
                first -= 1
            while last < 40 and profile[last + 1]:
                last += 1
            if first == 0 or last == 40:
                continue
            runs.append(last - first + 1)
            offsets.append((last + first) / 2 - 20)
        if len(runs) < 5:
            continue
        thickness = float(np.median(runs))
        if not 2 <= thickness <= 24:
            continue
        offset = float(np.clip(np.median(offsets), -2, 2))
        shifted = endpoints + offset * normal
        radius = (thickness - 1) / 2
        polygon = np.array([shifted[0] + radius * normal, shifted[1] + radius * normal,
                            shifted[1] - radius * normal, shifted[0] - radius * normal])
        corridor = np.array([shifted[0] + (radius + 2) * normal, shifted[1] + (radius + 2) * normal,
                             shifted[1] - (radius + 2) * normal, shifted[0] - (radius + 2) * normal])
        cv2.fillPoly(vectors, [np.rint(polygon).astype(np.int32)], 1)
        cv2.fillPoly(corridors, [np.rint(corridor).astype(np.int32)], 1)
        widths.append({"points": shifted.tolist(), "widthWorkPixels": thickness,
                       "source": line["source"]})
    # Reconstruct supported corridors and preserve exact semantic opening pixels.
    changed = corridors.astype(bool) & ~protected
    result = wall.copy()
    result[changed] = vectors[changed]
    return result.astype(bool), widths


def fill_bracketed_gaps(wall, opening_mask, graph, *, max_gap=12):
    """Add only short missing runs with observed wall on both sides.

    Openings and their learned endpoints are protected. The source Wall mask
    is never eroded. No axis snapping is imposed on independent HAWP lines.
    """
    wall = np.asarray(wall, dtype=np.uint8)
    protected = cv2.dilate(opening_mask.astype(np.uint8), np.ones((7, 7), np.uint8))
    for point in graph["openingPoints"]:
        cv2.circle(protected, tuple(np.rint(point["point"]).astype(int)), 3, 1, -1)
    distances = cv2.distanceTransform(wall, cv2.DIST_L2, 5)
    additions = np.zeros_like(wall)
    repairs = []
    for line in graph["lines"]:
        samples = line_samples(line["points"])
        occupied = pixel_values(wall, samples).astype(bool)
        missing = np.flatnonzero(~occupied)
        if not len(missing):
            continue
        runs = np.split(missing, np.flatnonzero(np.diff(missing) > 1) + 1)
        for run in runs:
            start, end = int(run[0]), int(run[-1])
            if start < 2 or end + 2 >= len(samples) or len(run) > max_gap:
                continue
            if not occupied[start - 2:start].all() or not occupied[end + 1:end + 3].all():
                continue
            radii = pixel_values(distances, samples[max(0, start - 5):start]).tolist()
            radii += pixel_values(distances, samples[end + 1:end + 6]).tolist()
            thickness = int(np.clip(round(2 * np.median(radii)), 1, 12))
            brush = np.zeros_like(wall)
            cv2.line(brush, tuple(np.rint(samples[start - 1]).astype(int)),
                     tuple(np.rint(samples[end + 1]).astype(int)), 1, thickness)
            if np.any(brush & protected):
                continue
            additions |= brush
            repairs.append({"points": [samples[start].tolist(), samples[end].tolist()],
                            "thicknessWorkPixels": thickness, "source": line["source"]})
    additions &= ~wall
    additions &= ~protected
    return additions.astype(bool), repairs


def decode_structure(evidence, *, junction_threshold=0.4, line_support=0.7, ensemble=False):
    """Return structural graph, conservative repaired labels and provenance."""
    if junction_threshold not in (0.25, 0.4, 0.55) or line_support not in (0.55, 0.7, 0.85):
        raise ValueError("Use the predeclared development parameter grid")
    graph = learned_graph(evidence, junction_threshold=junction_threshold,
                          line_support=line_support, ensemble=ensemble)
    rooms, icons = work_maps(evidence)
    original_work_wall = np.isin(rooms, (2, 8))
    reconstructed, widths = regularize_wall_vectors(original_work_wall, np.isin(icons, (1, 2)), graph)
    additions, repairs = fill_bracketed_gaps(reconstructed, np.isin(icons, (1, 2)), graph)
    refined_work_wall = reconstructed | additions
    original_height, original_width = evidence["room_mask"].shape
    original_additions = cv2.resize((refined_work_wall & ~original_work_wall).astype(np.uint8), (original_width, original_height),
                                    interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
    original_additions &= ~np.isin(evidence["icon_mask"], (1, 2))
    original_additions &= ~np.isin(evidence["room_mask"], (2, 8))
    removed = cv2.resize((original_work_wall & ~refined_work_wall).astype(np.uint8),
                         (original_width, original_height), interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
    removed &= evidence["room_mask"] == 2
    room_mask = evidence["room_mask"].copy()
    # Only the Wall class is reconstructed; holes inherit the neighboring
    # existing non-Wall class via a deterministic nearest-label extension.
    if np.any(removed):
        from scipy.ndimage import distance_transform_edt
        _, nearest = distance_transform_edt(evidence["room_mask"] == 2, return_indices=True)
        room_mask[removed] = evidence["room_mask"][nearest[0][removed], nearest[1][removed]]
    room_mask[original_additions] = 2
    graph.update({"repairs": repairs, "addedWallPixels": int(original_additions.sum()),
                  "wallVectors": widths, "removedWallPixels": int(removed.sum()),
                  "junctionThreshold": junction_threshold, "lineSupport": line_support,
                  "ensemble": ensemble,
                  "scope": "Predicted graph and bounded gap repair; no learned physical scale or room-function recommendation"})
    return {"room_mask": room_mask, "icon_mask": evidence["icon_mask"].copy(), "graph": graph}


def plan_from_structure(evidence, result):
    """Export only the changed Wall layer; preserve every other semantic layer."""
    from .inference import polygons_from_mask
    from .geometry_cleanup import cleanup_sample
    plan = deepcopy(evidence["baselinePlan"])
    if result["graph"]["addedWallPixels"] or result["graph"].get("removedWallPixels"):
        plan["walls"] = []
        for class_id, label in ((2, "Wall"), (8, "Railing")):
            regions = polygons_from_mask(result["room_mask"], class_id, label, minimum_area=25)
            for region in regions:
                region["id"] = "structure-wall-" + str(len(plan["walls"]) + 1)
                region["geometryMethod"] = "Supported learned-line wall strips and bracketed gap repair"
                plan["walls"].append(region)
        plan.pop("geometryCleanup", None)
        plan, _ = cleanup_sample(plan)
    graph = deepcopy(result["graph"])
    width, height = graph["workSize"]["width"], graph["workSize"]["height"]
    original_height, original_width = evidence["room_mask"].shape
    scale = np.array([original_width / width, original_height / height])
    for group, key in (("junctions", "point"), ("openingPoints", "point"), ("lines", "points"), ("repairs", "points"), ("wallVectors", "points")):
        for feature in graph[group]:
            feature[key] = (np.asarray(feature[key]) * scale).tolist()
    graph["coordinateSystem"] = "Original image pixels; origin at top-left"
    plan["structure"] = graph
    plan["geometrySource"] = "Current semantic prediction with learned junction/line evidence fusion"
    plan["note"] = "Predicted line evidence; review geometry and supply a measured scale. Door hinges remain unknown."
    return plan
