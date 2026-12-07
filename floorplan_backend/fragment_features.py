"""Measure drawing evidence for the tiny components removed by topology v2.

All production features use only the input image and pretrained predictions.
Annotations are intentionally absent. Component size nominates a review case;
it is not sufficient evidence that a short floorplan stroke is noise.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from .structure_decoder import work_maps, line_samples, pixel_values
from .topology_decoder import protected_masks


def fragment_context(evidence, image, graph):
    """Reproduce the exact v2 removal candidates and precompute drawing maps."""
    rooms, icons = work_maps(evidence)
    wall = np.isin(rooms, (2, 8))
    labels, count = ndimage.label(wall, np.ones((3, 3), np.uint8))
    sizes = np.bincount(labels.ravel())
    protected, junctions = protected_masks(icons, graph)
    corridor = np.zeros(wall.shape, np.uint8)
    for line in graph["lines"]:
        ends = np.rint(line["points"]).astype(int)
        cv2.line(corridor, tuple(ends[0]), tuple(ends[1]), 1, 9)
    height, width = wall.shape
    gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
    ink = gray < 200
    ink_near = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    large = wall & (sizes[labels] > 16)
    if large.any():
        distance, nearest = ndimage.distance_transform_edt(~large, return_indices=True)
    else:
        distance = np.full(wall.shape, np.inf)
        nearest = None
    scale = np.array([width / image.width, height / image.height])
    raw_lines = [{"points": np.asarray(line["points"], float) * scale, "score": line["score"]}
                 for line in evidence["hawp"]["lines"]]
    candidates = []
    for label in range(1, count + 1):
        if sizes[label] > 16:
            continue
        ys, xs = np.nonzero(labels == label)
        if (corridor[ys, xs].any() or protected[ys, xs].any() or junctions[ys, xs].any()
                or not np.any(rooms[ys, xs] == 2)):
            continue
        coordinates = np.column_stack((xs, ys)).astype(float)
        center = coordinates.mean(axis=0)
        covariance = (coordinates - center).T @ (coordinates - center) / len(coordinates)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        axis = eigenvectors[:, -1]
        span = float(np.ptp((coordinates - center) @ axis)) + 1
        elongation = float(np.sqrt((eigenvalues[-1] + 1 / 12) / (eigenvalues[0] + 1 / 12)))
        best_hawp_score = 0.0
        for line in raw_lines:
            first, last = line["points"]
            direction = last - first
            square_length = float(direction @ direction)
            if square_length < 1:
                continue
            position = np.clip((coordinates - first) @ direction / square_length, 0, 1)
            separation = np.linalg.norm(coordinates - (first + position[:, None] * direction), axis=1)
            if np.mean(separation <= 1.5) >= 0.5:
                best_hawp_score = max(best_hawp_score, float(line["score"]))
        nearest_index = int(np.argmin(distance[ys, xs]))
        start = coordinates[nearest_index]
        wall_distance = float(distance[ys[nearest_index], xs[nearest_index]])
        target = ([float(nearest[1, int(start[1]), int(start[0])]),
                   float(nearest[0, int(start[1]), int(start[0])])] if nearest is not None else None)
        bridge_alignment, bridge_ink = 0.0, 0.0
        if target is not None and wall_distance <= 16:
            direction = np.asarray(target) - center
            bridge_alignment = float(abs(direction @ axis) / max(np.linalg.norm(direction), 1e-9))
            bridge_ink = float(pixel_values(ink_near, line_samples([start, target])).mean())
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        heat = evidence["heatmaps"][:13, max(0, y0 - 2):y1 + 3, max(0, x0 - 2):x1 + 3]
        candidates.append({"label": int(label), "workPixels": int(len(xs)),
                           "coordinates": coordinates.tolist(), "center": center.tolist(),
                           "bounds": [x0, y0, x1 + 1, y1 + 1], "axis": axis.tolist(),
                           "axisSpan": span, "elongation": elongation,
                           "inkSupport": float(ink_near[ys, xs].mean()),
                           "exactInkSupport": float(ink[ys, xs].mean()),
                           "hawpScore": best_hawp_score, "typedPeak": float(heat.max()),
                           "nearestWallDistance": wall_distance if np.isfinite(wall_distance) else None,
                           "bridgeStart": start.tolist(), "bridgeTarget": target,
                           "bridgeAlignment": bridge_alignment, "bridgeInkSupport": bridge_ink})
    return {"wall": wall, "rooms": rooms, "icons": icons, "labels": labels,
            "protected": protected, "junctions": junctions, "corridor": corridor.astype(bool),
            "ink": ink, "inkNear": ink_near, "gray": gray, "candidates": candidates}
