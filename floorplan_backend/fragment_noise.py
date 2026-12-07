"""Review larger isolated clutter with the same truth-free stroke features.

The first fragment experiment showed that retention alone can add duplicate
endpoints. This separate module examines compact, unsupported islands just
above the old area cutoff instead of lowering any junction evaluation standard.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage


def noise_candidates(evidence, image, prepared):
    """Return features for unprotected 17..128 pixel components, not decisions."""
    context = prepared
    labels, wall = context["labels"], context["wall"]
    sizes = np.bincount(labels.ravel())
    supported = context["corridor"] | context["junctions"] | context["protected"]
    established = wall & ((sizes[labels] > 128) | supported)
    distance = ndimage.distance_transform_edt(~established) if established.any() else np.full(wall.shape, np.inf)
    scale = np.array([wall.shape[1] / image.width, wall.shape[0] / image.height])
    raw = [(np.asarray(line["points"], float) * scale, line["score"]) for line in evidence["hawp"]["lines"]]
    candidates = []
    for label in range(1, len(sizes)):
        if not 16 < sizes[label] <= 128:
            continue
        ys, xs = np.nonzero(labels == label)
        if supported[ys, xs].any() or not (context["rooms"][ys, xs] == 2).any():
            continue
        points = np.column_stack((xs, ys)).astype(float)
        center = points.mean(axis=0)
        covariance = (points - center).T @ (points - center) / len(points)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        elongation = float(np.sqrt((eigenvalues[-1] + 1 / 12) / (eigenvalues[0] + 1 / 12)))
        span = float(np.ptp((points - center) @ eigenvectors[:, -1])) + 1
        score = 0.0
        for (first, last), confidence in raw:
            delta = last - first
            length = float(delta @ delta)
            if length < 1:
                continue
            position = np.clip((points - first) @ delta / length, 0, 1)
            separations = np.linalg.norm(points - first - position[:, None] * delta, axis=1)
            if np.mean(separations <= 1.5) >= 0.5:
                score = max(score, float(confidence))
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        heat = evidence["heatmaps"][:13, max(0, y0 - 2):y1 + 3, max(0, x0 - 2):x1 + 3]
        nearest = float(distance[ys, xs].min())
        candidates.append({"label": int(label), "workPixels": int(sizes[label]),
                           "workPixelCenter": center.tolist(), "workPixelBounds": [x0, y0, x1 + 1, y1 + 1],
                           "axisSpan": span, "elongation": elongation,
                           "inkSupport": float(context["inkNear"][ys, xs].mean()),
                           "typedPeak": float(heat.max()), "hawpScore": score,
                           "nearestWallDistance": nearest if np.isfinite(nearest) else None})
    return candidates


def noise_reasons(fragment, *, maximum_area, rule):
    """Require image contradiction or unsupported compactness, not area alone."""
    if fragment["workPixels"] > maximum_area:
        return []
    near = fragment["nearestWallDistance"]
    blank = (fragment["inkSupport"] <= 0.25 and fragment["elongation"] < 3
             and fragment["typedPeak"] < 0.1 and fragment["hawpScore"] < 0.5)
    compact = (fragment["elongation"] < 2 and fragment["axisSpan"] < 12
               and fragment["typedPeak"] < 0.1 and (near is None or near > 9))
    result = []
    if blank:
        result.append("Compact semantic island contradicted by input drawing and model evidence")
    if rule == "compact" and compact:
        result.append("Isolated compact island without supported Wall lines or typed nodes")
    return result
