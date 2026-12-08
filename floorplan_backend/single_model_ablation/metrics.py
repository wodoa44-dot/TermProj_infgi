"""Common structural scoring independent of either model's decoder or confidence.

HAWP line pixels are not wall areas. Unsupported Wall IoU stays null, including
in averages and the HTML report. All common geometry uses the same work grid.
"""
import cv2
import numpy as np
import torch
from scipy import ndimage
from ..structure_metrics import common_skeleton, skeleton_measures, match_points


def measure(mask, wall, truth_rooms, work_size):
    height, width = work_size
    truth = cv2.resize(np.isin(truth_rooms, (2, 8)).astype(np.uint8),
                       (width, height), interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
    predicted_graph, truth_graph = common_skeleton(mask), common_skeleton(truth)
    diagonal = float(np.hypot(width, height))
    structure = {str(f): skeleton_measures(predicted_graph, truth_graph, diagonal*f)
                 for f in (.005, .01, .02)}
    actual_wall = cv2.resize((truth_rooms == 2).astype(np.uint8), (width, height),
                             interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
    union = None if wall is None else int((wall | actual_wall).sum())
    intersection = None if wall is None else int((wall & actual_wall).sum())
    return {"centerline": structure["0.01"]["centerline"]["f1"],
            "junction": structure["0.01"]["junctions"]["f1"],
            "wallIoU": intersection/union if union else None,
            "wallIntersection": intersection, "wallUnion": union,
            "structure": structure,
            "workSize": {"height": height, "width": width}}


def heatmap_points(heatmap):
    """Collapse types, resample to 128-square, NMS at a fixed 0.5 threshold."""
    probability = torch.nn.functional.interpolate(heatmap.detach().float(),
        (128, 128), mode="bilinear", align_corners=False).amax(1)[0].cpu().numpy()
    maxima = (probability >= .5) & (probability == ndimage.maximum_filter(probability, 3))
    labels, count = ndimage.label(maxima, np.ones((3, 3)))
    centers = ndimage.center_of_mass(maxima, labels, range(1, count+1)) if count else []
    return np.asarray([[x, y] for y, x in centers], dtype=float).reshape(-1, 2)


def heatmap_score(prediction, truth):
    predicted = heatmap_points(prediction["junctionLogits"].sigmoid())
    actual = heatmap_points(truth["shapeJunction"])
    return match_points(predicted, actual, np.hypot(128, 128)*.01)[1]


def aggregate(rows):
    def mean(key):
        values = [r[key] for r in rows if r.get(key) is not None]
        return float(np.mean(values)) if values else None
    result = {key: mean(key) for key in ("centerline", "junction", "wallIoU", "heatmapJunctionF1")}
    result["selectionScore"] = .6*(result["centerline"] or 0)+.4*(result["junction"] or 0)
    return result


def paired(rows, first, second, metric):
    values = [r["arms"][first][metric]-r["arms"][second][metric] for r in rows
              if r["arms"][first].get(metric) is not None and r["arms"][second].get(metric) is not None]
    if not values:
        return None
    delta = np.asarray(values)
    rng = np.random.default_rng(2039)
    draws = delta[rng.integers(0, len(delta), (2000, len(delta)))].mean(1)
    return {"difference": float(delta.mean()), "wins": int((delta>1e-9).sum()),
            "ties": int((np.abs(delta)<=1e-9).sum()), "losses": int((delta < -1e-9).sum()),
            "pairedBootstrap95": np.quantile(draws, [.025, .975]).tolist(),
            "scope": "Descriptive fixed-cohort resampling; one training seed."}
