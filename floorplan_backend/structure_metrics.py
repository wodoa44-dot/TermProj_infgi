"""Independent, common structural metrics from official SVG Wall label masks.

No inference code, predicted confidences or decoder thresholds define truth.
Every method is assessed with the same skeletonizer, junction detector and
one-to-one matching. Learned-graph diagnostics are reported separately.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from skimage.morphology import skeletonize


def precision_recall_f1(true_positive, predicted, actual):
    precision = true_positive / predicted if predicted else None
    recall = true_positive / actual if actual else None
    if predicted == 0 and actual == 0:
        f1 = None
    else:
        f1 = 2 * true_positive / (predicted + actual)
    return {"precision": precision, "recall": recall, "f1": f1,
            "truePositive": int(true_positive), "predicted": int(predicted), "actual": int(actual)}


def common_skeleton(mask):
    """Return wall centerline pixels, degree-change clusters and components."""
    skeleton = skeletonize(np.asarray(mask, dtype=bool))
    neighbors = ndimage.convolve(skeleton.astype(np.uint8), np.ones((3, 3), np.uint8),
                                  mode="constant", cval=0) - skeleton
    special = skeleton & ((neighbors == 1) | (neighbors >= 3))
    labels, count = ndimage.label(special, np.ones((3, 3), np.uint8))
    centers = ndimage.center_of_mass(special, labels, range(1, count + 1)) if count else []
    points = np.array([[center[1], center[0]] for center in centers], dtype=float).reshape(-1, 2)
    components, component_count = ndimage.label(skeleton, np.ones((3, 3), np.uint8))
    return {"skeleton": skeleton, "junctions": points, "components": components,
            "componentCount": int(component_count)}


def match_points(predicted, truth, tolerance):
    """Maximize valid one-to-one matches, then minimize matched distance."""
    predicted = np.asarray(predicted, dtype=float).reshape(-1, 2)
    truth = np.asarray(truth, dtype=float).reshape(-1, 2)
    if not len(predicted) or not len(truth):
        return [], precision_recall_f1(0, len(predicted), len(truth))
    distances = np.linalg.norm(predicted[:, None] - truth[None], axis=-1)
    costs = np.where(distances <= tolerance, distances / max(tolerance, 1e-9), 1e6)
    first, second = linear_sum_assignment(costs)
    matches = [(int(a), int(b)) for a, b in zip(first, second) if distances[a, b] <= tolerance]
    return matches, precision_recall_f1(len(matches), len(predicted), len(truth))


def skeleton_measures(predicted, truth, tolerance):
    """Symmetric tolerance coverage with complete pixel-length denominators."""
    to_truth = ndimage.distance_transform_edt(~truth["skeleton"])
    to_prediction = ndimage.distance_transform_edt(~predicted["skeleton"])
    predicted_count = int(predicted["skeleton"].sum())
    actual_count = int(truth["skeleton"].sum())
    precision = (float((to_truth[predicted["skeleton"]] <= tolerance).mean())
                 if predicted_count and actual_count else 0.0 if predicted_count else None)
    recall = (float((to_prediction[truth["skeleton"]] <= tolerance).mean())
              if actual_count and predicted_count else 0.0 if actual_count else None)
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and precision + recall else
          None if not predicted_count and not actual_count else 0.0)
    matches, junctions = match_points(predicted["junctions"], truth["junctions"], tolerance)
    false_connections = missed_connections = compared_pairs = 0

    def component(graph, index):
        x, y = np.rint(graph["junctions"][index]).astype(int)
        # A degree-cluster centroid can lie off the one-pixel skeleton. Assign
        # its nearest skeleton pixel, rather than inventing a zero component.
        if graph["components"][y, x]:
            return int(graph["components"][y, x])
        ys, xs = np.nonzero(graph["skeleton"])
        nearest = np.argmin((xs - x) ** 2 + (ys - y) ** 2)
        return int(graph["components"][ys[nearest], xs[nearest]])

    correspondence = [(component(predicted, first), component(truth, second)) for first, second in matches]
    for index, (first_predicted, first_truth) in enumerate(correspondence):
        for second_predicted, second_truth in correspondence[:index]:
            compared_pairs += 1
            predicted_connected = first_predicted == second_predicted
            actual_connected = first_truth == second_truth
            false_connections += int(predicted_connected and not actual_connected)
            missed_connections += int(actual_connected and not predicted_connected)
    return {"centerline": {"precision": precision, "recall": recall, "f1": f1,
                            "predictedPixels": predicted_count, "actualPixels": actual_count},
            "junctions": junctions, "components": predicted["componentCount"],
            "connectivity": {"spuriousPairs": false_connections, "missedPairs": missed_connections,
                             "comparedMatchedPairs": compared_pairs}}


def assess_masks(room_mask, icon_mask, truth_rooms, truth_icons, work_size, reference=None):
    """Measure pixel Wall IoU and common structural metrics at three tolerances."""
    width, height = work_size["width"], work_size["height"]
    predicted_wall = room_mask == 2
    actual_wall = truth_rooms == 2
    intersection = int((predicted_wall & actual_wall).sum())
    union = int((predicted_wall | actual_wall).sum())
    predicted_work = cv2.resize(np.isin(room_mask, (2, 8)).astype(np.uint8), (width, height),
                                interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
    truth_work = cv2.resize(np.isin(truth_rooms, (2, 8)).astype(np.uint8), (width, height),
                            interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
    predicted_graph, truth_graph = common_skeleton(predicted_work), common_skeleton(truth_work)
    diagonal = float(np.hypot(width, height))
    structure = {str(fraction): skeleton_measures(predicted_graph, truth_graph, fraction * diagonal)
                 for fraction in (0.005, 0.01, 0.02)}
    result = {"wallIoU": intersection / union if union else None,
              "wallIntersection": intersection, "wallUnion": union,
              "wallPixels": int(predicted_wall.sum()), "truthWallPixels": int(actual_wall.sum()),
              "structure": structure,
              "wallPixelsInsideTrueOpenings": int((predicted_wall & np.isin(truth_icons, (1, 2))).sum()),
              "workSize": work_size}
    if reference is not None:
        result["doorAndWindowMasksUnchanged"] = bool(np.array_equal(icon_mask, reference["icon_mask"]))
        result["originalWallPixelsPreserved"] = bool(np.all(predicted_wall[reference["room_mask"] == 2]))
        result["newWallPixelsInsidePredictedOpenings"] = int(
            (predicted_wall & (reference["room_mask"] != 2) & np.isin(icon_mask, (1, 2))).sum())
    return result
