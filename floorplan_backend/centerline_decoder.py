"""Restore short floorplan strokes subject to a predicted local graph budget.

The guard never reads truth or F1. It checks whether a proposed physical join
adds unsupported endpoints/branches to the predicted drawing. This avoids the
duplicate-terminal cost observed in the failed evidence-only retention trial.
No larger-island deletion from that diagnostic is applied here.
"""
from __future__ import annotations

from copy import deepcopy
import itertools

import cv2
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

from .fragment_decoder import prepare_fragments, retention_reasons, attachment_proposals
from .topology_decoder import supported_gaps, project_wall_mask


def local_nodes(mask, bounds):
    """Read endpoint/branch clusters from predicted pixels, excluding crop edges."""
    height, width = mask.shape
    x0, y0, x1, y1 = bounds
    left, top = max(0, x0 - 24), max(0, y0 - 24)
    right, bottom = min(width, x1 + 24), min(height, y1 + 24)
    skeleton = skeletonize(mask[top:bottom, left:right])
    degree = ndimage.convolve(skeleton.astype(np.uint8), np.ones((3, 3), np.uint8),
                              mode="constant") - skeleton
    inside = np.zeros(skeleton.shape, bool)
    inside[3:-3, 3:-3] = True
    return {"endpoints": int(ndimage.label(skeleton & (degree == 1) & inside, np.ones((3, 3)))[1]),
            "branches": int(ndimage.label(skeleton & (degree >= 3) & inside, np.ones((3, 3)))[1])}


def graph_budget(before, after, budget):
    if budget == "separate":
        return after["endpoints"] <= before["endpoints"] and after["branches"] <= before["branches"]
    return after["endpoints"] + after["branches"] <= before["endpoints"] + before["branches"]


def spanning_hawp(evidence, image, terminals, work_shape):
    """Require an actually observed line across both ends of a new enclosure."""
    scale = np.array([work_shape[1] / image.width, work_shape[0] / image.height])
    terminals = np.asarray(terminals, float)
    for raw in evidence["hawp"]["lines"]:
        if raw["score"] < 0.05:
            continue
        first, last = np.asarray(raw["points"], float) * scale
        direction = last - first
        length = float(direction @ direction)
        if length < 1:
            continue
        position = (terminals - first) @ direction / length
        nearest = first + np.clip(position, 0, 1)[:, None] * direction
        if np.all(np.linalg.norm(nearest - terminals, axis=1) <= 2):
            return True
    return False


def proposals(context, fragment, distance, two_ended, refined):
    """Use observed terminal/surface joins; optional paired joins keep both ends."""
    singles = attachment_proposals(context, fragment, distance)
    result = list(singles)
    collinear = [item for item in singles if item["kind"] == "collinear terminal"]
    axis, center = np.asarray(fragment["axis"]), np.asarray(fragment["center"])
    if two_ended:
        for first, last in itertools.combinations(collinear, 2):
            terminals = np.array([first["points"][1], last["points"][1]])
            if np.prod((terminals - center) @ axis) >= 0:
                continue
            result.append({"brush": first["brush"] | last["brush"], "points": terminals.tolist(),
                           "kind": "two-ended collinear join", "inkSupport": min(first["inkSupport"], last["inkSupport"]),
                           "lengthWorkPixels": first["lengthWorkPixels"] + last["lengthWorkPixels"]})
    source = context["labels"] == fragment["label"]
    x0, y0, x1, y1 = fragment["bounds"]
    window = np.zeros(refined.shape, bool)
    window[max(0, y0 - 2):y1 + 2, max(0, x0 - 2):x1 + 2] = True
    for proposal in list(result):
        base = refined | source | proposal["brush"]
        closed = cv2.morphologyEx(base.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
        added = closed & ~base & window
        if added.any():
            result.append({**proposal, "brush": proposal["brush"] | added,
                           "kind": proposal["kind"] + " with bounded notch fill"})
    return sorted(result, key=lambda item: (int((item["brush"] & ~refined).sum()), item["lengthWorkPixels"]))


def restore_fragment(evidence, image, refined, context, fragment, *, distance, budget, two_ended, use_guard):
    """Keep complete source pixels only with a connected, supported local join."""
    source = context["labels"] == fragment["label"]
    before_nodes = local_nodes(refined, fragment["bounds"])
    before_components = ndimage.label(refined, np.ones((3, 3)))[1]
    before_background = ndimage.label(~refined)[1]
    rejected = {"opening": 0, "drawing": 0, "thirdComponent": 0, "unconnected": 0,
                "enclosure": 0, "newNodes": 0}
    for proposal in proposals(context, fragment, distance, two_ended, refined):
        brush = proposal["brush"]
        if np.any(brush & context["protected"]):
            rejected["opening"] += 1
            continue
        fresh = brush & ~refined & ~source
        ink = float(context["inkNear"][fresh].mean()) if fresh.any() else 1.0
        if ink < 0.75:
            rejected["drawing"] += 1
            continue
        touched = set(np.unique(context["labels"][brush])) - {0, fragment["label"]}
        allowed_count = 2 if two_ended and proposal["kind"].startswith("two-ended") else 1
        if not touched or len(touched) > allowed_count or any(
                not np.any(context["largeWall"] & (context["labels"] == item)) for item in touched):
            rejected["thirdComponent"] += 1
            continue
        candidate = refined | source | brush
        labels, component_count = ndimage.label(candidate, np.ones((3, 3)))
        if component_count > before_components:
            rejected["unconnected"] += 1
            continue
        coordinates = np.asarray(fragment["coordinates"], int)
        attached_label = labels[coordinates[0, 1], coordinates[0, 0]]
        if not np.any((labels == attached_label) & context["largeWall"]):
            rejected["unconnected"] += 1
            continue
        if ndimage.label(~candidate)[1] > before_background and not spanning_hawp(
                evidence, image, proposal["points"], refined.shape):
            rejected["enclosure"] += 1
            continue
        after_nodes = local_nodes(candidate, fragment["bounds"])
        if use_guard and not graph_budget(before_nodes, after_nodes, budget):
            rejected["newNodes"] += 1
            continue
        record = {key: value for key, value in proposal.items() if key != "brush"}
        record.update({"source": "Graph-guarded short-wall restoration", "beforeLocalNodes": before_nodes,
                       "afterLocalNodes": after_nodes, "inkSupport": ink,
                       "addedWorkPixels": int((candidate & ~refined & ~source).sum())})
        return candidate, record, rejected
    return refined, None, rejected


def decode_centerline(evidence, image, *, rule="neural", distance=3, budget="separate", two_ended=False,
                      use_guard=True, prepared=None):
    """Restore credible tiny walls under a truth-free local graph constraint."""
    if rule not in ("neural", "combined") or distance not in (3, 9) or budget not in ("separate", "total") or type(two_ended) is not bool:
        raise ValueError("Use the predeclared graph restoration profiles")
    context = prepared if prepared is not None else prepare_fragments(evidence, image)
    graph = deepcopy(context["graph"])
    wall, refined = context["wall"], context["wall"].copy()
    for fragment in context["candidates"]:
        refined[context["labels"] == fragment["label"]] = False
    reviews, attachments = [], []
    ordered = sorted(context["candidates"], key=lambda item: (-item["hawpScore"], -item["axisSpan"], item["label"]))
    for fragment in ordered:
        reasons = retention_reasons(fragment, rule=rule, distance=distance)
        record, rejected = None, {}
        if reasons:
            refined, record, rejected = restore_fragment(evidence, image, refined, context, fragment,
                distance=distance, budget=budget, two_ended=two_ended, use_guard=use_guard)
        if record:
            attachments.append(record)
        reviews.append({"component": fragment["label"], "decision": "retained" if record else "not-restored",
                        "reasons": reasons, "workPixelCenter": fragment["center"], "workPixelBounds": fragment["bounds"],
                        "workPixels": fragment["workPixels"], "axisSpan": fragment["axisSpan"],
                        "inkSupport": fragment["inkSupport"], "hawpScore": fragment["hawpScore"],
                        "nearestWallDistance": fragment["nearestWallDistance"],
                        "attachment": record["kind"] if record else None, "rejectedProposals": rejected,
                        "beforeLocalNodes": record["beforeLocalNodes"] if record else None,
                        "afterLocalNodes": record["afterLocalNodes"] if record else None})
    additions, repairs = supported_gaps(refined, graph, context["protected"], context["ink"], 6)
    refined |= additions
    refined[context["junctions"] & wall] = True
    refined[context["protected"]] = wall[context["protected"]]
    room_mask, added, removed = project_wall_mask(evidence, refined)
    graph.update({"repairs": repairs + attachments, "wallVectors": [], "ensemble": True,
                  "addedWallPixels": added, "removedWallPixels": removed,
                  "junctionThreshold": 0.4, "lineSupport": 0.85,
                  "profile": {"rule": rule, "distance": distance, "budget": budget, "two_ended": two_ended},
                  "fragmentReviews": reviews, "fragmentReviewCoordinateSystem": "Work grid pixels; see workSize",
                  "fragmentCounts": {"reviewed": len(reviews), "retained": len(attachments),
                                     "removed": len(reviews) - len(attachments), "attached": len(attachments)},
                  "localGraphGuardEnabled": use_guard,
                  "scope": "Truth-free stroke/model retention with predicted local endpoint/branch budget and physical attachment. No medium-island deletion, changed scorer, retraining or unseen guarantee."})
    return {"room_mask": room_mask, "icon_mask": evidence["icon_mask"].copy(), "graph": graph}
