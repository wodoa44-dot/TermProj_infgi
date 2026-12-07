"""Protect credible short wall strokes and attach them using drawing geometry.

All decisions use image/model evidence; no SVG, reference metric or evaluation
result is read at inference. The v2 line model, opening protection, contour
widths and six-pixel gap policy are unchanged. Only tiny-component handling
and explicitly checked local attachments are new.
"""
from __future__ import annotations

from copy import deepcopy
import math

import cv2
import numpy as np
from scipy import ndimage

from .fragment_features import fragment_context
from .structure_decoder import line_samples, pixel_values
from .topology_decoder import topology_graph, supported_gaps, project_wall_mask


def prepare_fragments(evidence, image):
    """Share identical predicted evidence across profiles without model reruns."""
    graph = topology_graph(evidence, ensemble=True)
    context = fragment_context(evidence, image, graph)
    sizes = np.bincount(context["labels"].ravel())
    context["largeWall"] = context["wall"] & (sizes[context["labels"]] > 16)
    context["graph"] = graph
    return context


def retention_reasons(fragment, *, rule, distance):
    """A small area nominates review; stroke and model evidence decide retention."""
    near = fragment["nearestWallDistance"]
    if near is None or near > distance:
        return []
    drawing = fragment["inkSupport"] >= 0.75 and fragment["axisSpan"] >= 3
    stroke = drawing and fragment["elongation"] >= 1.5
    neural = drawing and (fragment["hawpScore"] >= 0.5 or fragment["typedPeak"] >= 0.1)
    reasons = []
    if rule in ("stroke", "combined") and stroke:
        reasons.append("Elongated input stroke near an established wall")
    if rule in ("neural", "combined") and neural:
        reasons.append("Short stroke supported by raw HAWP or typed-junction evidence")
    return reasons


def attachment_proposals(context, fragment, maximum_distance):
    """Propose collinear terminal joins or narrow parallel-surface joins."""
    height, width = context["wall"].shape
    center, axis = np.asarray(fragment["center"]), np.asarray(fragment["axis"])
    coordinates = np.asarray(fragment["coordinates"])
    x0, y0, x1, y1 = fragment["bounds"]
    left, top = max(0, x0 - maximum_distance - 2), max(0, y0 - maximum_distance - 2)
    right, bottom = min(width, x1 + maximum_distance + 2), min(height, y1 + maximum_distance + 2)
    ys, xs = np.nonzero(context["largeWall"][top:bottom, left:right])
    if not len(xs):
        return []
    targets = np.column_stack((xs + left, ys + top)).astype(float)
    projection = (coordinates - center) @ axis
    target_projection = (targets - center) @ axis
    perpendicular = np.abs((targets - center) @ np.array([-axis[1], axis[0]]))
    proposals = []
    for sign in (-1, 1):
        tip = coordinates[int(np.argmax(sign * projection))]
        ahead = sign * target_projection > np.max(sign * projection)
        distance = np.linalg.norm(targets - tip, axis=1)
        candidates = np.flatnonzero(ahead & (perpendicular <= 1.5) & (distance <= maximum_distance))
        for index in sorted(candidates, key=lambda item: distance[item])[:12]:
            target = targets[index]
            delta = target - tip
            if abs(float(delta @ axis)) / max(np.linalg.norm(delta), 1e-9) < math.cos(math.radians(25)):
                continue
            ink = float(pixel_values(context["inkNear"], line_samples([tip, target])).mean())
            if ink < 0.75:
                continue
            brush = np.zeros(context["wall"].shape, np.uint8)
            cv2.line(brush, tuple(np.rint(tip).astype(int)), tuple(target.astype(int)), 1, 1)
            proposals.append({"brush": brush.astype(bool), "points": [tip.tolist(), target.tolist()],
                              "kind": "collinear terminal", "inkSupport": ink,
                              "lengthWorkPixels": float(np.linalg.norm(delta))})
            break
    # A thin disconnected strip parallel to an existing wall is often part of
    # that wall surface. Fill only its <=2.5px separation, not a uniform-width
    # rectangle along the entire wall. This preserves the original fragment.
    if fragment["nearestWallDistance"] is not None and fragment["nearestWallDistance"] <= 2.5:
        local = targets[np.linalg.norm(targets - center, axis=1) <= 7]
        if len(local) >= 4:
            covariance = np.cov(local.T, bias=True)
            _, directions = np.linalg.eigh(covariance)
            parallel = abs(float(directions[:, -1] @ axis)) >= math.cos(math.radians(20))
            if parallel:
                brush = np.zeros(context["wall"].shape, np.uint8)
                links = []
                for point in coordinates:
                    distances = np.linalg.norm(targets - point, axis=1)
                    target = targets[int(np.argmin(distances))]
                    if distances.min() <= 2.5:
                        samples = line_samples([point, target])
                        if pixel_values(context["inkNear"], samples).mean() >= 0.75:
                            cv2.line(brush, tuple(point.astype(int)), tuple(target.astype(int)), 1, 1)
                            links.append([point.tolist(), target.tolist()])
                if links:
                    proposals.append({"brush": brush.astype(bool), "points": links[0],
                                      "kind": "narrow parallel surface", "inkSupport": float(context["inkNear"][brush > 0].mean()),
                                      "lengthWorkPixels": float(fragment["nearestWallDistance"])})
    return sorted(proposals, key=lambda item: (item["lengthWorkPixels"], int(item["brush"].sum())))


def attach_fragment(refined, context, fragment, maximum_distance):
    """Accept a one-target join without sealing a new region or touching a third."""
    for proposal in attachment_proposals(context, fragment, maximum_distance):
        brush = proposal["brush"]
        if np.any(brush & context["protected"]):
            continue
        touched = set(np.unique(context["labels"][brush])) - {0, fragment["label"]}
        if len(touched) != 1:
            continue
        target = next(iter(touched))
        if not np.any(context["largeWall"] & (context["labels"] == target)):
            continue
        candidate = refined | brush
        if ndimage.label(~candidate)[1] > ndimage.label(~refined)[1]:
            continue
        before_labels, before_count = ndimage.label(refined, np.ones((3, 3), np.uint8))
        after_labels, after_count = ndimage.label(candidate, np.ones((3, 3), np.uint8))
        # One tiny component must become attached to one existing structure.
        # A brush cannot silently cross another furniture/text/wall island.
        if after_count != before_count - 1:
            continue
        source_point = np.rint(fragment["center"]).astype(int)
        source_pixels = np.asarray(fragment["coordinates"], int)
        source_labels = after_labels[source_pixels[:, 1], source_pixels[:, 0]]
        if len(np.unique(source_labels)) != 1 or not source_labels[0]:
            continue
        added = brush & ~refined
        if not added.any():
            continue
        record = {key: value for key, value in proposal.items() if key != "brush"}
        record["addedWorkPixels"] = int(added.sum())
        return candidate, record
    return refined, None


def decode_fragments(evidence, image, *, rule="combined", distance=3, attach=True, prepared=None):
    """Apply only the predeclared component rule and bounded attachment profile."""
    if rule not in ("stroke", "neural", "combined", "keep_all") or distance not in (3, 9) or type(attach) is not bool:
        raise ValueError("Use the frozen fragment comparison profiles")
    context = prepared if prepared is not None else prepare_fragments(evidence, image)
    graph = deepcopy(context["graph"])
    wall, refined = context["wall"], context["wall"].copy()
    reviews, retained = [], []
    for fragment in context["candidates"]:
        reasons = (["Never-delete control"] if rule == "keep_all" else
                   retention_reasons(fragment, rule=rule, distance=distance))
        region = context["labels"] == fragment["label"]
        if reasons:
            retained.append(fragment)
        else:
            refined[region] = False
        reviews.append({"component": fragment["label"], "decision": "retained" if reasons else "removed",
                        "reasons": reasons or ["Insufficient stroke/model evidence in the selected rule"],
                        "workPixelCenter": fragment["center"], "workPixelBounds": fragment["bounds"],
                        "workPixels": fragment["workPixels"], "axisSpan": fragment["axisSpan"],
                        "elongation": fragment["elongation"], "inkSupport": fragment["inkSupport"],
                        "hawpScore": fragment["hawpScore"], "typedPeak": fragment["typedPeak"],
                        "nearestWallDistance": fragment["nearestWallDistance"], "attachment": None})
    attachments = []
    if attach and rule != "keep_all":
        for fragment in retained:
            refined, record = attach_fragment(refined, context, fragment, min(distance, 9))
            if record:
                record["source"] = "Guarded short-fragment " + record["kind"]
                attachments.append(record)
                review = next(item for item in reviews if item["component"] == fragment["label"])
                review["attachment"] = record["kind"]
    # The established six-pixel gap decoder and its opening masks are shared.
    additions, repairs = supported_gaps(refined, graph, context["protected"], context["ink"], 6)
    refined |= additions
    refined[context["junctions"] & wall] = True
    refined[context["protected"]] = wall[context["protected"]]
    room_mask, added, removed = project_wall_mask(evidence, refined)
    graph.update({"repairs": repairs + attachments, "wallVectors": [], "ensemble": True,
                  "addedWallPixels": added, "removedWallPixels": removed,
                  "junctionThreshold": 0.4, "lineSupport": 0.85,
                  "profile": {"rule": rule, "distance": distance, "attach": attach},
                  "fragmentReviews": reviews, "fragmentReviewCoordinateSystem": "Work grid pixels; see workSize",
                  "fragmentCounts": {"reviewed": len(reviews), "retained": len(retained),
                                     "removed": len(reviews) - len(retained), "attached": len(attachments)},
                  "scope": "Truth-free short-wall review with stroke/model agreement and guarded attachment. Original v2 line evidence, contours, openings and gap rules retained. No trained classifier or unseen guarantee."})
    return {"room_mask": room_mask, "icon_mask": evidence["icon_mask"].copy(), "graph": graph}
