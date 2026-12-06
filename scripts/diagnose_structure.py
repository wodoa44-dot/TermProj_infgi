"""Isolate the previous structural decoder's losses on development images.

Actual cached pretrained predictions are verified by the unchanged acquisition
module. No regression image or annotation is used to choose new parameters.
Every edit is counted against the same original-resolution SVG Wall mask.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from floorplan_backend.evaluate import load_ground_truth, sha256_file
from floorplan_backend.evaluate_structure import aggregate, source_hashes
from floorplan_backend.structure_decoder import (
    work_maps, learned_graph, regularize_wall_vectors, fill_bracketed_gaps,
    decode_structure,
)
from floorplan_backend.structure_evidence import cached_evidence, canonical_sha
from floorplan_backend.structure_metrics import assess_masks

DIRECTORY = ROOT / "docs/structure_v2"


def project_work_wall(evidence, refined):
    """Match the old decoder's pixel transfer, retaining original Railing labels."""
    rooms, _ = work_maps(evidence)
    before = np.isin(rooms, (2, 8))
    height, width = evidence["room_mask"].shape
    resize = lambda array: cv2.resize(array.astype(np.uint8), (width, height),
                                      interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
    added = resize(refined & ~before) & ~np.isin(evidence["icon_mask"], (1, 2))
    added &= ~np.isin(evidence["room_mask"], (2, 8))
    removed = resize(before & ~refined) & (evidence["room_mask"] == 2)
    result = evidence["room_mask"].copy()
    if removed.any():
        from scipy.ndimage import distance_transform_edt
        _, nearest = distance_transform_edt(result == 2, return_indices=True)
        result[removed] = result[nearest[0][removed], nearest[1][removed]]
    result[added] = 2
    return result


def edit_attribution(before, after, truth):
    """Positive/negative pixel evidence isolates harmful additions and removals."""
    added, removed = after & ~before, before & ~after
    return {"addedTrueWall": int((added & truth).sum()),
            "addedFalseWall": int((added & ~truth).sum()),
            "removedTrueWall": int((removed & truth).sum()),
            "removedFalseWall": int((removed & ~truth).sum())}


def main():
    output = DIRECTORY / "diagnosis.json"
    if output.exists() or output.with_suffix(".ndjson").exists():
        raise ValueError("Preserve existing diagnostics; use a separate experiment")
    manifest_path = ROOT / "docs/structure_improvement/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = []
    bindings = {**source_hashes(), "scripts/diagnose_structure.py": canonical_sha(__file__)}
    for sample in (item for item in manifest["samples"] if item["partition"] == "development"):
        image = ROOT / manifest["dataRoot"] / sample["image"]
        svg = ROOT / manifest["dataRoot"] / sample["annotation"]
        if sha256_file(image) != sample["image_sha256"] or sha256_file(svg) != sample["annotation_sha256"]:
            raise ValueError("Frozen source image/annotation changed")
        evidence = cached_evidence(image, ROOT / ".cache/structure-evidence")
        height, width = evidence["room_mask"].shape
        truth_rooms, truth_icons = load_ground_truth(svg, height, width)
        rooms, icons = work_maps(evidence)
        wall, openings = np.isin(rooms, (2, 8)), np.isin(icons, (1, 2))
        graph = learned_graph(evidence, junction_threshold=0.4, line_support=0.85)
        vector_wall, _ = regularize_wall_vectors(wall, openings, graph)
        gaps, _ = fill_bracketed_gaps(wall, openings, graph)
        cases = [("baseline", evidence["room_mask"]),
                 ("old_vector_only", project_work_wall(evidence, vector_wall)),
                 ("old_gap_only", project_work_wall(evidence, wall | gaps)),
                 ("old_junction", decode_structure(evidence, junction_threshold=0.4, line_support=0.85)["room_mask"]),
                 ("old_ensemble", decode_structure(evidence, junction_threshold=0.4, line_support=0.85, ensemble=True)["room_mask"])]
        for method, prediction in cases:
            started = time.perf_counter()
            row = {"id": sample["id"], "method": method, "profileId": method, "profile": None,
                   "imageSha256": sample["image_sha256"], "annotationSha256": sample["annotation_sha256"],
                   "decodeSeconds": 0.0,
                   "metrics": assess_masks(prediction, evidence["icon_mask"], truth_rooms, truth_icons,
                                           evidence["metadata"]["workSize"], evidence),
                   "editAttribution": edit_attribution(evidence["room_mask"] == 2, prediction == 2, truth_rooms == 2)}
            row["measurementSeconds"] = time.perf_counter() - started
            edits = row["editAttribution"]
            row["graphCounts"] = {"addedWallPixels": edits["addedTrueWall"] + edits["addedFalseWall"],
                                  "removedWallPixels": edits["removedTrueWall"] + edits["removedFalseWall"]}
            rows.append(row)
            with output.with_suffix(".ndjson").open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps({"diagnosed": sample["id"], "images": len(rows) // 5}), flush=True)
    if bindings != {**source_hashes(), "scripts/diagnose_structure.py": canonical_sha(__file__)}:
        raise ValueError("Diagnostic sources changed during measurement")
    attribution = {method: {key: sum(row["editAttribution"][key] for row in rows if row["method"] == method)
                            for key in rows[0]["editAttribution"]} for method, _ in cases}
    result = {"generatedAtUtc": datetime.now(timezone.utc).isoformat(), "partition": "development",
              "manifestSha256": sha256_file(manifest_path), "sourceSha256": bindings,
              "aggregate": aggregate(rows), "editAttribution": attribution, "rows": rows,
              "scope": "Development-only controlled ablation of previous reconstruction; diagnosis is not new neural inference or an unseen benchmark. Decode timings are not compared in this diagnostic."}
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"aggregate": result["aggregate"], "editAttribution": attribution}), flush=True)


if __name__ == "__main__":
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    main()
