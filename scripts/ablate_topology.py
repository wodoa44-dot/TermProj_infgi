"""Attribute fixed selected topology edits without reselecting any parameter.

This follow-up diagnostic is declared after the main regression. It cannot
change the frozen main results, deployment gates or selected profiles. Identical
profiles with/without HAWP isolate model evidence from gap-size selection.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from floorplan_backend.evaluate import load_ground_truth, sha256_file
from floorplan_backend.evaluate_topology import read, write, source_hashes, complete_aggregate
from floorplan_backend.structure_evidence import cached_evidence, canonical_sha
from floorplan_backend.structure_metrics import assess_masks
from floorplan_backend.topology_decoder import decode_topology

DIRECTORY = ROOT / "docs/structure_v2"


def main():
    output = DIRECTORY / "edit_ablation.json"
    protocol_path = DIRECTORY / "ablation_protocol.json"
    if output.exists() or output.with_suffix(".ndjson").exists() or protocol_path.exists():
        raise ValueError("Preserve existing ablation records")
    selection = read(DIRECTORY / "selection.json")
    if selection["sourceSha256"] != source_hashes():
        raise ValueError("Frozen sources changed")
    profile = selection["selected"]["ensemble_v2"]["profile"]
    bindings = {**source_hashes(), "scripts/ablate_topology.py": canonical_sha(__file__)}
    write(protocol_path, {"declaredAtUtc": datetime.now(timezone.utc).isoformat(),
          "selectionSha256": sha256_file(DIRECTORY / "selection.json"), "profile": profile,
          "arms": ["baseline", "matched_cubi", "matched_ensemble", "additions_only", "removals_only"],
          "scope": "Post-main-regression diagnosis on both unchanged fixed partitions. No profile search, source retuning, new promotion or unseen claim. Matched Cubi and ensemble use identical parameters. Additions/removals are output-edit ablations of the same ensemble."})
    manifest = read(DIRECTORY / "manifest.json")
    rows = []
    for sample in manifest["samples"]:
        path = ROOT / manifest["dataRoot"] / sample["image"]
        svg = ROOT / manifest["dataRoot"] / sample["annotation"]
        if sha256_file(path) != sample["image_sha256"] or sha256_file(svg) != sample["annotation_sha256"]:
            raise ValueError("Frozen input changed")
        evidence = cached_evidence(path, ROOT / ".cache/structure-evidence")
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        ensemble = decode_topology(evidence, image, **profile, ensemble=True)
        cubi = decode_topology(evidence, image, **profile, ensemble=False)
        before, after = evidence["room_mask"], ensemble["room_mask"]
        additions = before.copy()
        additions[(after == 2) & (before != 2)] = 2
        removals = before.copy()
        removed = (before == 2) & (after != 2)
        removals[removed] = after[removed]
        height, width = before.shape
        truth_rooms, truth_icons = load_ground_truth(svg, height, width)
        for method, mask in (("baseline", before), ("matched_cubi", cubi["room_mask"]),
                             ("matched_ensemble", after), ("additions_only", additions), ("removals_only", removals)):
            added, removed = (mask == 2) & (before != 2), (mask != 2) & (before == 2)
            truth = truth_rooms == 2
            row = {"id": sample["id"], "partition": sample["partition"], "method": method,
                   "profileId": method, "profile": profile, "decodeSeconds": 0.0,
                   "imageSha256": sample["image_sha256"], "annotationSha256": sample["annotation_sha256"],
                   "metrics": assess_masks(mask, evidence["icon_mask"], truth_rooms, truth_icons,
                                           evidence["metadata"]["workSize"], evidence),
                   "editAttribution": {"addedTrueWall": int((added & truth).sum()), "addedFalseWall": int((added & ~truth).sum()),
                                       "removedTrueWall": int((removed & truth).sum()), "removedFalseWall": int((removed & ~truth).sum())},
                   "graphCounts": {"addedWallPixels": int(added.sum()), "removedWallPixels": int(removed.sum())}}
            rows.append(row)
            with output.with_suffix(".ndjson").open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps({"ablation": sample["id"], "complete": len(rows) // 5}), flush=True)
    if bindings != {**source_hashes(), "scripts/ablate_topology.py": canonical_sha(__file__)}:
        raise ValueError("Ablation sources changed during measurement")
    write(output, {"generatedAtUtc": datetime.now(timezone.utc).isoformat(),
          "protocolSha256": sha256_file(protocol_path), "sourceSha256": bindings,
          "selectionSha256": sha256_file(DIRECTORY / "selection.json"), "profile": profile,
          "aggregate": {partition: complete_aggregate([row for row in rows if row["partition"] == partition])
                        for partition in ("development", "holdout")}, "rows": rows,
          "scope": "Controlled post-regression attribution only; zero timing placeholders are not decode benchmarks. Main selection, metrics and release gates are unchanged."})


if __name__ == "__main__":
    main()
