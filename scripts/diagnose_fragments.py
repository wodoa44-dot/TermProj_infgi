"""Diagnose short true wall strokes lost by v2, using development only."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from floorplan_backend.evaluate import load_ground_truth, sha256_file
from floorplan_backend.evaluate_topology import source_hashes as old_sources
from floorplan_backend.structure_evidence import cached_evidence, canonical_sha
from floorplan_backend.topology_decoder import topology_graph
from floorplan_backend.structure_metrics import common_skeleton
from floorplan_backend.fragment_features import fragment_context

DIRECTORY = ROOT / "docs/fragment_improvement"


def main():
    output = DIRECTORY / "diagnosis.json"
    if output.exists():
        raise ValueError("Preserve existing diagnostic evidence")
    manifest_path = ROOT / "docs/structure_v2/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    bindings = {**old_sources(), **{name: canonical_sha(ROOT / name) for name in
        ("floorplan_backend/fragment_features.py", "scripts/diagnose_fragments.py")}}
    rows, crops = [], []
    for sample in (item for item in manifest["samples"] if item["partition"] == "development"):
        path, svg = [ROOT / manifest["dataRoot"] / sample[key] for key in ("image", "annotation")]
        if sha256_file(path) != sample["image_sha256"] or sha256_file(svg) != sample["annotation_sha256"]:
            raise ValueError("Frozen input changed")
        evidence = cached_evidence(path, ROOT / ".cache/structure-evidence")
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        graph = topology_graph(evidence, ensemble=True)
        context = fragment_context(evidence, image, graph)
        wall = context["wall"]
        height, width = evidence["room_mask"].shape
        truth_rooms, _ = load_ground_truth(svg, height, width)
        truth_work = cv2.resize(np.isin(truth_rooms, (2, 8)).astype(np.uint8),
                                (wall.shape[1], wall.shape[0]), interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
        skeleton = common_skeleton(wall)["skeleton"]
        truth_distance = ndimage.distance_transform_edt(~common_skeleton(truth_work)["skeleton"])
        tolerance = 0.01 * np.hypot(*wall.shape)
        photo = image.resize((wall.shape[1], wall.shape[0]))
        for fragment in context["candidates"]:
            region = context["labels"] == fragment["label"]
            native = cv2.resize(region.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
            native &= evidence["room_mask"] == 2
            row = {"id": sample["id"], "imageSha256": sample["image_sha256"], **fragment,
                   "removedTrueWallPixels": int((native & (truth_rooms == 2)).sum()),
                   "removedFalseWallPixels": int((native & (truth_rooms != 2)).sum()),
                   "lostCenterlinePixels": int((skeleton & region).sum()),
                   "lostNearTruthCenterlinePixels": int((skeleton & region & (truth_distance <= tolerance)).sum())}
            rows.append(row)
            if row["lostCenterlinePixels"]:
                x, y = np.rint(fragment["center"]).astype(int)
                crop = photo.crop((x - 24, y - 24, x + 25, y + 25)).resize((196, 196))
                drawing = ImageDraw.Draw(crop)
                x0, y0, x1, y1 = fragment["bounds"]
                drawing.rectangle(((x0 - x + 24) * 4, (y0 - y + 24) * 4,
                                   (x1 - x + 24) * 4, (y1 - y + 24) * 4), outline="red", width=2)
                crops.append((row, crop))
        print(json.dumps({"diagnosed": sample["id"], "candidates": len(context["candidates"])}), flush=True)
    groups = {"nearTruth": [row for row in rows if row["lostNearTruthCenterlinePixels"]],
              "farFromTruth": [row for row in rows if not row["lostNearTruthCenterlinePixels"]]}
    features = ("workPixels", "axisSpan", "elongation", "inkSupport", "hawpScore", "typedPeak",
                "nearestWallDistance", "bridgeAlignment", "bridgeInkSupport")
    summary = {name: {"components": len(values),
                     "removedTrueWallPixels": sum(row["removedTrueWallPixels"] for row in values),
                     "removedFalseWallPixels": sum(row["removedFalseWallPixels"] for row in values),
                     "lostCenterlinePixels": sum(row["lostCenterlinePixels"] for row in values),
                     "featureMedians": {key: float(np.median([row[key] for row in values if row[key] is not None])) if values else None for key in features}}
               for name, values in groups.items()}
    result = {"generatedAtUtc": datetime.now(timezone.utc).isoformat(), "partition": "development",
              "manifestSha256": sha256_file(manifest_path), "sourceSha256": bindings,
              "summary": summary, "rows": rows,
              "scope": "SVG and truth-centerline distance label diagnostic outcomes only. No annotation enters production fragment features. Near-truth is tolerance coverage, not a claim that every predicted pixel is a true wall."}
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
    # Display both meaningful losses and noise, with real source pixels.
    selected = sorted(crops, key=lambda item: item[0]["lostNearTruthCenterlinePixels"], reverse=True)[:12]
    selected += [item for item in crops if not item[0]["lostNearTruthCenterlinePixels"]][:4]
    sheet = Image.new("RGB", (4 * 236, 4 * 250), "white")
    for index, (record, crop) in enumerate(selected):
        x, y = index % 4 * 236, index // 4 * 250
        sheet.paste(crop, (x, y))
        ImageDraw.Draw(sheet).text((x, y + 199), f"{record['id']} / {record['label']}\nnear GT {record['lostNearTruthCenterlinePixels']}/{record['lostCenterlinePixels']}\nink {record['inkSupport']:.2f} wall dist {record['nearestWallDistance']:.1f}", fill="black")
    sheet.save(ROOT / ".cache/fragment-diagnosis.png")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
