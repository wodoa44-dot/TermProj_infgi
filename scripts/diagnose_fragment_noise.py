"""Development-only audit of unsupported islands above the old area cutoff."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from floorplan_backend.evaluate import load_ground_truth, sha256_file
from floorplan_backend.evaluate_fragments import source_hashes
from floorplan_backend.evaluate_topology import read, write
from floorplan_backend.structure_evidence import cached_evidence, canonical_sha
from floorplan_backend.fragment_decoder import prepare_fragments
from floorplan_backend.fragment_noise import noise_candidates, noise_reasons

DIRECTORY = ROOT / "docs/centerline_improvement"


def main():
    output = DIRECTORY / "diagnosis.json"
    if output.exists():
        raise ValueError("Preserve the existing diagnostic")
    manifest = read(ROOT / "docs/structure_v2/manifest.json")
    rows = []
    bindings = {**source_hashes(), **{name: canonical_sha(ROOT / name) for name in
        ("floorplan_backend/fragment_noise.py", "scripts/diagnose_fragment_noise.py")}}
    for sample in (item for item in manifest["samples"] if item["partition"] == "development"):
        path, svg = [ROOT / manifest["dataRoot"] / sample[key] for key in ("image", "annotation")]
        if sha256_file(path) != sample["image_sha256"] or sha256_file(svg) != sample["annotation_sha256"]:
            raise ValueError("Frozen input changed")
        evidence = cached_evidence(path, ROOT / ".cache/structure-evidence")
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        prepared = prepare_fragments(evidence, image)
        height, width = evidence["room_mask"].shape
        truth, _ = load_ground_truth(svg, height, width)
        for fragment in noise_candidates(evidence, image, prepared):
            region = prepared["labels"] == fragment["label"]
            native = cv2.resize(region.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
            native &= evidence["room_mask"] == 2
            rows.append({"id": sample["id"], **fragment,
                         "trueWallPixels": int((native & (truth == 2)).sum()),
                         "falseWallPixels": int((native & (truth != 2)).sum()),
                         "blankReasons": noise_reasons(fragment, maximum_area=128, rule="blank"),
                         "compactReasons": noise_reasons(fragment, maximum_area=128, rule="compact")})
        print(json.dumps({"diagnosed": sample["id"]}), flush=True)
    summary = {rule: {"components": sum(bool(row[rule + "Reasons"]) for row in rows),
                      "trueWallPixels": sum(row["trueWallPixels"] for row in rows if row[rule + "Reasons"]),
                      "falseWallPixels": sum(row["falseWallPixels"] for row in rows if row[rule + "Reasons"])}
               for rule in ("blank", "compact")}
    write(output, {"generatedAtUtc": datetime.now(timezone.utc).isoformat(), "partition": "development",
          "sourceSha256": bindings, "rows": rows, "summary": summary,
          "failedFirstDevelopmentSha256": sha256_file(ROOT / "docs/fragment_improvement/development.json"),
          "scope": "Development-only attribution. No regression inspected, no neural retraining or metric change. Truth labels diagnostic removals only, never production decisions."})
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
