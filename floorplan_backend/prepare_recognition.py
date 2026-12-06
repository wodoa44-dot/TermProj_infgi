"""Freeze door/wall development data and acquire a genuinely new test subset.

Reuses only the previous official validation examples for development. Every
previously evaluated image and the original demo prefix are excluded from new
test acquisition. No score-based example selection or model inference occurs.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import zipfile

from .prepare_evaluation import VerifiedRangeReader, acquire_sample, choose_folders
from .download_assets import ROOT, sha256_file

PROJECT = ROOT.parent
PROTOCOL = {
    "max_side": 768, "bias_grid": [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0],
    "target_class_ids": {"rooms": 2, "icons": 2},
    "weights": "Unchanged official CubiCasa checkpoint",
    "minimum_development_gain": {"Wall": 0.002, "Door": 0.01},
    "minimum_precision": {"Wall": 0.80, "Door": 0.70},
    "maximum_precision_drop": {"Wall": 0.05, "Door": 0.08},
    "maximum_non_target_miou_drop": 0.01,
    "non_target_definition": "Classes excluding background/empty 0 and target 2; undefined IoUs excluded",
    "selection": "Maximize equal mean Wall/Door IoU among pairs satisfying all development conditions; ties prefer smaller total absolute bias",
    "deployment": "Promote only if both fresh-test target IoUs improve without violating the declared precision/non-target budgets; otherwise retain baseline and report limitations",
    "bootstrap": "1000 paired image resamples, same image indices for before and after; descriptive subset variability",
    "timing": "Full live baseline and refined calls compared serially on preselected development indices 0,9,19 after warmup; cache decode time is reported separately",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--archive-url", help="Explicit byte-preserving archive mirror; provenance records the actual URL")
    args = parser.parse_args()
    directory = PROJECT / "docs/recognition_improvement"
    directory.mkdir(parents=True, exist_ok=True)
    old_path = PROJECT / "docs/model_evaluation/manifest.json"
    old = json.loads(old_path.read_text(encoding="utf-8"))
    splits = json.loads((old_path.parent / "official_splits.json").read_text(encoding="utf-8"))["splits"]
    legacy = json.loads((ROOT / "provenance.json").read_text(encoding="utf-8"))
    excluded = sorted({s["official_folder"] for s in old["samples"]} |
                      {s["official_folder"] for s in legacy["dataset"]["samples"]})
    excluded_hashes = sorted({s["image_sha256"] for s in old["samples"]} |
        {s["files"][0]["sha256"] for s in legacy["dataset"]["samples"]})
    selected = choose_folders(splits["test"]["folders"], 20, 2040, excluded)
    pending = [{"id": f"newtest_{i:02d}", "partition": "holdout", "split": "test",
                "official_folder": folder, "category": folder.split("/")[0], "files": []}
               for i, folder in enumerate(selected, 1)]
    dataset = dict(old["dataset"])
    development = [s for s in old["samples"] if s["partition"] == "development"]
    selection = {"seed": 2040, "count_per_partition": 20,
          "method": "Same 20 official validation examples; fresh equal-category test selection independent of scores",
          "excluded_previous_folders": excluded, "excluded_previous_image_hashes": excluded_hashes,
          "previous_manifest_sha256": sha256_file(old_path),
          "official_split_file": "../model_evaluation/official_splits.json",
          "limitation": "Small category-balanced subsets; previously used test examples are excluded, but no population guarantee is claimed"}
    def freeze(path, payload):
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != payload:
                raise ValueError(f"Frozen protocol differs: {path.name}")
        else:
            path.write_text(json.dumps(payload, indent=2)+"\n",encoding="utf-8",newline="\n")
    freeze(directory/"protocol.json", PROTOCOL)
    freeze(directory/"test_plan.json", {"seed":2040,"selection":selection,"samples":pending})
    development_manifest = {"schemaVersion":1,"dataset":dataset,"selection":selection,"samples":development}
    freeze(directory/"development_manifest.json", development_manifest)
    if args.plan_only:
        print("Frozen development20 and fresh20 test plan before inference; no data download",flush=True)
        return
    actual_url = args.archive_url or dataset["archive_url"]
    reader = VerifiedRangeReader(actual_url, dataset["archive_size_bytes"])
    with zipfile.ZipFile(reader) as archive:
        names = archive.namelist()
    data_root = ROOT / "data/evaluation"
    with ThreadPoolExecutor(max_workers=3) as workers:
        records = [record for record, _ in workers.map(lambda record: acquire_sample(record, names, reader.url, reader.size, data_root), pending)]
    if any(r["image_sha256"] in excluded_hashes for r in records):
        raise ValueError("An acquired test image duplicates previously evaluated image bytes")
    dataset["actual_acquisition_url"] = actual_url
    manifest = {"schemaVersion": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset, "selection": {**selection,"testPlanSha256":sha256_file(directory/"test_plan.json")},
        "samples": development + records}
    path = directory / "manifest.json"
    if path.exists():
        original = json.loads(path.read_text(encoding="utf-8"))
        identity = lambda m: [(s["id"], s["image_sha256"], s["annotation_sha256"]) for s in m["samples"]]
        if identity(original) != identity(manifest):
            raise ValueError("Existing recognition manifest differs; refuse overwrite")
    else:
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    protocol_path = directory / "protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text()) != PROTOCOL:
            raise ValueError("Existing protocol differs; refuse overwrite")
    else:
        protocol_path.write_text(json.dumps(PROTOCOL, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("Frozen 20 development and 20 new test images; previous image hashes excluded", flush=True)


if __name__ == "__main__":
    main()
