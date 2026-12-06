"""Acquire a fixed development/holdout subset from the official CubiCasa archive.

Selection uses official split membership and quality-folder labels, never model
scores. Range extraction avoids an implicit 5.47 GB download. Original demo
files and their provenance are not changed. This is developer setup only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import random
import time
import threading
import urllib.error
import urllib.request
import zipfile
import zlib

from .download_assets import DATASET_METADATA, COMMIT, ROOT, RemoteZipReader, fetch_small, sha256_file

PROJECT = ROOT.parent
WORKER = threading.local()
SETTING_SELECTION_RULE = {
    "baseline_max_side": 768, "candidate_max_side": 1024,
    "objective": "Equal mean of pooled non-background room mIoU and icon mIoU",
    "minimum_combined_gain": 0.01, "maximum_wall_or_door_iou_drop": 0.01,
    "maximum_median_inference_time_ratio": 2.0,
    "fallback": "Retain 768 unless every condition passes on development only; no holdout-based setting changes",
}


class VerifiedRangeReader(RemoteZipReader):
    """Check response offsets as well as ZIP CRCs, with bounded HTTP retries."""

    def read(self, size=-1):
        size = self.size - self.position if size is None or size < 0 else size
        size = min(size, self.size - self.position)
        if size <= 0:
            return b""
        if size > 40_000_000:
            raise RuntimeError("Refusing an implicit full-archive download")
        start, end = self.position, self.position + size - 1
        for attempt in range(4):
            try:
                request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{self.size}":
                        raise RuntimeError("Dataset host did not return the requested byte range")
                    payload = response.read(size + 1)
                if len(payload) != size:
                    raise RuntimeError("Incomplete or oversized range response")
                self.position += size
                self.transferred_bytes += size
                return payload
            except (urllib.error.URLError, TimeoutError) as error:
                if attempt == 3:
                    raise
                print(f"Retrying dataset range after {type(error).__name__}", flush=True)
                time.sleep(2 ** attempt)


def choose_folders(folders, count, seed, excluded=()):
    """Deterministic equal-allocation round robin across quality folders."""
    groups = defaultdict(list)
    for folder in sorted(set(folders) - set(excluded)):
        groups[folder.split("/")[0]].append(folder)
    if sum(map(len, groups.values())) < count:
        raise ValueError("Not enough eligible examples in the official split")
    rng = random.Random(seed)
    for category in sorted(groups):
        rng.shuffle(groups[category])
    selected = []
    while len(selected) < count:
        for category in sorted(groups):
            if groups[category] and len(selected) < count:
                selected.append(groups[category].pop())
    return selected


def acquire_sample(record, names, url, size, data_root):
    """Use one independent ZIP reader per worker, preserving ordered records."""
    if not hasattr(WORKER, "archive"):
        WORKER.reader = VerifiedRangeReader(url, size)
        WORKER.archive = zipfile.ZipFile(WORKER.reader)
    archive = WORKER.archive
    before = WORKER.reader.transferred_bytes
    folder = record["official_folder"]
    for basename, key in (("F1_scaled.png", "image"), ("model.svg", "annotation")):
        matches = [n for n in names if n.endswith(f"/{folder}/{basename}")]
        if len(matches) != 1:
            raise RuntimeError(f"Expected exactly one official member: {folder}/{basename}")
        member = matches[0]
        relative = Path(record["partition"]) / record["id"] / basename
        target = data_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        info = archive.getinfo(member)
        cached = target.read_bytes() if target.exists() else b""
        if len(cached) != info.file_size or zlib.crc32(cached) != info.CRC:
            temporary = target.with_suffix(target.suffix + ".part")
            temporary.write_bytes(archive.read(member))
            temporary.replace(target)
        record[key] = relative.as_posix()
        record[key + "_sha256"] = sha256_file(target)
        record["files"].append({"path": relative.as_posix(), "archive_member": member,
                               "size_bytes": target.stat().st_size, "crc32": info.CRC})
    print(f"Acquired {record['id']}: {record['split']}/{folder}", flush=True)
    return record, WORKER.reader.transferred_bytes - before


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=20, help="Images per partition")
    parser.add_argument("--seed", type=int, default=2039)
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 5))
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/evaluation")
    parser.add_argument("--manifest", type=Path, default=PROJECT / "docs/model_evaluation/manifest.json")
    args = parser.parse_args()
    if not 1 <= args.count <= 100:
        parser.error("--count must be between 1 and 100")
    metadata = json.loads(fetch_small(DATASET_METADATA))
    archive_record = next(f for f in metadata["files"] if f["key"] == "cubicasa5k.zip")
    reader = VerifiedRangeReader(archive_record["links"]["self"], archive_record["size"])
    legacy = json.loads((ROOT / "provenance.json").read_text(encoding="utf-8"))
    excluded = [r["official_folder"] for r in legacy["dataset"]["samples"]]
    manifest = {"schemaVersion": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {"name": "CubiCasa5K", "record": DATASET_METADATA,
                    "archive_url": reader.url, "archive_size_bytes": reader.size,
                    "archive_checksum": archive_record.get("checksum"),
                    "license": metadata["metadata"].get("license"), "upstream_commit": COMMIT},
        "selection": {"seed": args.seed, "count_per_partition": args.count,
            "setting_selection_rule": SETTING_SELECTION_RULE,
            "method": "Seeded equal-allocation round robin across official quality folders; no model-score selection",
            "excluded_legacy_test_folders": excluded,
            "protocol": "Select and freeze before inference. Compare settings on development only; evaluate holdout only after setting selection.",
            "limitation": "Small category-balanced convenience subsets, not the official full benchmark or a random sample of all floorplans."},
        "samples": []}
    args.data_root.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(reader) as archive:
        names = archive.namelist()
        splits = {}
        for split in ("train", "val", "test"):
            split_name = next(n for n in names if n.endswith(f"/{split}.txt") or n == f"{split}.txt")
            payload = archive.read(split_name)
            entries = [line.strip().strip("/") for line in payload.decode("utf-8").splitlines() if line.strip()]
            splits[split] = {"archive_member": split_name, "sha256": hashlib.sha256(payload).hexdigest(),
                             "count": len(entries), "folders": entries,
                             "categories": dict(Counter(f.split("/")[0] for f in entries))}
        # Verify every official split before claiming an untouched test subset.
        if any(set(splits[a]["folders"]) & set(splits[b]["folders"]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
            raise RuntimeError("Official split overlap detected")
        split_path = args.manifest.parent / "official_splits.json"
        split_path.write_text(json.dumps({"dataset": DATASET_METADATA, "splits": splits}, indent=2) + "\n", encoding="utf-8", newline="\n")
        manifest["official_split_file"] = "official_splits.json"
        print(json.dumps({s: {"count": r["count"], "categories": r["categories"]} for s, r in splits.items()}), flush=True)
        pending = []
        for partition, split in (("development", "val"), ("holdout", "test")):
            selected = choose_folders(splits[split]["folders"], args.count, args.seed, excluded if split == "test" else ())
            for index, folder in enumerate(selected, 1):
                sample_id = f"{'dev' if split == 'val' else 'test'}_{index:02d}"
                record = {"id": sample_id, "partition": partition, "split": split, "official_folder": folder,
                          "category": folder.split("/")[0], "files": []}
                pending.append(record)
        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            acquired = list(workers.map(lambda record: acquire_sample(record, names, reader.url, reader.size, args.data_root), pending))
        manifest["samples"] = [record for record, _ in acquired]
        reader.transferred_bytes += sum(count for _, count in acquired)
    manifest["dataset"]["download_method"] = "Verified HTTP byte ranges; per-file ZIP CRC32 and SHA256; no full archive download"
    # Refuse accidental replacement of a different protocol's frozen manifest.
    if args.manifest.exists():
        old = json.loads(args.manifest.read_text(encoding="utf-8"))
        signature = lambda m: [(s["id"], s["partition"], s["official_folder"], s["image_sha256"], s["annotation_sha256"]) for s in m["samples"]]
        if signature(old) != signature(manifest):
            raise RuntimeError("Existing frozen manifest differs; choose a new output path")
        print("Existing frozen manifest matches; retained unchanged", flush=True)
    else:
        args.manifest.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Frozen {len(manifest['samples'])} samples with verified per-file checksums", flush=True)


if __name__ == "__main__":
    main()
