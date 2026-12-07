"""Prepare a disjoint pilot cohort from a pinned, public HF-derived dataset.

SKv4 contains corrected wall-first labels and resized scans, not the original
CubiCasa SVGs. Every result must retain that distinction. The original project
evaluation plans are excluded by identity before training or model evaluation.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random
import re
import tarfile

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT.parent
STUDY = ROOT / "docs/gate_learning"
COHORT = WORK / "data/gate_cohort"
RAW = WORK / "data/hf_skv4"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path).resolve()
    if not path.is_relative_to(WORK.resolve()):
        raise ValueError("Experiment outputs must stay below the isolated workspace")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def prior_ids():
    found = set()
    def walk(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in ("official_folder", "officialFolder") and isinstance(item, str):
                    found.add(item.rstrip("/").split("/")[-1])
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
    for folder in (ROOT / "docs", ROOT / "dist/data"):
        for path in folder.rglob("*.json"):
            if STUDY in path.parents or path.name == "official_splits.json":
                continue
            walk(read(path))
    walk(read(ROOT / "floorplan_backend/provenance.json"))
    return found


def prepare():
    destination = STUDY / "manifest.json"
    if destination.exists():
        manifest = read(destination)
        for sample in manifest["samples"]:
            assert sha(WORK / sample["image"]) == sample["imageSha256"]
            assert sha(WORK / sample["annotation"]) == sample["annotationSha256"]
        return manifest
    official = read(ROOT / "docs/model_evaluation/official_splits.json")["splits"]
    excluded = prior_ids() | {"20107", "4884", "8002"}
    counts = {"train": 64, "validation": 16, "test": 20}
    chosen, selected_rows = [], {}
    for index, (partition, count) in enumerate(counts.items()):
        split = "val" if partition == "validation" else partition
        mapping = {folder.strip("/").split("/")[-1]: folder.strip("/") for folder in official[split]["folders"]}
        rows = [json.loads(line) for line in (RAW / (split + ".jsonl")).read_text().splitlines() if line]
        candidates = []
        for row in rows:
            number = row["id"].split("/")[-1]
            if not number.isdigit() or number in excluded:
                continue
            if number not in mapping:
                raise ValueError("HF plan does not belong to its official split: " + row["id"])
            candidates.append(row)
        candidates.sort(key=lambda row: row["id"])
        random.Random(2039 + index).shuffle(candidates)
        if len(candidates) < count:
            raise ValueError("Not enough disjoint examples")
        for row in candidates[:count]:
            number = row["id"].split("/")[-1]
            identifier = partition + "-" + number
            sample = {"id": identifier, "sourceId": row["id"], "partition": partition,
                      "officialSplit": split, "official_folder": mapping[number],
                      "image": "data/gate_cohort/" + identifier + "/scan.png",
                      "annotation": "data/gate_cohort/" + identifier + "/walls.json",
                      "frame": row["frame"]}
            chosen.append(sample)
            selected_rows[identifier] = row
    plan = {"schemaVersion": 1, "seed": 2039, "counts": counts,
            "excludedPreviouslyUsedNumericIds": sorted(excluded),
            "dataset": read(RAW / "repository.json"),
            "selection": [{key: value for key, value in row.items() if key not in ("gt",)} for row in chosen]}
    # Freeze identities before rasterizing a target or evaluating any model.
    write(STUDY / "selection_plan.json", plan)
    with tarfile.open(RAW / "images.tar") as archive:
        seen_hashes = set()
        for sample in chosen:
            row = selected_rows[sample["id"]]
            member = archive.getmember(row["image"])
            if not member.isfile():
                raise ValueError("Expected a raster file in the source archive")
            payload = archive.extractfile(member).read()
            digest = hashlib.sha256(payload).hexdigest()
            if digest in seen_hashes:
                raise ValueError("Duplicate image bytes across the fixed cohort")
            seen_hashes.add(digest)
            target = WORK / sample["image"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            with Image.open(target) as image:
                image.verify()
            with Image.open(target) as image:
                sample["imageSize"] = list(image.size)
            write(WORK / sample["annotation"], row)
            sample.update(imageSha256=digest, annotationSha256=sha(WORK / sample["annotation"]))
    manifest = {**plan, "samples": chosen, "sourceFileSha256": {name: sha(RAW / name) for name in
                ("README.md", "train.jsonl", "val.jsonl", "test.jsonl", "images.tar")},
                "groundTruth": "SKv4 corrected wall ribbons rasterized with projected opening gaps; typed junctions derived from wall-graph ports. Not original SVG labels.",
                "limitations": "64/16/20 pilot; selected from converter-accepted plans. Source annotations include ink/spur pruning. Images have fixed width with varying height in inspected files despite the card's longer-edge wording. Old 40-image metrics are not directly comparable."}
    write(destination, manifest)
    print(json.dumps({"counts": counts, "manifestSha256": sha(destination), "excludedPriorIdentities": len(excluded)}), flush=True)
    return manifest


PORTS = [((2,), (3,), (0,), (1,)),
         ((0, 3), (0, 1), (1, 2), (2, 3)),
         ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)),
         ((0, 1, 2, 3),)]
PORT_CHANNEL = {tuple(sorted(directions)): kind * 4 + orientation
                for kind, options in enumerate(PORTS) for orientation, directions in enumerate(options)}


def geometry_targets(row, image_size):
    """Rasterize published graph geometry without reading a prediction."""
    width, height = image_size
    scale = max(width, height) / float(row["frame"])
    walls = np.zeros((height, width), np.uint8)
    icons = np.zeros_like(walls)
    centerlines = np.zeros_like(walls)
    ports, node_coordinates = defaultdict(set), {}
    for wall in row["gt"]["walls"]:
        start, end = [np.asarray(wall[key], dtype=float) * scale for key in ("start", "end")]
        if not np.isfinite([*start, *end, wall["thickness"]]).all():
            raise ValueError("Nonfinite annotation")
        thickness = max(1, round(float(wall["thickness"]) * scale))
        a, b = [tuple(np.rint(point).astype(int)) for point in (start, end)]
        cv2.line(walls, a, b, 1, thickness, cv2.LINE_8)
        cv2.line(centerlines, a, b, 1, 1, cv2.LINE_8)
        vector = end - start
        norm = float(np.linalg.norm(vector))
        if norm < 1e-6:
            continue
        unit = vector / norm
        for point, direction in ((start, vector), (end, -vector)):
            key = tuple(np.rint(point * 2).astype(int))
            # Native orientation ports: up, right, down, left.
            port = (1 if direction[0] > 0 else 3) if abs(direction[0]) >= abs(direction[1]) else (2 if direction[1] > 0 else 0)
            ports[key].add(port)
            node_coordinates[key] = point
        for opening in wall.get("openings", []):
            center = np.asarray(opening["center"], dtype=float) * scale
            half = float(opening["width"]) * scale / 2
            first, last = center - half * unit, center + half * unit
            aa, bb = [tuple(np.rint(point).astype(int)) for point in (first, last)]
            icon = 2 if opening["type"].lower().startswith("door") else 1
            cv2.line(icons, aa, bb, icon, max(1, thickness), cv2.LINE_8)
    # Occupied-wall supervision removes the published physical openings.
    walls[icons > 0] = 0
    centerlines[icons > 0] = 0
    junctions = []
    for key, directions in ports.items():
        channel = PORT_CHANNEL.get(tuple(sorted(directions)))
        if channel is not None:
            point = node_coordinates[key]
            if 0 <= point[0] < width and 0 <= point[1] < height:
                junctions.append((channel, float(point[0]), float(point[1])))
    return walls, icons, centerlines, junctions


def gaussian_points(points, size, original_size, channels=13, sigma=1.5):
    height, width = size
    original_width, original_height = original_size
    output = np.zeros((channels, height, width), np.float32)
    radius = int(math.ceil(3 * sigma))
    for channel, x, y in points:
        channel = channel if channels == 13 else 0
        cx = int(round(x * width / original_width))
        cy = int(round(y * height / original_height))
        if not (0 <= cx < width and 0 <= cy < height):
            continue
        x0, x1 = max(0, cx - radius), min(width, cx + radius + 1)
        y0, y1 = max(0, cy - radius), min(height, cy + radius + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        patch = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
        output[channel, y0:y1, x0:x1] = np.maximum(output[channel, y0:y1, x0:x1], patch)
    return output


if __name__ == "__main__":
    prepare()
