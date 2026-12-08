"""Acquire native scans and SVG labels with pinned identities and checked bytes.

HF supplies original PNGs; official Zenodo ZIP members supply SVGs. Every HF
image is checked against the official archive's CRC and uncompressed size.
Publisher mirror splits and YOLO labels are deliberately not used.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path
import random
import time
import zipfile
import zlib

import httpx
import numpy as np
from PIL import Image

from ..gate_learning.data import ROOT, WORK, read, write, sha, prior_ids

STUDY = ROOT / "docs/adaptation_v2"
DATA = WORK / "data/adaptation_v2"
REVISION = "ecb65e025d2aa2691c81aa4cd31364b422bce74b"
REPOSITORY = "v1nz/cubicasa5k-yolo"
ARCHIVE_URL = "https://zenodo.org/api/records/2613548/files/cubicasa5k.zip/content"
ARCHIVE_SIZE = 5469495706


class VerifiedRangeReader(io.RawIOBase):
    """Seekable, bounded reads; reject ignored or mismatched HTTP ranges."""
    def __init__(self, client, url=ARCHIVE_URL, size=ARCHIVE_SIZE):
        self.client, self.url, self.size, self.position = client, url, size, 0
        self.transferred = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        if position < 0:
            raise ValueError("Negative archive position")
        self.position = position
        return position

    def read(self, count=-1):
        count = self.size - self.position if count < 0 else min(count, self.size - self.position)
        if count <= 0:
            return b""
        if count > 40 * 1024 * 1024:
            raise ValueError("Refusing an oversized range")
        start, end = self.position, self.position + count - 1
        for attempt in range(4):
            try:
                with self.client.stream("GET", self.url, headers={"Range": f"bytes={start}-{end}"}) as response:
                    expected = f"bytes {start}-{end}/{self.size}"
                    if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError(f"Archive range mismatch: {response.status_code}, {response.headers.get('Content-Range')}")
                    payload = b"".join(response.iter_bytes())
                if len(payload) != count:
                    raise ValueError("Truncated archive range")
                self.position += count
                self.transferred += count
                return payload
            except (httpx.HTTPError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(1 + attempt)


def source_plan():
    """Freeze IDs before reading SVG labels or running an adapted model."""
    destination = STUDY / "selection_plan.json"
    if destination.exists():
        return read(destination)
    old = read(ROOT / "docs/gate_learning/manifest.json")
    metadata = read(WORK / "data/adaptation_sources/hf_yolo_full.json")
    paths = {row["rfilename"] for row in metadata["siblings"]}
    image_paths = {}
    for path in sorted(paths):
        if path.startswith("images/") and path.endswith(".png"):
            number = Path(path).stem
            if number in image_paths:
                raise ValueError("Duplicate numeric identity in mirror")
            image_paths[number] = path
    selected = []
    for row in old["samples"]:
        if row["partition"] in ("train", "validation"):
            selected.append({key: row[key] for key in ("id", "partition", "officialSplit", "official_folder")})
    excluded = prior_ids() | {s["official_folder"].split("/")[-1] for s in old["samples"]} | {"20107", "4884", "8002"}
    folders = read(ROOT / "docs/model_evaluation/official_splits.json")["splits"]["test"]["folders"]
    candidates = sorted(folder.strip("/") for folder in folders
                        if folder.strip("/").split("/")[-1] not in excluded
                        and folder.strip("/").split("/")[-1] in image_paths)
    random.Random(2040).shuffle(candidates)
    if len(candidates) < 20:
        raise ValueError("Insufficient untouched official test identities")
    for folder in candidates[:20]:
        selected.append({"id": "test-" + folder.split("/")[-1], "partition": "test",
                         "officialSplit": "test", "official_folder": folder})
    for row in selected:
        number = row["official_folder"].split("/")[-1]
        row["mirrorPath"] = image_paths.get(number)
    result = {"schemaVersion": 1, "seed": 2040,
              "selectionRule": "Same 64 train and 16 validation identities as v1; new 20 official test identities, excluding all recorded prior plans. Mirror splits ignored.",
              "v1ManifestSha256": sha(ROOT / "docs/gate_learning/manifest.json"),
              "excludedTestNumericIds": sorted(excluded),
              "mirror": {"repository": REPOSITORY, "revision": REVISION},
              "officialArchive": {"url": ARCHIVE_URL, "bytes": ARCHIVE_SIZE,
                                  "license": "CC BY-NC-SA 4.0", "record": "https://zenodo.org/records/2613548"},
              "samples": selected}
    write(destination, result)
    return result


def member_for(archive, folder, filename):
    suffix = "/" + folder.strip("/") + "/" + filename
    matches = [info for info in archive.infolist() if ("/" + info.filename).endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"Expected one official member for {folder}/{filename}, found {len(matches)}")
    return matches[0]


def verify_member(payload, info):
    if len(payload) != info.file_size or zlib.crc32(payload) != info.CRC:
        raise ValueError("Mirror bytes do not match the official ZIP member CRC and size")
    return {"officialMember": info.filename, "bytes": info.file_size,
            "zipCRC32": f"{info.CRC:08x}", "sha256": hashlib.sha256(payload).hexdigest()}


def parse_labels(svg, image_size):
    """Use the preserved official semantic parser, not converted wall ribbons."""
    import sys
    from ..inference import VENDOR_ROOT
    if str(VENDOR_ROOT) not in sys.path:
        sys.path.insert(0, str(VENDOR_ROOT))
    from floortrans.loaders.house import House
    width, height = image_size
    house = House(str(svg), height, width)
    labels = house.get_segmentation_tensor().astype(np.uint8)
    points = [(int(channel), float(x), float(y)) for channel, coordinates in house.get_heatmap_dict().items()
              if int(channel) < 13 for x, y in coordinates if 0 <= x < width and 0 <= y < height]
    return labels, points


def prepare():
    plan = source_plan()
    destination = STUDY / "manifest.json"
    if destination.exists():
        manifest = read(destination)
        for row in manifest["samples"]:
            for field, digest in (("image", "imageSha256"), ("svg", "svgSha256"), ("labels", "labelsSha256")):
                if sha(WORK / row[field]) != row[digest]:
                    raise ValueError("Prepared source changed: " + row["id"])
        return manifest
    DATA.mkdir(parents=True, exist_ok=True)
    completed = []
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        reader = VerifiedRangeReader(client)
        with zipfile.ZipFile(reader) as archive:
            for index, selected in enumerate(plan["samples"]):
                row = dict(selected)
                folder = DATA / row["id"]
                folder.mkdir(exist_ok=True)
                image_info = member_for(archive, row["official_folder"], "F1_scaled.png")
                svg_info = member_for(archive, row["official_folder"], "model.svg")
                image_path, svg_path = folder / "scan.png", folder / "model.svg"
                source_record = folder / "image_source.json"
                if not image_path.exists():
                    source = {"source": "Official ZIP range"}
                    if row["mirrorPath"]:
                        url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{row['mirrorPath']}"
                        response = client.get(url)
                        response.raise_for_status()
                        payload = response.content
                        if len(payload) == image_info.file_size and zlib.crc32(payload) == image_info.CRC:
                            source = {"source": "HF pinned mirror"}
                        else:
                            source["rejectedMirror"] = {"reason": "Official size/CRC mismatch",
                                "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}
                            payload = archive.read(image_info)
                    else:
                        payload = archive.read(image_info)
                    verify_member(payload, image_info)
                    image_path.write_bytes(payload)
                    write(source_record, source)
                source = read(source_record) if source_record.exists() else {"source": "HF pinned mirror"}
                image_verification = verify_member(image_path.read_bytes(), image_info)
                if not svg_path.exists():
                    svg_path.write_bytes(archive.read(svg_info))
                svg_verification = verify_member(svg_path.read_bytes(), svg_info)
                with Image.open(image_path) as image:
                    image.verify()
                with Image.open(image_path) as image:
                    row["imageSize"] = list(image.size)
                labels, points = parse_labels(svg_path, row["imageSize"])
                labels_path = folder / "labels.npz"
                np.savez_compressed(labels_path, rooms=labels[0], icons=labels[1], points=np.asarray(points, np.float32).reshape(-1, 3))
                row.update(image=str(image_path.relative_to(WORK)), imageSha256=sha(image_path),
                           svg=str(svg_path.relative_to(WORK)), svgSha256=sha(svg_path),
                           labels=str(labels_path.relative_to(WORK)), labelsSha256=sha(labels_path),
                           imageVerification=image_verification, svgVerification=svg_verification,
                           imageSource=source["source"], rejectedMirror=source.get("rejectedMirror"))
                completed.append(row)
                write(DATA / "progress.json", {"completed": completed})
                print(json.dumps({"index": index + 1, "total": len(plan["samples"]), "id": row["id"],
                                  "size": row["imageSize"], "wallPixels": int((labels[0] == 2).sum()),
                                  "junctions": len(points), "rangeBytes": reader.transferred}), flush=True)
        manifest = {**plan, "selectionPlanSha256": sha(STUDY / "selection_plan.json"), "samples": completed,
                    "groundTruth": "Original SVG Wall class 2, Railing class 8, native 13 typed junctions; official preserved House parser. No YOLO or SKv4 labels.",
                    "verification": "Official ZIP central directory sizes/CRC plus SHA256 of extracted members; complete 5.47GB archive checksum NOT independently computed.",
                    "rangeBytesTransferred": reader.transferred}
    write(destination, manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    result = source_plan() if args.plan_only else prepare()
    print(json.dumps({"samples": len(result["samples"]), "planSha256": sha(STUDY / "selection_plan.json")}), flush=True)
