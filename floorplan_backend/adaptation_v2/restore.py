"""Restore exact files of the committed native cohort on a clean checkout.

The public manifest/protocol are immutable. Downloaded data, labels, feature
caches and full training checkpoints stay in the isolated parent workspace.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import zipfile

import httpx
import numpy as np

from ..gate_learning.data import WORK, read, sha
from .source_data import STUDY, VerifiedRangeReader, parse_labels, REPOSITORY, REVISION


def checked_write(path, payload, expected):
    digest = hashlib.sha256(payload).hexdigest()
    if digest != expected:
        raise ValueError("Source SHA256 differs from committed manifest: " + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and sha(path) != expected:
        raise ValueError("Preserve unexpected local file: " + str(path))
    if not path.exists():
        path.write_bytes(payload)


def restore(partition="all"):
    manifest = read(STUDY / "manifest.json")
    samples = [s for s in manifest["samples"] if partition == "all" or s["partition"] == partition
               or partition == "development" and s["partition"] != "test"]
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        reader = VerifiedRangeReader(client)
        with zipfile.ZipFile(reader) as archive:
            for index, sample in enumerate(samples):
                image = WORK / sample["image"]
                svg = WORK / sample["svg"]
                if not image.exists():
                    payload = None
                    if sample.get("mirrorPath") and sample["imageSource"] == "HF pinned mirror":
                        response = client.get(f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{sample['mirrorPath']}")
                        response.raise_for_status()
                        if hashlib.sha256(response.content).hexdigest() == sample["imageSha256"]:
                            payload = response.content
                    if payload is None:
                        payload = archive.read(sample["imageVerification"]["officialMember"])
                    checked_write(image, payload, sample["imageSha256"])
                if not svg.exists():
                    checked_write(svg, archive.read(sample["svgVerification"]["officialMember"]), sample["svgSha256"])
                if sha(image) != sample["imageSha256"] or sha(svg) != sample["svgSha256"]:
                    raise ValueError("Preserve changed local data")
                labels = WORK / sample["labels"]
                if not labels.exists():
                    classes, points = parse_labels(svg, sample["imageSize"])
                    output = io.BytesIO()
                    np.savez_compressed(output, rooms=classes[0], icons=classes[1],
                                        points=np.asarray(points, np.float32).reshape(-1, 3))
                    checked_write(labels, output.getvalue(), sample["labelsSha256"])
                if sha(labels) != sample["labelsSha256"]:
                    raise ValueError("Original target bytes differ; use the recorded NumPy/parser environment")
                print({"index": index + 1, "total": len(samples), "restored": sample["id"]}, flush=True)
    return len(samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", choices=("all", "development", "train", "validation", "test"), default="all")
    print(json.dumps({"restored": restore(parser.parse_args().partition)}))
