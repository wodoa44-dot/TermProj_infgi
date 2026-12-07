"""Download the pinned public HF archive and restore only the frozen pilot roster.

Run after installing the training environment. All downloads and extraction stay
under the checkout's parent workspace; no credentials or arbitrary tar extraction.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from floorplan_backend.gate_learning.data import WORK, STUDY, RAW, sha, read, write

FILES = {
    "README.md": "921c16243b3a56be93f5e1577250b3eb77fe7c78d03b193fedc68f50f0da823d",
    "stats.json": "2d5363cea9d94099e8499533324f29717c7811d2d4e4fd1115457653bd21971c",
    "train.jsonl": "9ae7a2e7a0741b4692e9674591bf28f50702f1bd9f341701b6f7e20c7f67b593",
    "val.jsonl": "444f514766ebba74450d1974704755bbafa8478be2bfecb637fbad0e30a9a306",
    "test.jsonl": "7e8398a2dbfe0b910a1884708f41f7ee06b1ff711bdb9867b7f15d5b1063381d",
    "images.tar": "048030f8179b80e26bb746a976715def3db3cf55dba88419eecdbaf42b0d3109",
}


def main():
    manifest = read(STUDY / "manifest.json")
    dataset = manifest["dataset"]
    RAW.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        destination = RAW / name
        if not destination.exists():
            url = f"https://huggingface.co/datasets/{dataset['repoId']}/resolve/{dataset['revision']}/{name}"
            partial = destination.with_suffix(destination.suffix + ".part")
            with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as output:
                while block := response.read(1024 * 1024):
                    output.write(block)
            if sha(partial) != expected:
                raise ValueError("Downloaded file hash differs: " + name)
            partial.rename(destination)
        if sha(destination) != expected:
            raise ValueError("Existing source changed: " + name)
        print(name, expected, flush=True)
    write(RAW / "repository.json", dataset)
    rosters = {}
    for split in ("train", "val", "test"):
        rosters[split] = {row["id"]: row for row in
                          (json.loads(line) for line in (RAW / (split + ".jsonl")).read_text().splitlines() if line)}
    with tarfile.open(RAW / "images.tar") as archive:
        for sample in manifest["samples"]:
            row = rosters[sample["officialSplit"]][sample["sourceId"]]
            image_path = (WORK / sample["image"]).resolve()
            annotation_path = (WORK / sample["annotation"]).resolve()
            if not image_path.is_relative_to(WORK.resolve()) or not annotation_path.is_relative_to(WORK.resolve()):
                raise ValueError("Cohort path escaped workspace")
            if not image_path.exists():
                member = archive.getmember(row["image"])
                if not member.isfile():
                    raise ValueError("Expected a regular raster member")
                image_path.parent.mkdir(parents=True, exist_ok=True)
                image_path.write_bytes(archive.extractfile(member).read())
            if not annotation_path.exists():
                write(annotation_path, row)
            if sha(image_path) != sample["imageSha256"] or sha(annotation_path) != sample["annotationSha256"]:
                raise ValueError("Frozen cohort identity differs: " + sample["id"])
    print("Verified 64 training, 16 validation and 20 test images and graph annotations.")


if __name__ == "__main__":
    main()
