"""Download official model/data files with checksums and bounded requests.

Nothing downloads at import time. Run ``python -m dog_backend.download``.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
RECORD_URL = "https://zenodo.org/api/records/12578449"
WEIGHTS_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
WEIGHTS_NAME = "resnet18-f37072fd.pth"
DATA_NAME = "DogFaceNet_224resized.zip"


def digest(path: Path, algorithm: str = "sha256") -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_bytes(url: str, start: int, end: int) -> bytes:
    last_error: Exception | None = None
    for _ in range(3):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=40) as response:
                content_range = response.headers.get("Content-Range", "")
                data = response.read(end - start + 2)
                if response.status != 206 or not content_range.startswith(f"bytes {start}-"):
                    raise RuntimeError(f"Server did not honor the requested range: {response.status}, {content_range}")
            if len(data) != end - start + 1:
                raise RuntimeError(f"Incomplete range: expected {end-start+1}, got {len(data)}")
            return data
        except Exception as error:
            last_error = error
    raise RuntimeError(f"Failed to download bytes {start}-{end} from {url}") from last_error


def download_file(url: str, path: Path, size: int, checksum: str | None = None) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size == size:
        if not checksum or digest(path, checksum.split(":", 1)[0]) == checksum.split(":", 1)[1]:
            return {"path": str(path), "bytes": size, "sha256": digest(path), "url": url}
    temporary = path.with_suffix(path.suffix + ".part")
    chunk_size = 4 * 1024 * 1024
    ranges = [(start, min(start + chunk_size - 1, size - 1)) for start in range(0, size, chunk_size)]
    with temporary.open("wb") as output:
        output.truncate(size)
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(get_bytes, url, start, end): (start, end) for start, end in ranges}
            completed = 0
            for future in as_completed(futures):
                start, end = futures[future]
                data = future.result()
                output.seek(start)
                output.write(data)
                completed += len(data)
                print(f"{path.name}: {completed:,}/{size:,} bytes", flush=True)
    if checksum:
        algorithm, expected = checksum.split(":", 1)
        observed = digest(temporary, algorithm)
        if observed != expected:
            raise RuntimeError(f"Checksum mismatch for {path.name}: {observed} != {expected}")
    os.replace(temporary, path)
    return {"path": str(path), "bytes": size, "sha256": digest(path), "url": url}


def download_all() -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(RECORD_URL, timeout=40) as response:
        record = json.load(response)
    (CACHE / "zenodo_record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    by_name = {item["key"]: item for item in record["files"]}
    manifest = {"dataset_record": RECORD_URL, "files": []}
    for name in [DATA_NAME, "classes_train.txt", "classes_test.txt"]:
        item = by_name[name]
        entry = download_file(item["links"]["self"], CACHE / "data" / name, item["size"], item.get("checksum"))
        manifest["files"].append(entry)
    weights = download_file(WEIGHTS_URL, CACHE / "weights" / WEIGHTS_NAME, 46_830_571)
    if not weights["sha256"].startswith("f37072fd"):
        raise RuntimeError("Official ResNet18 hash prefix did not match")
    manifest["files"].append(weights)
    (CACHE / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(download_all(), indent=2))
