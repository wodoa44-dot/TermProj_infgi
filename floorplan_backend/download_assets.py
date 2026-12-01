"""Download the official CubiCasa model and a small, traceable evaluation subset.

The source architecture is pinned to an upstream commit. HTTP range requests
read individual members of the original 5.47 GB dataset without downloading it
in full. No floorplan or annotation is synthesized by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COMMIT = "c34440266665a11f4484eb06cd2e4b7d72ad76c1"
SOURCE_BASE = f"https://raw.githubusercontent.com/CubiCasa/CubiCasa5k/{COMMIT}/"
WEIGHTS_ID = "1gRB7ez1e4H7a9Y09lLqRuna0luZO5VRK"
WEIGHTS_URL = f"https://drive.google.com/uc?export=download&id={WEIGHTS_ID}"
WEIGHTS_SHA256 = "dd20b4e1bf1d670f2125107b079df06958b1ccd36e49a464ab739aeb00b8e7a2"
DATASET_METADATA = "https://zenodo.org/api/records/2613548"
SOURCE_FILES = [
    "LICENSE",
    "README.md",
    "eval.py",
    "floortrans/models/hg_furukawa_original.py",
    "floortrans/models/model_1427.py",
    "floortrans/loaders/house.py",
    "floortrans/loaders/svg_utils.py",
    "floortrans/loaders/svg_loader.py",
]


def sha256_file(path: Path) -> str:
    """Return a content digest for a downloaded artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_small(url: str, limit: int = 2_000_000) -> bytes:
    """Fetch metadata or source text while enforcing a size limit."""
    with urllib.request.urlopen(url, timeout=45) as response:
        payload = response.read(limit + 1)
    if len(payload) > limit:
        raise RuntimeError(f"Metadata response exceeds {limit} bytes")
    return payload


class RemoteZipReader(io.RawIOBase):
    """A seekable read-only HTTP Range adapter for Python's ZIP parser."""

    def __init__(self, url: str, size: int):
        self.url = url
        self.size = size
        self.position = 0
        self.transferred_bytes = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.position = offset
        elif whence == io.SEEK_CUR:
            self.position += offset
        elif whence == io.SEEK_END:
            self.position = self.size + offset
        else:
            raise ValueError("Invalid seek origin")
        if self.position < 0:
            raise ValueError("Cannot seek before the archive")
        return self.position

    def read(self, size=-1):
        if size is None or size < 0:
            size = self.size - self.position
        size = min(size, self.size - self.position)
        if size <= 0:
            return b""
        # Refuse accidental full-archive reads; individual images fit this bound.
        if size > 40_000_000:
            raise RuntimeError("Requested range exceeds the sample-download bound")
        end = self.position + size - 1
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.position}-{end}"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status != 206:
                raise RuntimeError("Dataset host did not honor HTTP Range")
            payload = response.read(size)
        if len(payload) != size:
            raise RuntimeError("Incomplete HTTP Range response")
        self.position += size
        self.transferred_bytes += size
        return payload


def download_source() -> list[dict]:
    """Save the exact upstream model and annotation-parser source files."""
    records = []
    for relative in SOURCE_FILES:
        target = ROOT / "vendor" / "CubiCasa5k" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        url = SOURCE_BASE + relative
        if not target.exists():
            target.write_bytes(fetch_small(url))
        record = {"path": str(target.relative_to(ROOT)), "url": url,
                  "sha256": sha256_file(target)}
        # This checked-in source has a minimal documented NumPy2 annotation
        # compatibility patch. It never alters the model or checkpoint.
        if relative == "floortrans/loaders/svg_utils.py" and "np.asarray(new_x).item()" in target.read_text(encoding="utf-8"):
            record["upstream_sha256"] = "482c66e6f23bc5655099f154eca15e2aaaa545435ea03f90b7d8019c1799483e"
            record["locally_modified"] = True
            record["patch"] = "Explicit 1x1 matrix scalar extraction for NumPy2; identical rounded coordinates"
        records.append(record)
    # Namespace packages avoid importing upstream training-only initializers.
    return records


def download_weights() -> dict:
    """Download the authors' checkpoint, including Google's download form."""
    target = ROOT / "weights" / "model_best_val_loss_var.pkl"
    target.parent.mkdir(exist_ok=True)
    expected_size = 208_651_193
    if not target.exists() or target.stat().st_size != expected_size:
        response = urllib.request.urlopen(WEIGHTS_URL, timeout=45)
        if "text/html" in response.headers.get("Content-Type", ""):
            page = response.read(100_000).decode("utf-8")
            response.close()
            fields = dict(re.findall(
                r'<input[^>]*name="([^"]+)"[^>]*value="([^"]*)"', page
            ))
            form = re.search(r'<form[^>]*action="([^"]+)"', page)
            if not form or fields.get("id") != WEIGHTS_ID:
                raise RuntimeError("The official checkpoint download form changed")
            resolved_url = form.group(1) + "?" + urllib.parse.urlencode(fields)
            response = urllib.request.urlopen(resolved_url, timeout=60)
        if "text/html" in response.headers.get("Content-Type", ""):
            response.close()
            raise RuntimeError("Checkpoint download returned HTML instead of weights")
        temporary = target.with_suffix(".part")
        with response, temporary.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        if temporary.stat().st_size != expected_size:
            raise RuntimeError("The checkpoint size differs from the verified response")
        if sha256_file(temporary) != WEIGHTS_SHA256:
            raise RuntimeError("The checkpoint checksum differs from the verified official weights")
        temporary.replace(target)
    checksum = sha256_file(target)
    if checksum != WEIGHTS_SHA256:
        raise RuntimeError("Existing checkpoint checksum differs; remove it and download again")
    return {"path": str(target.relative_to(ROOT)), "url": WEIGHTS_URL,
            "size_bytes": target.stat().st_size, "sha256": checksum}


def download_samples(count=3) -> dict:
    """Extract images and SVG ground truth from the official test split."""
    metadata = json.loads(fetch_small(DATASET_METADATA))
    dataset_file = next(f for f in metadata["files"] if f["key"] == "cubicasa5k.zip")
    reader = RemoteZipReader(dataset_file["links"]["self"], dataset_file["size"])
    records = []
    with zipfile.ZipFile(reader) as archive:
        names = archive.namelist()
        split_name = next(n for n in names if n.endswith("/test.txt") or n == "test.txt")
        split_text = archive.read(split_name).decode("utf-8")
        split_path = ROOT / "samples" / "official_test_split.txt"
        split_path.parent.mkdir(exist_ok=True)
        split_path.write_text(split_text)
        folders = [line.strip().strip("/") for line in split_text.splitlines() if line.strip()]
        print(f"Archive has {len(names)} entries; official test split has {len(folders)} samples", flush=True)
        for index, folder in enumerate(folders[:count]):
            sample_id = f"cubicasa_{index + 1:02d}"
            output_folder = ROOT / "samples" / sample_id
            output_folder.mkdir(exist_ok=True)
            sample = {"id": sample_id, "official_folder": folder, "split": "test", "files": []}
            for basename in ("F1_scaled.png", "model.svg"):
                suffix = f"{folder}/{basename}"
                archive_name = next(n for n in names if n.endswith(suffix))
                target = output_folder / basename
                if not target.exists():
                    target.write_bytes(archive.read(archive_name))
                sample["files"].append({"path": str(target.relative_to(ROOT)),
                                        "archive_member": archive_name,
                                        "size_bytes": target.stat().st_size,
                                        "sha256": sha256_file(target)})
            records.append(sample)
            print(f"Extracted {sample_id}: {folder}", flush=True)
    return {"record": DATASET_METADATA, "archive_url": reader.url,
            "archive_size_bytes": reader.size, "transferred_bytes": reader.transferred_bytes,
            "archive_checksum": dataset_file.get("checksum"),
            "samples": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--skip-weights", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.samples <= 400:
        parser.error("--samples must be between 1 and 400")
    manifest = {"downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                "upstream_commit": COMMIT, "upstream_repository": "https://github.com/CubiCasa/CubiCasa5k"}
    manifest["source_files"] = download_source()
    print("Pinned upstream source downloaded", flush=True)
    if not args.skip_weights:
        manifest["checkpoint"] = download_weights()
        print("Official checkpoint downloaded", flush=True)
    elif (ROOT / "weights" / "model_best_val_loss_var.pkl").is_file():
        # Keep existing verified provenance when only refreshing the sample set.
        manifest["checkpoint"] = download_weights()
    manifest["dataset"] = download_samples(args.samples)
    (ROOT / "provenance.json").write_text(json.dumps(manifest, indent=2))
    print("Saved provenance.json", flush=True)


if __name__ == "__main__":
    main()
