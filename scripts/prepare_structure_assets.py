"""Explicitly prepare the official HAWPv3 checkpoint for optional local analysis.

No browser user needs this download. The inference source is vendored with its
license and provenance. Existing wrong files are preserved and rejected.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from floorplan_backend.hawp_model import WEIGHTS_PATH, WEIGHTS_URL, WEIGHTS_MD5, WEIGHTS_SHA256


def verify(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != WEIGHTS_SHA256 or hashlib.md5(data).hexdigest() != WEIGHTS_MD5:
        raise ValueError("Checkpoint checksum mismatch; the existing file is preserved")
    return {"path": path.relative_to(ROOT).as_posix(), "bytes": len(data),
            "sha256": WEIGHTS_SHA256, "officialMd5": WEIGHTS_MD5,
            "url": WEIGHTS_URL, "verified": True}


def prepare(verify_only=False):
    if WEIGHTS_PATH.exists():
        return verify(WEIGHTS_PATH)
    if verify_only:
        raise FileNotFoundError("The optional HAWPv3 checkpoint has not been prepared")
    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    partial = WEIGHTS_PATH.with_suffix(".pth.part")
    if partial.exists():
        raise FileExistsError("An earlier partial download exists; inspect it before retrying")
    with urllib.request.urlopen(WEIGHTS_URL, timeout=60) as response, partial.open("xb") as output:
        while block := response.read(1024 * 1024):
            output.write(block)
    verify(partial)
    partial.replace(WEIGHTS_PATH)
    return verify(WEIGHTS_PATH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    options = parser.parse_args()
    print(json.dumps(prepare(options.verify_only), indent=2))
