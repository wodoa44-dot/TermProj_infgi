"""Restore exact original PNG/SVG members without rewriting frozen manifests.

The public mirror transports files; every downloaded file must match the
recorded SHA256. Original dataset license terms remain applicable.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import json
from floorplan_backend.acquire_recognition_mirror import fetch,url
from floorplan_backend.download_assets import sha256_file


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,default=ROOT/"docs/conservative_improvement/manifest.json")
    parser.add_argument("--data-root",type=Path,default=ROOT/"floorplan_backend/data/evaluation")
    args=parser.parse_args();base=args.data_root.resolve()
    samples=json.loads(args.manifest.read_text(encoding="utf-8"))["samples"]
    def acquire(record):
        for key,basename in (("image","F1_scaled.png"),("annotation","model.svg")):
            target=(base/record[key]).resolve()
            if not target.is_relative_to(base):raise ValueError("Sample path escapes data root")
            expected=record[key+"_sha256"]
            if not target.is_file() or sha256_file(target)!=expected:
                target.parent.mkdir(parents=True,exist_ok=True)
                temporary=target.with_suffix(target.suffix+".part");temporary.write_bytes(fetch(url(record["official_folder"],basename)))
                if sha256_file(temporary)!=expected:raise ValueError("Mirror member differs from frozen original: "+record["id"])
                temporary.replace(target)
        print("Verified "+record["id"],flush=True)
    with ThreadPoolExecutor(max_workers=3) as workers:list(workers.map(acquire,samples))
    print("Restored exact assets; frozen manifests and results were not modified",flush=True)


if __name__=="__main__":main()
