"""Acquire the frozen fresh test members via a verified public dataset mirror.

The official Zenodo endpoint timed out. First verify all six original demo
members against hashes acquired from Zenodo, then fetch the planned PNG/SVGs.
This verifies original-member identity for six reference files, not the full
repacked mirror archive. Original dataset license conditions still apply.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from PIL import Image

from .download_assets import ROOT, sha256_file

PROJECT=ROOT.parent
BASE="https://www.kaggle.com/api/v1/datasets/download/qmarva/cubicasa5k/"


def url(folder,basename):
    return BASE+urllib.parse.quote("cubicasa5k/cubicasa5k/"+folder+"/"+basename,safe="")+"?datasetVersionNumber=4"


def fetch(address):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(address,timeout=30) as response:
                payload=response.read(32_000_001)
            if not payload or len(payload)>32_000_000 or payload.lstrip().lower().startswith(b"<!doctype html"):
                raise ValueError("Mirror returned an empty, oversized or HTML payload")
            return payload
        except (TimeoutError,OSError):
            if attempt==2: raise
            time.sleep(2**attempt)


def main():
    directory=PROJECT/"docs/recognition_improvement";data_root=ROOT/"data/evaluation"
    development=json.loads((directory/"development_manifest.json").read_text())
    plan=json.loads((directory/"test_plan.json").read_text())
    legacy=json.loads((ROOT/"provenance.json").read_text())
    reference_checks=[]
    for sample in legacy["dataset"]["samples"]:
        for record in sample["files"]:
            basename=Path(record["path"].replace("\\","/")).name
            address=url(sample["official_folder"],basename);payload=fetch(address)
            actual=hashlib.sha256(payload).hexdigest()
            if actual!=record["sha256"] or len(payload)!=record["size_bytes"]:
                raise ValueError("Mirror reference differs from the official original member")
            reference_checks.append({"official_folder":sample["official_folder"],"file":basename,"url":address,"sha256":actual,"bytes":len(payload)})
    print("Mirror transport verified against all six original official PNG/SVG hashes",flush=True)
    def acquire(source):
        record=dict(source);record["files"]=[]
        for basename,key in (("F1_scaled.png","image"),("model.svg","annotation")):
            relative=Path("holdout")/record["id"]/basename;target=data_root/relative;target.parent.mkdir(parents=True,exist_ok=True)
            address=url(record["official_folder"],basename)
            if not target.exists():
                temporary=target.with_suffix(target.suffix+".part");temporary.write_bytes(fetch(address));temporary.replace(target)
            if key=="image":
                with Image.open(target) as image: image.verify()
            elif not ET.parse(target).getroot().tag.endswith("svg"):
                raise ValueError("Expected an original SVG annotation")
            record[key]=relative.as_posix();record[key+"_sha256"]=sha256_file(target)
            record["files"].append({"path":relative.as_posix(),"source_url":address,"size_bytes":target.stat().st_size,"sha256":record[key+"_sha256"]})
        if record["image_sha256"] in plan["selection"]["excluded_previous_image_hashes"]:
            raise ValueError("Fresh test image duplicates previously evaluated bytes")
        print("Acquired fresh original members: "+record["id"]+" / "+record["official_folder"],flush=True)
        return record
    with ThreadPoolExecutor(max_workers=3) as workers: records=list(workers.map(acquire,plan["samples"]))
    dataset={**development["dataset"],"actual_acquisition":"Kaggle qmarva/cubicasa5k version4 original-member mirror",
        "download_method":"Development files retained from official Zenodo range extraction; fresh test files downloaded individually from Kaggle version4; actual file SHA256 recorded; no official CRC claimed for new mirror members",
        "mirror_reference_checks":reference_checks,"mirror_note":"Six reference members match official hashes; no claim of full mirror ZIP checksum verification"}
    manifest={"schemaVersion":1,"created_at_utc":datetime.now(timezone.utc).isoformat(),"dataset":dataset,
        "selection":{**plan["selection"],"testPlanSha256":sha256_file(directory/"test_plan.json")},
        "samples":development["samples"]+records}
    path=directory/"manifest.json"
    if path.exists(): raise FileExistsError("Fresh manifest is already frozen")
    path.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8",newline="\n")
    print("Frozen 20 development and20 genuinely unused test members with80filehashes",flush=True)


if __name__=="__main__": main()
