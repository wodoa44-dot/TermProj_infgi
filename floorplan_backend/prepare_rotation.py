"""Freeze a second independent test set for the rotation-assisted wall method."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image

from .prepare_evaluation import choose_folders
from .prepare_recognition import PROTOCOL
from .acquire_recognition_mirror import fetch,url
from .download_assets import ROOT,sha256_file


def main():
    project=ROOT.parent;directory=project/"docs/rotation_improvement";directory.mkdir(parents=True,exist_ok=True)
    previous=json.loads((project/"docs/recognition_improvement/manifest.json").read_text())
    legacy=json.loads((ROOT/"provenance.json").read_text())
    excluded=sorted(set(previous["selection"]["excluded_previous_folders"])|{s["official_folder"] for s in previous["samples"]})
    excluded_hashes=sorted(set(previous["selection"]["excluded_previous_image_hashes"])|{s["image_sha256"] for s in previous["samples"]})
    splits=json.loads((project/"docs/model_evaluation/official_splits.json").read_text())["splits"]
    selected=choose_folders(splits["test"]["folders"],20,2041,excluded)
    pending=[{"id":f"rotationtest_{i:02d}","partition":"holdout","split":"test","official_folder":folder,"category":folder.split("/")[0],"files":[]} for i,folder in enumerate(selected,1)]
    selection={"seed":2041,"count_per_partition":20,"method":"Fixed prior validation20; new category-balanced test20 excluding every previously evaluated image",
        "excluded_previous_folders":excluded,"excluded_previous_image_hashes":excluded_hashes,
        "previous_manifest_sha256":sha256_file(project/"docs/recognition_improvement/manifest.json")}
    protocol=copy.deepcopy(PROTOCOL);protocol["bias_grid"]=[0.0,0.25,0.5,0.75,1.0]
    protocol["method"]="Wall probability blended with four orthogonal CNN views; original non-target relative distribution retained; Door original score offset"
    protocol["wall_parameter"]="wall_alpha, not a logit bias; grid[0,.25,.5,.75,1]"
    protocol["door_parameter"]="door_bias in[0,.25,.5,.75,1]"
    protocol["minimum_precision"]={"Wall":0.0,"Door":0.0}
    protocol["precision_policy_note"]="Use the same development-relative maximum precision drops, without an absolute precision floor tied to one image distribution; fixed before second unseen test"
    protocol["selection"]="Maximize equal Wall/Door IoU among development-eligible pairs; ties prefer smaller total alpha plus absolute door bias"
    def freeze(name,payload):
        path=directory/name
        if path.exists():
            if json.loads(path.read_text())!=payload: raise ValueError("Frozen rotation plan differs")
        else:path.write_text(json.dumps(payload,indent=2)+"\n",encoding="utf-8",newline="\n")
    devmanifest={"schemaVersion":1,"dataset":previous["dataset"],"selection":selection,"samples":[s for s in previous["samples"] if s["partition"]=="development"]}
    freeze("development_manifest.json",devmanifest);freeze("protocol.json",protocol);freeze("test_plan.json",{"seed":2041,"selection":selection,"samples":pending})
    data_root=ROOT/"data/evaluation"
    def acquire(source):
        record=dict(source);record["files"]=[]
        for basename,key in (("F1_scaled.png","image"),("model.svg","annotation")):
            relative=Path("holdout")/record["id"]/basename;target=data_root/relative;target.parent.mkdir(parents=True,exist_ok=True)
            address=url(record["official_folder"],basename)
            if not target.exists():target.write_bytes(fetch(address))
            if key=="image":
                with Image.open(target) as image:image.verify()
            elif not ET.parse(target).getroot().tag.endswith("svg"):raise ValueError("Expected SVG")
            record[key]=relative.as_posix();record[key+"_sha256"]=sha256_file(target)
            record["files"].append({"path":relative.as_posix(),"source_url":address,"size_bytes":target.stat().st_size,"sha256":record[key+"_sha256"]})
        if record["image_sha256"] in excluded_hashes:raise ValueError("New rotation test repeats a previous image")
        print("Acquired second unseen test: "+record["id"],flush=True);return record
    with ThreadPoolExecutor(max_workers=3) as workers:records=list(workers.map(acquire,pending))
    manifest={"schemaVersion":1,"created_at_utc":datetime.now(timezone.utc).isoformat(),"dataset":previous["dataset"],
        "selection":{**selection,"testPlanSha256":sha256_file(directory/"test_plan.json")},"samples":devmanifest["samples"]+records}
    path=directory/"manifest.json"
    if path.exists():raise FileExistsError("Rotation manifest already frozen")
    path.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8",newline="\n")
    print("Frozen second20unseen test; all63previously evaluated images excluded",flush=True)


if __name__=="__main__":main()
