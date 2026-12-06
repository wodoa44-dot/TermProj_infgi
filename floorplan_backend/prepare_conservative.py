"""Freeze a third, stricter recognition experiment and acquire unused test files.

No model inference occurs here. Development selection explicitly reuses the
already measured V2 development grid. Both earlier failed test reports remain
intact, and every previously evaluated identity/hash is excluded from test3.
"""
from __future__ import annotations
import argparse
import copy
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image
from .download_assets import ROOT,sha256_file
from .prepare_evaluation import choose_folders
from .acquire_recognition_mirror import fetch,url

PROJECT=ROOT.parent
DIRECTORY=PROJECT/"docs/conservative_improvement"
PARENT=PROJECT/"docs/rotation_improvement"


def freeze(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8"))!=payload:
            raise ValueError(f"Refusing to overwrite frozen conservative evidence: {path.name}")
    else:
        path.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")


def prepare(directory=DIRECTORY,data_root=ROOT/"data/evaluation",metadata_only=False):
    directory=Path(directory);data_root=Path(data_root)
    previous=json.loads((PARENT/"manifest.json").read_text(encoding="utf-8"))
    parent_report=PARENT/"development_grid.json"
    excluded=set(previous["selection"]["excluded_previous_folders"])
    excluded.update(s["official_folder"] for s in previous["samples"])
    excluded_hashes=set(previous["selection"]["excluded_previous_image_hashes"])
    excluded_hashes.update(s["image_sha256"] for s in previous["samples"])
    if len(excluded)!=83:
        raise ValueError(f"Expected exactly83 previously evaluated identity paths, got {len(excluded)}")
    splits_path=PROJECT/"docs/model_evaluation/official_splits.json"
    splits=json.loads(splits_path.read_text(encoding="utf-8"))["splits"]
    folders=choose_folders(splits["test"]["folders"],20,2042,excluded)
    counts=dict(Counter(folder.split("/")[0] for folder in folders))
    if sorted(counts.values())!=[6,7,7]:
        raise ValueError("Expected the predeclared category counts7/7/6")
    selection={"seed":2042,"count_per_partition":20,
        "method":"Reuse fixed official validation20 metrics; new category-balanced official test20 excludes all83previously evaluated identities and original image hashes",
        "excluded_previous_folders":sorted(excluded),"excluded_previous_image_hashes":sorted(excluded_hashes),
        "previous_manifest_sha256":sha256_file(PARENT/"manifest.json"),"officialSplitsSha256":sha256_file(splits_path),
        "testCategoryCounts":counts,"adaptivity_note":"The stricter policy was chosen after V2test failure. This is a new adaptive experiment with a new test set; prior failed tests remain reported."}
    protocol=copy.deepcopy(json.loads((PARENT/"protocol.json").read_text(encoding="utf-8")))
    protocol["maximum_precision_drop"]={"Wall":.05,"Door":.04}
    protocol["minimum_development_gain"]={"Wall":.002,"Door":.01}
    protocol["maximum_non_target_miou_drop"]=.01
    protocol["precision_policy_note"]="Third experiment tightens Door precision-loss budget to0.04 before a new independent test; Wall budget remains0.05. V1/V2 failures are preserved."
    protocol["development_reuse"]={"reportPath":"docs/rotation_improvement/development_grid.json","reportSha256":sha256_file(parent_report),
        "method":"Rescore the exact cached V2development head metrics only; no CNN execution or test metrics used for profile selection",
        "sourceValidation":"Every original measurement-source hash and checkpoint must still match before reuse"}
    records=[{"id":f"conservativetest_{i:02d}","partition":"holdout","split":"test","official_folder":folder,"category":folder.split("/")[0],"files":[]} for i,folder in enumerate(folders,1)]
    development={"schemaVersion":1,"dataset":previous["dataset"],"selection":selection,
        "samples":[s for s in previous["samples"] if s["partition"]=="development"]}
    freeze(directory/"protocol.json",protocol)
    freeze(directory/"development_manifest.json",development)
    freeze(directory/"test_plan.json",{"seed":2042,"selection":selection,"samples":records})
    from .conservative_evaluation import development as select_development
    selected=select_development(directory,data_root)
    print(json.dumps({"plannedSelectedProfile":selected["profile"],"developmentEligible":selected["eligible"],
        "excludedPreviousIdentities":len(excluded),"testCategoryCounts":counts,"freshTestInference":False},indent=2),flush=True)
    if metadata_only or not selected["eligible"]:
        return selected
    if (directory/"manifest.json").exists():
        from .evaluate import load_manifest
        load_manifest(directory/"manifest.json",data_root,"holdout")
        print("Existing frozen conservative test manifest verified; no overwrite",flush=True)
        return selected
    def acquire(source):
        record=dict(source);record["files"]=[]
        for basename,key in (("F1_scaled.png","image"),("model.svg","annotation")):
            relative=Path("holdout")/record["id"]/basename;target=data_root/relative;target.parent.mkdir(parents=True,exist_ok=True)
            address=url(record["official_folder"],basename)
            if not target.exists():
                temporary=target.with_suffix(target.suffix+".part");temporary.write_bytes(fetch(address));temporary.replace(target)
            if key=="image":
                with Image.open(target) as image:image.verify()
            elif not ET.parse(target).getroot().tag.endswith("svg"):
                raise ValueError("Expected an original SVG annotation")
            record[key]=relative.as_posix();record[key+"_sha256"]=sha256_file(target)
            record["files"].append({"path":relative.as_posix(),"source_url":address,"size_bytes":target.stat().st_size,"sha256":record[key+"_sha256"]})
        if record["image_sha256"] in excluded_hashes:
            raise ValueError("Third test image repeats previously evaluated bytes")
        print("Acquired third unseen test: "+record["id"]+" / "+record["official_folder"],flush=True)
        return record
    with ThreadPoolExecutor(max_workers=3) as workers:
        acquired=list(workers.map(acquire,records))
    if len({s["image_sha256"] for s in acquired})!=20:
        raise ValueError("Third test contains duplicate original image bytes")
    manifest={"schemaVersion":1,"created_at_utc":datetime.now(timezone.utc).isoformat(),"dataset":previous["dataset"],
        "selection":{**selection,"testPlanSha256":sha256_file(directory/"test_plan.json")},"samples":development["samples"]+acquired}
    freeze(directory/"manifest.json",manifest)
    print("Frozen conservative test20; no test inference performed. Root review required before the explicit test command.",flush=True)
    return selected


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,default=DIRECTORY)
    parser.add_argument("--data-root",type=Path,default=ROOT/"data/evaluation")
    parser.add_argument("--metadata-only",action="store_true")
    args=parser.parse_args();prepare(args.directory,args.data_root,args.metadata_only)


if __name__=="__main__":main()
