"""V3 conservative selection reuses measured development metrics explicitly.

The V2algorithm is unchanged. This module binds cached development measurements
to their actual parent report/source and applies a stricter frozen policy. A
new test set is decoded only by the separately invoked test phase.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import itertools
import json
from pathlib import Path
import time

from .evaluate import (ROOT,load_manifest,load_ground_truth,confusion_matrix_checked,
    metrics_from_confusion,aggregate_confusions,sha256_file,export_artifacts,_environment)
from .inference import ROOM_NAMES,ICON_NAMES,WEIGHTS_PATH
from .download_assets import WEIGHTS_SHA256
from .rotation_evaluation import conditions,paired_delta,source_hashes as measured_source_hashes

DIRECTORY=ROOT/"docs/conservative_improvement"


def write_json(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")


def source_hashes():
    result=measured_source_hashes()
    for name in ["conservative_evaluation.py","prepare_conservative.py","acquire_recognition_mirror.py","prepare_evaluation.py"]:
        path=Path(__file__).with_name(name)
        result[path.relative_to(ROOT).as_posix()]=hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    return result


def verified_parent(directory,data_root):
    protocol=json.loads((directory/"protocol.json").read_text(encoding="utf-8"))
    reuse=protocol["development_reuse"];path=ROOT/reuse["reportPath"]
    if sha256_file(path)!=reuse["reportSha256"]:
        raise ValueError("Cached development measurement report changed")
    parent=json.loads(path.read_text(encoding="utf-8"))
    if parent.get("partition")!="development" or parent.get("imageCount")!=20:
        raise ValueError("Only the measured20-image development grid may be reused")
    if parent["sourceSha256"]!=measured_source_hashes():
        raise ValueError("Original development measurement source no longer matches")
    for name,expected in parent["sourceBinding"]["sourceSha256"].items():
        observed=hashlib.sha256((ROOT/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
        if observed!=expected:
            raise ValueError("Original prediction algorithm source changed before development reuse")
    if parent["checkpointSha256"]!=WEIGHTS_SHA256 or sha256_file(WEIGHTS_PATH)!=WEIGHTS_SHA256:
        raise ValueError("Cached development checkpoint differs from the unchanged official weights")
    _,records=load_manifest(directory/"development_manifest.json",data_root,"development")
    original={s["id"]:s for s in parent["samples"]}
    for record in records:
        sample=original.get(record["id"])
        if sample is None or sample["officialFolder"]!=record["official_folder"]:
            raise ValueError("Reused development sample identities differ")
        for key in ["image_sha256","annotation_sha256"]:
            camel="imageSha256" if key.startswith("image") else "annotationSha256"
            if sample.get(camel)!=record[key]:
                raise ValueError("Reused development sample source bytes differ")
    expected_profile_count=len(protocol["bias_grid"])**2
    if len(parent.get("grid",[]))!=expected_profile_count or set(parent["headResults"])!={"rooms","icons"}:
        raise ValueError("Original development grid is incomplete")
    return protocol,parent,path


def select_cached_profile(parent,protocol):
    heads=parent["headResults"]
    baseline={head:heads[head]["0"]["aggregate"] for head in heads}
    combinations=[]
    for wall,door in itertools.product(protocol["bias_grid"],repeat=2):
        candidate={"rooms":heads["rooms"][format(wall,"g")]["aggregate"],"icons":heads["icons"][format(door,"g")]["aggregate"]}
        checks=conditions(baseline,candidate,protocol)
        combinations.append({"profile":{"max_side":768,"wall_alpha":wall,"door_bias":door},"conditions":checks,
            "eligible":all(checks.values()),"targetScore":(candidate["rooms"]["classIoU"]["Wall"]+candidate["icons"]["classIoU"]["Door"])/2})
    eligible=[row for row in combinations if row["eligible"]]
    best=max(eligible,key=lambda row:(row["targetScore"],-abs(row["profile"]["wall_alpha"])-abs(row["profile"]["door_bias"]))) if eligible else None
    profile=best["profile"] if best else {"max_side":768,"wall_alpha":0,"door_bias":0}
    selected={"profile":profile,"eligible":bool(best),"conditions":best["conditions"] if best else {},
        "aggregate":{"rooms":heads["rooms"][format(profile["wall_alpha"],"g")]["aggregate"],"icons":heads["icons"][format(profile["door_bias"],"g")]["aggregate"]}}
    return combinations,selected


def development(directory=DIRECTORY,data_root=ROOT/"floorplan_backend/data/evaluation"):
    directory,data_root=Path(directory),Path(data_root).resolve()
    protocol,parent,parent_path=verified_parent(directory,data_root)
    if (directory/"selection.json").exists():
        selection=json.loads((directory/"selection.json").read_text(encoding="utf-8"))
        validate_frozen_selection(directory,data_root)
        return selection
    combinations,selected=select_cached_profile(parent,protocol)
    reuse={"reportPath":parent_path.relative_to(ROOT).as_posix(),"reportSha256":sha256_file(parent_path),
        "measurementManifestSha256":parent["manifestSha256"],"measurementProtocolSha256":parent["protocolSha256"],
        "measurementSourceSha256":parent["sourceSha256"],"measurementEnvironment":parent["environment"],
        "measurementGeneratedAtUtc":parent["generatedAtUtc"],
        "scope":"Exact already-measured V2development head metrics, identities and pixel confusions are reused. No new forward, prediction or timing measurement occurred in this V3selection phase."}
    report={"schemaVersion":1,"partition":"development","generatedAtUtc":datetime.now(timezone.utc).isoformat(),"imageCount":20,
        "manifestSha256":sha256_file(directory/"development_manifest.json"),"protocolSha256":sha256_file(directory/"protocol.json"),
        "testPlanSha256":sha256_file(directory/"test_plan.json"),"checkpointSha256":parent["checkpointSha256"],
        "predictionRecomputed":False,"developmentReuse":reuse,"measuredDevelopmentSourceSha256":parent["sourceSha256"],
        "sourceSha256":source_hashes(),"sourceHashScope":"V3reuse/selection orchestration and unchanged V2algorithm; actual measurement sources are separately identified above", "sourceHashFormat":"Python canonical LF",
        "sourceBinding":parent["sourceBinding"],"headResults":parent["headResults"],"grid":combinations,
        "baseline":parent["baseline"],"selected":selected,"samples":parent["samples"],
        "runtimeScope":"No new CNN or timing run. Any per-sample timing retained below belongs to the exact referenced V2development measurement."}
    write_json(directory/"development_grid.json",report)
    selection={"partition":"development","frozen_at_utc":datetime.now(timezone.utc).isoformat(),
        "manifestSha256":report["manifestSha256"],"protocolSha256":report["protocolSha256"],"testPlanSha256":report["testPlanSha256"],
        "developmentReportSha256":sha256_file(directory/"development_grid.json"),"developmentReuse":reuse,
        "sourceSha256":source_hashes(),"profile":selected["profile"],"eligible":selected["eligible"],
        "rationale":"Highest equal target IoU among the25 cached development pairs passing the newly frozen conservative budgets; no third-test inference consulted"}
    write_json(directory/"selection.json",selection)
    return selection


def validate_frozen_selection(directory,data_root):
    directory=Path(directory)
    selection=json.loads((directory/"selection.json").read_text(encoding="utf-8"))
    bindings={"manifestSha256":"development_manifest.json","protocolSha256":"protocol.json", "developmentReportSha256":"development_grid.json","testPlanSha256":"test_plan.json"}
    if any(selection[key]!=sha256_file(directory/name) for key,name in bindings.items()) or selection["sourceSha256"]!=source_hashes():
        raise ValueError("Frozen conservative development evidence changed")
    verified_parent(directory,Path(data_root))
    if not selection["eligible"]:
        raise ValueError("No conservative development candidate passed; do not run a false improvement test")
    return selection


def paired_test(directory=DIRECTORY,data_root=ROOT/"floorplan_backend/data/evaluation"):
    from .rotation_wall import compute_rotation_evidence,decode_rotation
    directory,data_root=Path(directory),Path(data_root).resolve()
    if (directory/"paired_test.json").exists():raise FileExistsError("Third test is already frozen")
    selection=validate_frozen_selection(directory,data_root)
    manifest,records=load_manifest(directory/"manifest.json",data_root,"holdout")
    plan=json.loads((directory/"test_plan.json").read_text(encoding="utf-8"))
    if {(r["id"],r["official_folder"]) for r in records}!={(r["id"],r["official_folder"]) for r in plan["samples"]} or len(records)!=20:
        raise ValueError("Third test members differ from the frozen pre-inference plan")
    excluded=set(plan["selection"]["excluded_previous_folders"]);excluded_hashes=set(plan["selection"]["excluded_previous_image_hashes"])
    if any(r["official_folder"] in excluded or r["image_sha256"] in excluded_hashes for r in records):
        raise ValueError("Third test repeats a prior evaluated identity or image hash")
    protocol=json.loads((directory/"protocol.json").read_text(encoding="utf-8"));profile=selection["profile"]
    samples=[];matrices={side:{head:[] for head in ["rooms","icons"]} for side in ["baseline","candidate"]}
    for record in records:
        evidence=compute_rotation_evidence(data_root/record["image"],max_side=768)
        width,height=evidence["image"].size;truth=load_ground_truth(data_root/record["annotation"],height,width)
        sample={"id":record["id"],"officialFolder":record["official_folder"],"imageSha256":record["image_sha256"],"annotationSha256":record["annotation_sha256"],
            "artifacts":{},"evidenceBinding":evidence["binding"],"sharedInference":evidence["inference"],"rotationViews":evidence["rotation_view_timings"],"cacheHit":False}
        for side,parameters in [("baseline",{"wall_alpha":0,"door_bias":0}),("candidate",{"wall_alpha":profile["wall_alpha"],"door_bias":profile["door_bias"]})]:
            start=time.perf_counter();result=decode_rotation(evidence,**parameters);sample.setdefault("decodeSeconds",{})[side]=time.perf_counter()-start
            sample[side]={}
            for index,(head,names,field) in enumerate([("rooms",ROOM_NAMES,"room_mask"),("icons",ICON_NAMES,"icon_mask")]):
                matrix=confusion_matrix_checked(truth[index],result[field],len(names));matrices[side][head].append(matrix);sample[side][head]=metrics_from_confusion(matrix,names)
            sample["artifacts"][side]=export_artifacts(data_root/"results/conservative"/side,record["id"],result["image"],result["room_mask"],result["icon_mask"],*truth)
            del result
        sample["targetDelta"]={}
        for head,label,key in [("rooms","Wall","wall"),("icons","Door","door")]:
            before,after=sample["baseline"][head],sample["candidate"][head]
            delta=lambda name:after[name][label]-before[name][label] if after[name][label] is not None and before[name][label] is not None else None
            sample["targetDelta"][key]={"baselineIoU":before["classIoU"][label],"candidateIoU":after["classIoU"][label],"delta":delta("classIoU"),"precisionDelta":delta("classPrecision"),"recallDelta":delta("classRecall")}
        samples.append(sample);print(f"Third paired test: {record['id']} ({len(samples)}/20)",flush=True);del evidence,truth
    aggregate={side:{head:aggregate_confusions(matrices[side][head],names) for head,names in [("rooms",ROOM_NAMES),("icons",ICON_NAMES)]} for side in matrices}
    checks=conditions(aggregate["baseline"],aggregate["candidate"],protocol,require_gain=False)
    report={"schemaVersion":1,"partition":"holdout","generatedAtUtc":datetime.now(timezone.utc).isoformat(),"imageCount":20,
        "manifestSha256":sha256_file(directory/"manifest.json"),"protocolSha256":sha256_file(directory/"protocol.json"),"selectionSha256":sha256_file(directory/"selection.json"),
        "developmentManifestSha256":selection["manifestSha256"],"testPlanSha256":selection["testPlanSha256"],"developmentReportSha256":selection["developmentReportSha256"],
        "developmentReuse":selection["developmentReuse"],"sourceSha256":source_hashes(),"sourceHashFormat":"Python canonical LF",
        "profile":profile,"checkpointSha256":samples[0]["evidenceBinding"]["checkpointSha256"],"baseline":{"aggregate":aggregate["baseline"]},"candidate":{"aggregate":aggregate["candidate"]},"samples":samples,
        "paired":{label:paired_delta(matrices["baseline"][head],matrices["candidate"][head]) for head,label in [("rooms","wall"),("icons","door")]},
        "promotion":{"eligible":all(checks.values()),"conditions":checks,"scope":"Third adaptively planned but newly unseen fixed test subset; not guaranteed population improvement or physical safety"},
        "runtime":{"scope":"Shared original view for baseline; three additional CNN views for candidate Wall scores. Decoder time is not complete live latency."},"environment":_environment()}
    write_json(directory/"paired_test.json",report)
    print(json.dumps({"paired":report["paired"],"promotion":report["promotion"]},indent=2),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("phase",choices=["development","test"])
    parser.add_argument("--directory",type=Path,default=DIRECTORY);parser.add_argument("--data-root",type=Path,default=ROOT/"floorplan_backend/data/evaluation")
    args=parser.parse_args();result=(development if args.phase=="development" else paired_test)(args.directory,args.data_root)
    if args.phase=="development":print(json.dumps({"profile":result["profile"],"eligible":result["eligible"]},indent=2),flush=True)


if __name__=="__main__":main()
