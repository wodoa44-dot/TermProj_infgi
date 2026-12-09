"""Freeze graph integration rules, then select only with the same validation16."""
import argparse
from copy import deepcopy
from datetime import datetime,timezone
import itertools
import subprocess
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image
from .decoder import reconstruct,vector_graph,line_mask,geometry_set
from ..wall_point_refinement.predict import make
from ..wall_point_refinement.study import ROOT,WORK,read,write,sha,cached,V2
from ..gate_learning.cache import to_device,apply_prediction,final_decode,unpack_evidence
from ..adaptation_v2.features import targets
from ..junction_repair.metrics import junctions
from ..single_model_ablation.metrics import measure,heatmap_points
from ..structure_metrics import assess_masks,match_points

STUDY=ROOT/"docs/wall_graph_integration"
OUTPUT=WORK/"cache/wall_graph_integration"
SOURCE=["floorplan_backend/wall_graph_integration/"+f for f in ["decoder.py","study.py"]]


def utc():return datetime.now(timezone.utc).isoformat()


def profile_id(profile):
    return "a"+str(profile["alpha"])+"_"+profile["scope"]+"_"+profile["guard"]


def prepare():
    path=STUDY/"protocol.json"
    if path.exists():return protocol()
    profiles=[{"alpha":alpha,"scope":scope,"guard":guard} for alpha,scope,guard in itertools.product(
        [.5,1.],["all","wall"],["none","ink_confidence","add_only"])]
    tracked=subprocess.check_output(["git","ls-files"],cwd=ROOT).decode().splitlines()
    record={"frozenAtUtc":utc(),"baseCommit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT).decode().strip(),
        "sources":{f:sha(ROOT/f) for f in SOURCE},"preserved":{f:sha(ROOT/f) for f in tracked if f!="README.md"},
        "manifestSha256":sha(V2/"manifest.json"),"pointSelectionSha256":sha(ROOT/"docs/wall_point_refinement/selection.json"),
        "profiles":profiles,"neuralTraining":False,
        "neuralModel":"Unchanged selected wall_point_refinement fusion_scaled_keep epoch4 and frozen v2 wall expert",
        "projection":"Keep official13-channel logit offsets; replace their maximum with the refined binary logit. Blend with old decoder hints by alpha0.5/1. Wall scope is a3-work-pixel dilation of predicted v2 wall, not truth.",
        "wallGuards":"none; ink_confidence allows add with3x3 nearby v2 probability>=0.6 and image ink<200, remove only v2 probability<=0.35 and image gray>=220; add_only disables removal. Exact predicted openings and Railing protected.",
        "vectorGraph":"Original typed graph and original wall repair run on the new input. Final vectors are clipped to3x3 final wall support and split at3x3 protected openings; native work-coordinate edges >=2 pixels.",
        "selection":"Feasible: mean validation Wall IoU>=locked reference, exact icon preservation, no new wall inside predicted openings, direct neural point arrays unchanged, graph centerline F1>=reference, changed edge geometry on at least1 scan. Rank0.6 graph centerline F1+0.4 explicit graph-node F1; then Wall IoU; declared order breaks ties.",
        "metrics":"Same original-resolution Wall IoU and common mask scorer. Neural point NMS3 at0.5 unchanged. New explicit graph:1px edge raster scored by the same skeleton scorer; all connected vector nodes matched to SVG junction truth in128 coordinates at1%diagonal.",
        "counterfactuals":"After freeze compare locked graph, matched official-prior graph, raw refined graph, selected graph, zero graph input and shifted graph input. Zero/shift are interventions, not model accuracies.",
        "partitions":"Same validation16 only for selection; reused test20 and original3 diagnostic after selection.",
        "testUsedForSelection":False,"defaultAppChanged":False,
        "limits":["No new neural training or improved typed-classification claim.","Graph-node F1 differs from direct heatmap F1 and mask-derived skeleton junction F1.","One reused cohort, one existing training seed; no unseen-population claim."]}
    write(path,record);return record


def protocol():
    record=read(STUDY/"protocol.json")
    for section in ["sources","preserved"]:
        for path,digest in record[section].items():
            if sha(ROOT/path)!=digest:raise ValueError("Preserved/bound file changed: "+path)
    if sha(V2/"manifest.json")!=record["manifestSha256"]:raise ValueError("Changed cohort")
    if sha(ROOT/"docs/wall_point_refinement/selection.json")!=record["pointSelectionSha256"]:raise ValueError("Changed point model")
    return record


def reference_decode(cache,output,image):
    prediction={"wallLogits":output["wallLogits"],"junctionLogits":output["geometryJunctionLogits"]}
    result=final_decode(apply_prediction(cache,prediction),image)
    graph=deepcopy(result["graph"]);graph.update(vector_graph(graph,result["room_mask"],result["icon_mask"]))
    result["graph"]=graph
    return result


def metrics(result,cache,rooms,icons,truth):
    evidence=unpack_evidence(cache["evidence"])
    measured=assess_masks(result["room_mask"],result["icon_mask"],rooms,icons,evidence["metadata"]["workSize"],evidence)
    graph=result["graph"];mask=line_mask(graph)
    explicit=measure(mask,None,rooms,cache["workSize"])
    height,width=cache["workSize"]
    points=np.asarray([n["point"] for n in graph["nodes"]],float).reshape(-1,2)*np.array([128/width,128/height])
    node_score=match_points(points,heatmap_points(truth["shapeJunction"]),np.hypot(128,128)*.01)[1]
    return {"wallIoU":measured["wallIoU"],"maskCenterlineF1":measured["structure"]["0.01"]["centerline"]["f1"],
        "maskSkeletonJunctionF1":measured["structure"]["0.01"]["junctions"]["f1"],
        "graphCenterlineF1":explicit["centerline"],"graphNodeF1":node_score["f1"],
        "graphNodeDetails":node_score,"graphNodes":len(graph["nodes"]),"graphEdges":len(graph["edges"]),
        "openingMasksUnchanged":measured["doorAndWindowMasksUnchanged"],
        "newWallInPredictedOpenings":measured["newWallPixelsInsidePredictedOpenings"]}


def average(rows):
    keys=["wallIoU","maskCenterlineF1","maskSkeletonJunctionF1","graphCenterlineF1","graphNodeF1","graphNodes","graphEdges"]
    return {key:float(np.mean([r[key] for r in rows if r.get(key) is not None]))
        if any(r.get(key) is not None for r in rows) else None for key in keys}


def calibrate(device="cuda"):
    config=protocol();destination=STUDY/"selection.json"
    if destination.exists():raise ValueError("Preserve frozen graph selection")
    model=make(device).eval();profiles=config["profiles"]
    rows=[];summary={profile_id(p):[] for p in profiles}
    for sample in read(V2/"manifest.json")["samples"]:
        if sample["partition"]!="validation":continue
        cache=cached(sample);image=Image.open(WORK/sample["image"]).convert("RGB")
        truth,(rooms,icons)=targets(sample,cache,device="cpu")
        with torch.inference_mode():output=model(to_device(cache,device))
        before=output["junctionLogits"].detach().clone()
        reference=reference_decode(cache,output,image);ref_score=metrics(reference,cache,rooms,icons,truth)
        point=junctions(output,truth)
        per_profile={}
        for profile in profiles:
            result,prediction=reconstruct(cache,output,image,profile,reference=reference)
            value=metrics(result,cache,rooms,icons,truth)
            value.update(changedEdgeGeometry=bool(geometry_set(result["graph"])!=geometry_set(reference["graph"])),
              changedRoomPixels=int(np.count_nonzero(result["room_mask"]!=reference["room_mask"])),
              rawRoomChanges=result["graph"]["integration"]["rawCandidateRoomPixelChanges"])
            if not torch.equal(before,output["junctionLogits"]):raise ValueError("Neural point output mutated")
            summary[profile_id(profile)].append(value);per_profile[profile_id(profile)]=value
        rows.append({"id":sample["id"],"reference":ref_score,"neuralPoint":point["native"],"profiles":per_profile})
        print({"validation":sample["id"],"done":len(rows),"profiles":len(profiles)},flush=True)
    reference=average([r["reference"] for r in rows]);candidates=[]
    for index,profile in enumerate(profiles):
        values=summary[profile_id(profile)];aggregate=average(values)
        feasible=(aggregate["wallIoU"]>=reference["wallIoU"]-1e-12
            and aggregate["graphCenterlineF1"]>=reference["graphCenterlineF1"]-1e-12
            and all(v["openingMasksUnchanged"] and v["newWallInPredictedOpenings"]==0 for v in values)
            and any(v["changedEdgeGeometry"] for v in values))
        score=.6*(aggregate["graphCenterlineF1"] or 0)+.4*(aggregate["graphNodeF1"] or 0)
        candidates.append({"profile":profile,"aggregate":aggregate,"feasible":feasible,"score":score,
            "changedGraphCases":sum(v["changedEdgeGeometry"] for v in values),
            "changedWallCases":sum(v["changedRoomPixels"]>0 for v in values),"order":index})
    write(STUDY/"validation_search.json",{"generatedAtUtc":utc(),"protocolSha256":sha(STUDY/"protocol.json"),
        "sourceSha256":{f:sha(ROOT/f) for f in SOURCE},"reference":reference,"rows":rows,"candidates":candidates})
    eligible=[r for r in candidates if r["feasible"]]
    if not eligible:raise ValueError("No validation-feasible active graph integration; preserve every rejected profile")
    chosen=max(eligible,key=lambda r:(r["score"],r["aggregate"]["wallIoU"],-r["order"]))
    result={"frozenAtUtc":utc(),"protocolSha256":sha(STUDY/"protocol.json"),"searchSha256":sha(STUDY/"validation_search.json"),
       "selected":chosen,"reference":reference,"testUsed":False,"neuralWeightsChanged":False}
    write(destination,result);protocol()
    print({"selected":chosen,"reference":reference},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("action",choices=["prepare","calibrate"])
    parser.add_argument("--device",default="cuda");args=parser.parse_args()
    if args.action=="prepare":print(prepare())
    else:calibrate(args.device)
