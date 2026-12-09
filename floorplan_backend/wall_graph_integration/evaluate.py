"""Same-cohort graph integration with frozen neurons and causal input controls."""
import argparse
from copy import deepcopy
import cv2,numpy as np,torch
from PIL import Image
from .decoder import reconstruct,line_mask,geometry_set
from .study import ROOT,WORK,STUDY,OUTPUT,V2,read,write,sha,utc,protocol,make,cached,reference_decode,metrics,average
from ..gate_learning.cache import to_device
from ..adaptation_v2.features import targets
from ..adaptation_v2.diagnose import CACHE as DEMOS
from ..junction_repair.metrics import junctions


def paired(rows,first,second,key):
    values=np.asarray([r["arms"][first]["metrics"][key]-r["arms"][second]["metrics"][key] for r in rows],float)
    rng=np.random.default_rng(2039)
    draws=values[rng.integers(0,len(values),(2000,len(values)))].mean(1)
    return {"difference":float(values.mean()),"wins":int((values>1e-12).sum()),
        "ties":int((abs(values)<=1e-12).sum()),"losses":int((values < -1e-12).sum()),
        "pairedBootstrap95":np.quantile(draws,[.025,.975]).tolist()}


def physical_checks(result):
    graph=result["graph"];height,width=graph["workSize"]["height"],graph["workSize"]["width"]
    mask=line_mask(graph)
    opening=cv2.resize(np.isin(result["icon_mask"],(1,2)).astype("uint8"),(width,height),interpolation=cv2.INTER_NEAREST_EXACT)
    opening=cv2.dilate(opening,np.ones((3,3),np.uint8)).astype(bool)
    support=cv2.resize(np.isin(result["room_mask"],(2,8)).astype("uint8"),(width,height),interpolation=cv2.INTER_NEAREST_EXACT)
    support=cv2.dilate(support,np.ones((3,3),np.uint8)).astype(bool)
    return {"edgePixelsInsideProtectedOpenings":int((mask&opening).sum()),
       "edgePixelsOutsideWallSupport":int((mask&~support).sum()),
       "nodeDegreeCountsValid":sum(n["degree"] for n in graph["nodes"])==2*len(graph["edges"])}


def run(device="cuda"):
    protocol();selection=read(STUDY/"selection.json");selection_sha=sha(STUDY/"selection.json")
    if selection["protocolSha256"]!=sha(STUDY/"protocol.json"):raise ValueError("Changed graph selection")
    chosen=selection["selected"]["profile"]
    old=read(ROOT/"docs/wall_point_refinement/results.json")
    original_truth={r["id"]:r for r in read(ROOT/"docs/junction_repair/demo_truth_manifest.json")["rows"]}
    samples={s["id"]:s for s in read(V2/"manifest.json")["samples"]}
    model=make(device).eval();groups={}
    plans={
      "official_matched":(chosen,"official"),
      "refined_raw":({"alpha":1.,"scope":"all","guard":"none"},"refined"),
      "integrated":(chosen,"refined"),"zero_input":(chosen,"zero"),"shifted_input":(chosen,"shifted")}
    for group,previous in old["groups"].items():
        rows=[];folder=OUTPUT/group;folder.mkdir(parents=True,exist_ok=True)
        for original in previous["rows"]:
            path=WORK/original["imagePath"]
            if sha(path)!=original["imageSha256"]:raise ValueError("Changed scan")
            image=Image.open(path).convert("RGB")
            if group=="fixedTest20":
                sample=samples[original["id"]];cache=cached(sample)
            else:
                info=original_truth[original["id"]]
                sample={"partition":"diagnostic","labels":info["labels"],"labelsSha256":info["labelsSha256"],"imageSize":info["imageSize"]}
                cache=torch.load(DEMOS/(original["id"]+".pt"),map_location="cpu",weights_only=True)
            truth,(rooms,icons)=targets(sample,cache,device="cpu",allow_test=group=="fixedTest20")
            with torch.inference_mode():output=model(to_device(cache,device))
            probability=output["junctionLogits"].sigmoid()[0,0].detach().cpu().numpy()
            old_path=WORK/"cache/wall_point_refinement"/group/(original["id"]+"_"+old["selectedModel"]+".npz")
            with np.load(old_path,allow_pickle=False) as reference_point:
                error=float(abs(probability-reference_point["probability"]).max())
            if error:raise ValueError("Previously selected neural point probabilities changed")
            point=junctions(output,truth)
            if point["native"]!=original["arms"][old["selectedModel"]]["point"]["native"]:
                raise ValueError("Changed direct neural point score")
            reference=reference_decode(cache,output,image)
            outputs={"locked":reference};input_maps={"locked":output["geometryJunctionLogits"]}
            for name,(profile,source) in plans.items():
                result,prediction=reconstruct(cache,output,image,profile,source,reference)
                outputs[name]=result;input_maps[name]=prediction["junctionLogits"]
            arms={}
            for name,result in outputs.items():
                value=metrics(result,cache,rooms,icons,truth)
                checks=physical_checks(result)
                if checks["edgePixelsInsideProtectedOpenings"] or checks["edgePixelsOutsideWallSupport"] or not checks["nodeDegreeCountsValid"]:
                    raise ValueError("Exported graph violates physical support: "+str((original["id"],name,checks)))
                h,w=cache["workSize"]
                wall=cv2.resize(np.isin(result["room_mask"],(2,8)).astype("uint8"),(w,h),interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
                graph_input=input_maps[name].sigmoid().amax(1)[0].detach().cpu().numpy()
                np.savez_compressed(folder/(original["id"]+"_"+name+".npz"),rooms=result["room_mask"],icons=result["icon_mask"],
                   final=wall,graph=line_mask(result["graph"]),graphInput=graph_input)
                write(folder/(original["id"]+"_"+name+"_graph.json"),result["graph"])
                arms[name]={"metrics":value,"graph":result["graph"],
                    "roomPixelChangesVsLocked":int(np.count_nonzero(result["room_mask"]!=reference["room_mask"])),
                    "changedEdgeGeometryVsLocked":len(geometry_set(result["graph"])^geometry_set(reference["graph"])),
                    "physicalChecks":checks}
            causal={name:{"changedEdgeGeometry":len(geometry_set(outputs["integrated"]["graph"])^geometry_set(outputs[name]["graph"])),
                "changedRoomPixels":int(np.count_nonzero(outputs["integrated"]["room_mask"]!=outputs[name]["room_mask"]))}
                for name in ["locked","official_matched","zero_input","shifted_input"]}
            rows.append({key:original[key] for key in ["id","imagePath","imageSha256","labelsSha256","workSize"]}|
                {"neuralPoint":point,"pointProbabilityMaxDifference":error,"arms":arms,"causal":causal})
            np.savez_compressed(folder/(original["id"]+"_point.npz"),probability=probability)
            print({"group":group,"id":original["id"],"wallBefore":arms["locked"]["metrics"]["wallIoU"],
                "wallAfter":arms["integrated"]["metrics"]["wallIoU"],"graphEdgesBefore":arms["locked"]["metrics"]["graphEdges"],
                "graphEdgesAfter":arms["integrated"]["metrics"]["graphEdges"],"causal":causal},flush=True)
        aggregate={name:average([r["arms"][name]["metrics"] for r in rows]) for name in outputs}
        groups[group]={"rows":rows,"aggregate":aggregate,
            "neuralPointF1":float(np.mean([r["neuralPoint"]["native"]["f1"] for r in rows])),
            "paired":{other:{key:paired(rows,"integrated",other,key) for key in [
               "wallIoU","maskCenterlineF1","maskSkeletonJunctionF1","graphCenterlineF1","graphNodeF1"]}
               for other in ["locked","official_matched","refined_raw"]},
            "causalChangedCases":{name:sum(r["causal"][name]["changedEdgeGeometry"]>0 for r in rows)
               for name in ["locked","official_matched","zero_input","shifted_input"]}}
    result={"generatedAtUtc":utc(),"selectedProfile":chosen,"selectionSha256":selection_sha,
        "protocolSha256":sha(STUDY/"protocol.json"),"evaluationSourceSha256":sha(__file__),
        "oldPointResultsSha256":sha(ROOT/"docs/wall_point_refinement/results.json"),"groups":groups,
        "neuralWeightsChanged":False,"allNeuralProbabilitiesBitwiseUnchanged":True,
        "scope":"Actual same decoder input replacement, wall repair and opening-safe connected vector graph export. Reused test20 and original3; zero/shift are causal graph-input interventions, not trained models.",
        "pointMetric":"Unchanged native NMS3>=0.5, normalized128 coordinates,1%diagonal one-to-one match.",
        "graphMetric":"Explicit edge-raster centerline F1 and connected vector-node F1. These differ from raster-wall skeleton junctions and direct heatmap detections.",
        "historicalFilesUnchanged":len(protocol()["preserved"])}
    if sha(STUDY/"selection.json")!=selection_sha:raise ValueError("Selection changed during benchmark")
    write(STUDY/"results.json",result)
    print({"finished":"evaluation","test20":groups["fixedTest20"]["aggregate"],
           "nativePointF1":groups["fixedTest20"]["neuralPointF1"]},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--device",default="cuda")
    run(parser.parse_args().device)
