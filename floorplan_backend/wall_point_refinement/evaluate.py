"""Frozen benchmark inference: exact wall equality and independently scored points."""
import argparse
import cv2
import numpy as np
from PIL import Image
import torch
from .model import PointRefiner,SplitModel,prior_logits
from .study import ROOT,WORK,STUDY,ASSETS,OUTPUT,ARMS,V2,read,write,sha,utc,protocol,load,cached,thin,move
from ..adaptation_v2.artifacts import load as wall_load
from ..adaptation_v2.features import targets
from ..adaptation_v2.diagnose import CACHE as DEMOS
from ..gate_learning.cache import to_device,apply_prediction,final_decode,unpack_evidence
from ..structure_metrics import assess_masks
from ..junction_repair.metrics import junctions
from ..junction_repair.evaluate import paired

OLD=ROOT/"docs/junction_repair"
OLD_OUTPUT=WORK/"cache/junction_repair"


def decode(cache,prediction,image,rooms,icons):
    evidence=unpack_evidence(cache["evidence"])
    result=final_decode(apply_prediction(cache,prediction),image)
    score=assess_masks(result["room_mask"],result["icon_mask"],rooms,icons,
        evidence["metadata"]["workSize"],evidence)
    metric={"centerline":score["structure"]["0.01"]["centerline"]["f1"],
       "junction":score["structure"]["0.01"]["junctions"]["f1"],"wallIoU":score["wallIoU"],
       "doorMasksUnchanged":score["doorAndWindowMasksUnchanged"],
       "newWallInPredictedOpenings":score["newWallPixelsInsidePredictedOpenings"]}
    return metric,result


def raster(result,size):
    return cv2.resize(np.isin(result["room_mask"],(2,8)).astype("uint8"),size[::-1],
        interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)


def average(rows):
    keys=["centerline","junction","wallIoU","nativeJunctionF1","resampledJunctionF1"]
    return {key:float(np.mean([r[key] for r in rows if r.get(key) is not None]))
            if any(r.get(key) is not None for r in rows) else None for key in keys}


def run(device="cuda"):
    protocol();selection=read(STUDY/"selection.json");selection_sha=sha(STUDY/"selection.json")
    if selection["protocolSha256"]!=sha(STUDY/"protocol.json"):raise ValueError("Changed selection")
    chosen=selection["selected"]["name"]
    experts={name:load(name,device) for name in ARMS}
    reference=wall_load("anchored",device).requires_grad_(False).eval()
    split=SplitModel(reference,experts[chosen]).eval()
    prior=PointRefiner("affine").to(device).eval()
    old=read(OLD/"results.json")
    manifest={s["id"]:s for s in read(V2/"manifest.json")["samples"]}
    demos={s["id"]:s for s in read(OLD/"demo_truth_manifest.json")["rows"]}
    groups={}
    for group,previous in old["groups"].items():
        folder=OUTPUT/group;folder.mkdir(parents=True,exist_ok=True);rows=[]
        for original in previous["rows"]:
            sample=manifest.get(original["id"]) if group=="fixedTest20" else None
            path=WORK/original["imagePath"];image=Image.open(path).convert("RGB")
            if sha(path)!=original["imageSha256"]:raise ValueError("Changed evaluation image")
            if sample:
                cache=cached(sample);truth,(rooms,icons)=targets(sample,cache,device="cpu",allow_test=True)
            else:
                cache=torch.load(DEMOS/(original["id"]+".pt"),map_location="cpu",weights_only=True)
                target_sample={"partition":"diagnostic","labels":demos[original["id"]]["labels"],
                    "labelsSha256":demos[original["id"]]["labelsSha256"],"imageSize":demos[original["id"]]["imageSize"]}
                truth,(rooms,icons)=targets(target_sample,cache,device="cpu")
            batch=to_device(cache,device)
            with torch.inference_mode():wall_prediction=reference(batch);selected_output=split(batch)
            wall_logit_diff=float((selected_output["wallLogits"]-wall_prediction["wallLogits"]).abs().max())
            hint_diff=float((selected_output["geometryJunctionLogits"]-wall_prediction["junctionLogits"]).abs().max())
            ref_metric,ref_decoded=decode(cache,wall_prediction,image,rooms,icons)
            new_metric,new_decoded=decode(cache,split.geometry_prediction(selected_output),image,rooms,icons)
            room_diff=int(np.count_nonzero(ref_decoded["room_mask"]!=new_decoded["room_mask"]))
            icon_diff=int(np.count_nonzero(ref_decoded["icon_mask"]!=new_decoded["icon_mask"]))
            mask=raster(new_decoded,tuple(cache["workSize"]))
            with np.load(OLD_OUTPUT/group/(original["id"]+"_current_v2.npz"),allow_pickle=False) as previous_arrays:
                old_mask_diff=int(np.count_nonzero(mask!=previous_arrays["final"]))
            if wall_logit_diff or hint_diff or room_diff or icon_diff or old_mask_diff:raise ValueError("Wall expert was not preserved")
            old_wall=original["arms"]["current_v2"]["final"]["wallIoU"]
            if abs(new_metric["wallIoU"]-old_wall)>1e-12:raise ValueError("Changed wall IoU")
            arms={}
            for name in ["pretrained_system","current_v2","fusion_retained"]:
                source=original["arms"][name]
                arms[name]={stage:{key:value for key,value in source[stage].items() if key!="details"} for stage in ["raw","final"]}
                arms[name]["point"]=source["point"]
            for name,expert in {"wall_locked_official":prior,**experts}.items():
                with torch.inference_mode():prediction=expert(move(thin(cache),device))
                point=junctions(prediction,truth)
                metric={**new_metric,"nativeJunctionF1":point["native"]["f1"],
                    "resampledJunctionF1":point["resampled128"]["f1"]}
                raw={**original["arms"]["current_v2"]["raw"],
                     "nativeJunctionF1":point["native"]["f1"],"resampledJunctionF1":point["resampled128"]["f1"]}
                raw.pop("details",None)
                arms[name]={"raw":raw,"final":metric,"point":point}
                probability=prediction["junctionLogits"].sigmoid().amax(1)[0].detach().cpu().numpy()
                np.savez_compressed(folder/(original["id"]+"_"+name+".npz"),final=mask,
                    probability=probability)
            if arms["wall_locked_official"]["point"]["native"]!=arms["pretrained_system"]["point"]["native"]:
                raise ValueError("Official point prior metric mismatch")
            checks={"wallLogitMaxDifference":wall_logit_diff,"geometryHintMaxDifference":hint_diff,
                "roomPixelDifferences":room_diff,"iconPixelDifferences":icon_diff,
                "previousReleasedStructureDifferences":old_mask_diff}
            rows.append({key:original[key] for key in ["id","imagePath","imageSha256","labelsSha256","workSize"]}|
                {"arms":arms,"wallEquality":checks})
            print({"group":group,"id":original["id"],"officialF1":arms["pretrained_system"]["point"]["native"]["f1"],
                "selectedF1":arms[chosen]["point"]["native"]["f1"],"wallIoU":new_metric["wallIoU"],"wallPixelDifferences":room_diff},flush=True)
        aggregate={name:{stage:average([r["arms"][name][stage] for r in rows]) for stage in ["raw","final"]} for name in rows[0]["arms"]}
        pairs=[(chosen,"pretrained_system"),(chosen,"current_v2"),(chosen,"fusion_retained"),(chosen,"wall_locked_official")]
        groups[group]={"rows":rows,"aggregate":aggregate,
           "paired":{a+"_vs_"+b:{"final":{key:paired(rows,a,b,"final",key) for key in [
               "centerline","junction","wallIoU","nativeJunctionF1"]}} for a,b in pairs}}
    result={"generatedAtUtc":utc(),"selectionSha256":selection_sha,"protocolSha256":sha(STUDY/"protocol.json"),
      "evaluationSourceSha256":sha(__file__),"selectedModel":chosen,"groups":groups,
      "oldResultsSha256":sha(OLD/"results.json"),"wallExpert":"Frozen current v2 anchored, including decoder hints",
      "pointScope":"Binary junction detection, native NMS3 at0.5 then normalized128 one-to-one matching. Same primary metric as prior study. Resampling diagnostics retained.",
      "geometryScope":"Selected split model actually decoded on every scan; original room/icon pixels and work structure checked. Other point variants share exactly this immutable geometry.",
      "testScope":"Reused test20 and already-observed original3; no selection or tuning on either.",
      "allWallsIdentical":True,"defaultAppChanged":False,"preservedFiles":len(protocol()["preserved"])}
    if sha(STUDY/"selection.json")!=selection_sha:raise ValueError("Selection changed during inference")
    write(STUDY/"results.json",result)
    print({"finished":"evaluation","selected":chosen,"test20":groups["fixedTest20"]["aggregate"][chosen],
           "official":groups["fixedTest20"]["aggregate"]["pretrained_system"]},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--device",default="cuda")
    run(parser.parse_args().device)
