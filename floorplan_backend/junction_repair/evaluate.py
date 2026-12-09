"""Frozen before/after evaluation with independent point truth and both output stages."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
from .study import ROOT,WORK,STUDY,ASSETS,OUTPUT,ARMS,read,write,sha,utc,protocol,load,cached,V2
from .metrics import junctions,average
from .inference import sparse_model,image_tensor,verified_lines,line_support,rescore,line_mask
from ..single_model_ablation.model import make,inputs,raster
from ..single_model_ablation.portable import load as old_load
from ..single_model_ablation.metrics import measure
from ..gate_learning.cache import to_device,apply_prediction,final_decode,unpack_evidence
from ..gate_learning.learned import load as v1_load
from ..adaptation_v2.artifacts import load as v2_load
from ..adaptation_v2.features import targets
from ..adaptation_v2.diagnose import CACHE as DIAGNOSTIC
from ..structure_metrics import assess_masks


def mixed_model(record,device):
    path=ROOT/record["path"]
    if sha(path)!=record["sha256"]:raise ValueError("Changed mixed-head weights")
    model=make("hawp_only",device);state=model.state_dict()
    with np.load(path,allow_pickle=False) as values:
        for key in values.files:
            field=key.split("::",1)[1];delta=torch.from_numpy(values[key].copy()).to(device)
            state[field]=(state[field].to(delta.dtype)+delta).to(state[field].dtype)
    model.load_state_dict(state,strict=True)
    return model.eval()


def final_fusion(cache,prediction,image,rooms,icons,baseline=False):
    evidence=unpack_evidence(cache["evidence"])
    if baseline:decoded=unpack_evidence(cache["baselineDecoded"])
    else:decoded=final_decode(apply_prediction(cache,prediction),image)
    values=assess_masks(decoded["room_mask"],decoded["icon_mask"],rooms,icons,
                        evidence["metadata"]["workSize"],evidence)
    metric={"centerline":values["structure"]["0.01"]["centerline"]["f1"],
            "junction":values["structure"]["0.01"]["junctions"]["f1"],"wallIoU":values["wallIoU"],
            "doorMasksUnchanged":values["doorAndWindowMasksUnchanged"],
            "newWallInPredictedOpenings":values["newWallPixelsInsidePredictedOpenings"],
            "details":values}
    height,width=cache["workSize"]
    mask=cv2.resize(np.isin(decoded["room_mask"],(2,8)).astype("uint8"),(width,height),interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
    return metric,mask


def paired(rows,first,second,stage,metric):
    values=[r["arms"][first][stage][metric]-r["arms"][second][stage][metric] for r in rows
            if r["arms"][first][stage].get(metric) is not None and r["arms"][second][stage].get(metric) is not None]
    if not values:return None
    delta=np.asarray(values);rng=np.random.default_rng(2039)
    draws=delta[rng.integers(0,len(delta),(2000,len(delta)))].mean(1)
    return {"difference":float(delta.mean()),"wins":int((delta>1e-9).sum()),"ties":int((abs(delta)<=1e-9).sum()),
            "losses":int((delta < -1e-9).sum()),"pairedBootstrap95":np.quantile(draws,[.025,.975]).tolist()}


def run(device="cuda"):
    protocol()
    selection=read(STUDY/"selection.json")
    if selection["trainingProtocolSha256"]!=sha(STUDY/"protocol.json"):raise ValueError("Changed selection")
    selection_sha=sha(STUDY/"selection.json")
    models={"hawp_official":make("hawp_only",device).eval(),"hawp_previous":old_load("hawp_only",device),
            "pretrained_system":None,"v1_joint":v1_load("joint",device),
            "v2_control":v2_load("data_aligned",device),"current_v2":v2_load("anchored",device),
            "previous_fusion":old_load("fusion",device)}
    for family,conditions in ARMS.items():
        for condition in conditions:models[family+"_"+condition]=load(family+"_"+condition,device)
    models["old_integrated"]=old_load("hawp_only",device)
    models["repaired_integrated"]=mixed_model(selection["mixedHeadArtifact"],device)
    family={name:"hawp" if name.startswith("hawp_") or name.endswith("_integrated") else "fusion" for name in models}
    detectors={}
    configs={}
    for name,model in models.items():
        if family[name]!="hawp":continue
        if name.endswith("_integrated"):
            source="old_hawp" if name=="old_integrated" else "repaired_hawp"
            configs[name]=selection["decoderCalibration"][source]["selected"]
        else:configs[name]={"alpha":1.,"exponent":0.,"radius512":0}
        detectors[name]=sparse_model(model,device,configs[name]["alpha"])
    groups={}
    tests=[s for s in read(V2/"manifest.json")["samples"] if s["partition"]=="test"]
    demos=read(ROOT/"dist/data/floorplans.json")["samples"]
    demo_truth={s["id"]:s for s in read(STUDY/"demo_truth_manifest.json")["rows"]}
    for group,samples in [("fixedTest20",tests),("diagnostic3",demos)]:
        rows=[];folder=OUTPUT/group;folder.mkdir(parents=True,exist_ok=True)
        for sample in samples:
            if group=="fixedTest20":
                path=WORK/sample["image"];cache=cached(sample);target_sample=sample
            else:
                path=ROOT/"dist"/sample["image"]
                cache=torch.load(DIAGNOSTIC/(sample["id"]+".pt"),map_location="cpu",weights_only=True)
                if cache["diagnosticImageSha256"]!=sha(path):raise ValueError("Changed diagnostic input")
                target_sample={"partition":"diagnostic",**demo_truth[sample["id"]]}
            truth,(rooms,icons)=targets(target_sample,cache,device="cpu",allow_test=True)
            image=Image.open(path).convert("RGB")
            tensor=image_tensor(path,device)
            height,width=cache["workSize"]
            gt_mask=cv2.resize(np.isin(rooms,(2,8)).astype("uint8"),(width,height),interpolation=cv2.INTER_NEAREST_EXACT)
            np.savez_compressed(folder/(sample["id"]+"_truth.npz"),structure=gt_mask,
                                point=truth["shapeJunction"].numpy()[0,0])
            arms={}
            for name,model in models.items():
                if family[name]=="hawp":
                    with torch.no_grad():prediction=model(inputs(cache,"hawp_only",device))
                    lines,scores=verified_lines(detectors[name],tensor,cache["workSize"])
                    settings=configs[name]
                    support=line_support(prediction["lineLogits"].sigmoid(),lines,cache["workSize"],settings["radius512"])
                    adjusted=rescore(scores,support,settings["exponent"])
                    final_mask=line_mask(lines,adjusted,cache["workSize"])
                    final=measure(final_mask,None,rooms,cache["workSize"])
                    raw_mask,_=raster(prediction,cache,"hawp_only")
                    raw=measure(raw_mask,None,rooms,cache["workSize"])
                    point=junctions(prediction,truth)
                    with torch.no_grad():
                        proposal_logits=detectors[name].backbone.score[-1].heads[3](cache["hawpFeatures"].to(device))
                    proposal={"junctionLogits":proposal_logits[:,1:2]-proposal_logits[:,:1]}
                    proposal_point=junctions(proposal,truth)
                    final.update(returnedVerifiedCandidates=len(lines),acceptedVerifiedLines=int((adjusted>=.05).sum()),
                                 meanLearnedSupport=float(support.mean()) if len(support) else None)
                else:
                    if model is None:
                        prediction={"wallLogits":cache["baseWallMargin"].to(device),"junctionLogits":cache["baseJunctionLogits"].to(device)}
                    else:
                        with torch.no_grad():prediction=model(to_device(cache,device))
                    raw_mask,raw_wall=raster(prediction,cache,"fusion")
                    raw=measure(raw_mask,raw_wall,rooms,cache["workSize"])
                    final,final_mask=final_fusion(cache,prediction,image,rooms,icons,baseline=model is None)
                    point=junctions(prediction,truth);proposal_point=point;proposal=prediction
                for value in (raw,final):
                    value.update(nativeJunctionF1=point["native"]["f1"],resampledJunctionF1=point["resampled128"]["f1"],
                                 proposalJunctionF1=proposal_point["native"]["f1"])
                arms[name]={"raw":raw,"final":final,"point":point,"proposalPoint":proposal_point}
                probability=prediction["junctionLogits"].sigmoid().amax(1)[0].detach().cpu().numpy()
                proposal_probability=proposal["junctionLogits"].sigmoid().amax(1)[0].detach().cpu().numpy()
                np.savez_compressed(folder/(sample["id"]+"_"+name+".npz"),raw=raw_mask,final=final_mask,
                                    probability=probability,proposalProbability=proposal_probability)
            rows.append({"id":sample["id"],"imagePath":str(path.relative_to(WORK)),"imageSha256":sha(path),
                         "workSize":list(cache["workSize"]),"labelsSha256":target_sample["labelsSha256"],"arms":arms})
            print({"group":group,"id":sample["id"],"finalC":{k:round(v["final"]["centerline"] or 0,4) for k,v in arms.items()},
                   "nativePoint":{k:round(v["final"]["nativeJunctionF1"] or 0,4) for k,v in arms.items()}},flush=True)
        aggregate={name:{stage:average([r["arms"][name][stage] for r in rows]) for stage in ["raw","final"]} for name in models}
        best_hawp=selection["selectedModels"]["hawp"];best_fusion=selection["selectedModels"]["fusion"]
        pairs=[(best_hawp,"hawp_previous"),(best_hawp,"hawp_legacy"),(best_fusion,"current_v2"),
               (best_fusion,"fusion_legacy"),("repaired_integrated","hawp_previous"),
               ("repaired_integrated","hawp_official"),("old_integrated","hawp_previous"),
               ("repaired_integrated","old_integrated")]
        groups[group]={"rows":rows,"aggregate":aggregate,
                       "paired":{a+"_vs_"+b:{stage:{key:paired(rows,a,b,stage,key) for key in [
                           "centerline","junction","wallIoU","nativeJunctionF1"]} for stage in ["raw","final"]} for a,b in pairs}}
    result={"generatedAtUtc":utc(),"selectionSha256":selection_sha,"sourceSha256":sha(__file__),
            "protocolSha256":sha(STUDY/"protocol.json"),"groups":groups,"modelFamilies":family,
            "selectedModels":selection["selectedModels"],"defaultAppsChanged":False,
            "historicalReferencesPreservedSha256":sha(ROOT/"docs/single_model_ablation/results.json"),
            "scope":"Fixed reused test20 and already-observed original3. All decoder/model choices use validation16 only.",
            "pointMetric":"Primary native-grid0.5 NMS, normalized-coordinate1%diagonal matching. Old128-resampled diagnostic retained.",
            "geometryMetric":"HAWP final verified lines; fusion final unchanged graph decoder. Raw track retained separately. HAWP Wall IoU unsupported/null."}
    if sha(STUDY/"selection.json")!=selection_sha:raise ValueError("Selection changed during inference")
    write(STUDY/"results.json",result);protocol()
    print({"finished":"evaluation","fixedTest20":groups["fixedTest20"]["aggregate"]},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--device",default="cuda")
    run(parser.parse_args().device)
