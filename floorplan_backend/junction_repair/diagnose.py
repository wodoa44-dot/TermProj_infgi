"""Diagnose fixed-checkpoint failures before defining a new training protocol.

Development-only diagnosis: no new training, threshold fitting or test selection.
The full sparse-path swap holds HAT, offsets, backbone and verifier constant.
"""
from copy import deepcopy
import hashlib
import inspect
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch

from ..gate_learning.data import ROOT,WORK,read,write,sha
from ..gate_learning.model import keypoint_loss
from ..single_model_ablation.study import cached,V2,utc
from ..single_model_ablation.model import make,inputs
from ..single_model_ablation.portable import load as single_load
from ..single_model_ablation.metrics import measure,aggregate
from ..adaptation_v2.features import targets
from ..adaptation_v2.artifacts import load as v2_load
from ..gate_learning.cache import to_device
from ..hawp_model import load_hawp

STUDY=ROOT/"docs/junction_repair"


def focal_parts(logits,target):
    probability=logits.sigmoid().clamp(1e-5,1-1e-5)
    positive=target>=.999
    negative=~positive
    first=-(1-probability).square()*probability.log()*positive
    second=-probability.square()*(1-probability).log()*(1-target).pow(4)*negative
    values=logits.sigmoid()[positive]
    denominator=max(1,int(positive.sum()))
    return {"positivePixels":int(positive.sum()),"negativePixels":int(negative.sum()),
        "positiveLoss":float(first.sum()/denominator),"negativeLoss":float(second.sum()/denominator),
        "positiveMeanProbability":float(values.mean()) if values.numel() else None,
        "positiveMedianProbability":float(values.median()) if values.numel() else None,
        "positivePixelsBelowClamp":int((values<=1e-5).sum()),
        "positivePixelsAtThreshold":int((values>=.5).sum())}


def raw_lines(model,tensor,width,height):
    with torch.inference_mode():
        result=model(tensor,[{"width":width,"height":height,"filename":"diagnostic"}])
    result=result[0] if isinstance(result,tuple) else result
    lines=np.empty((0,4),dtype=np.float32) if result.get("lines_pred") is None else result["lines_pred"].cpu().numpy()
    scores=np.empty(0,dtype=np.float32) if result.get("lines_score") is None else result["lines_score"].cpu().numpy()
    return lines,scores


def run(device="cuda"):
    manifest=read(V2/"manifest.json")
    samples=[s for s in manifest["samples"] if s["partition"]!="test"]
    models={"cnn_official":make("cnn_only",device).eval(),"cnn_adapted":single_load("cnn_only",device),
        "hawp_official":make("hawp_only",device).eval(),"hawp_adapted":single_load("hawp_only",device),
        "current_v2":v2_load("anchored",device),"matched_fusion":single_load("fusion",device)}
    rows=[]
    for index,sample in enumerate(samples):
        cache=cached(sample)
        truth,_=targets(sample,cache,device=device)
        target_counts={name:{"positivePixels":int((target>=.999).sum()),"max":float(target.max())}
                       for name,target in truth.items() if name in ("junction","shapeJunction")}
        values={}
        for name,model in models.items():
            mode="cnn_only" if name.startswith("cnn_") else "hawp_only" if name.startswith("hawp_") else "fusion"
            batch=to_device(cache,device) if mode=="fusion" else inputs(cache,mode,device)
            with torch.no_grad():prediction=model(batch)
            target=truth["shapeJunction" if mode=="hawp_only" else "junction"]
            values[name]=focal_parts(prediction["junctionLogits"],target)
        rows.append({"id":sample["id"],"partition":sample["partition"],"targets":target_counts,"models":values})
        if index%16==0:print({"diagnosed":index+1,"of":len(samples)},flush=True)
    # Mathematical clamp check is independent of data/model quality.
    gradient_examples=[]
    for value in (-30.,-20.,-12.,-8.,0.,8.,12.,20.,30.):
        row={"logit":value}
        for target_value in (0.,1.):
            z=torch.tensor([value],requires_grad=True)
            target=torch.tensor([target_value])
            legacy=keypoint_loss(z,target);legacy.backward()
            legacy_grad=float(z.grad)
            z=torch.tensor([value],requires_grad=True)
            p=z.sigmoid()
            stable=-(1-p).square()*torch.nn.functional.logsigmoid(z) if target_value else -p.square()*torch.nn.functional.logsigmoid(-z)
            stable.sum().backward()
            row["positive" if target_value else "negative"]={"legacyGradient":legacy_grad,"stableGradient":float(z.grad)}
        gradient_examples.append(row)
    base=load_hawp(device)
    adapted=single_load("hawp_only",device)
    variants={name:deepcopy(base).eval() for name in ("official","line_head_only","junction_head_only","both_heads")}
    variants["line_head_only"].heatmap_decoder.load_state_dict(adapted.hawp_lines.state_dict())
    variants["junction_head_only"].backbone.score[-1].heads[3].load_state_dict(adapted.hawp_junctions.state_dict())
    variants["both_heads"].heatmap_decoder.load_state_dict(adapted.hawp_lines.state_dict())
    variants["both_heads"].backbone.score[-1].heads[3].load_state_dict(adapted.hawp_junctions.state_dict())
    calls={name:0 for name in variants}
    hooks=[model.heatmap_decoder.register_forward_hook(lambda m,i,o,name=name:calls.__setitem__(name,calls[name]+1))
           for name,model in variants.items()]
    swaps=[]
    for sample in [s for s in samples if s["partition"]=="validation"]:
        cache=cached(sample);_,(rooms,_)=targets(sample,cache,device="cpu")
        image=Image.open(WORK/sample["image"]).convert("RGB")
        gray=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2GRAY)
        tensor=torch.from_numpy(cv2.resize(gray,(512,512)).copy()).float()[None,None].to(device)/255
        height,width=cache["workSize"]
        metrics={};outputs={}
        for name,model in variants.items():
            lines,scores=raw_lines(model,tensor,width,height)
            keep=lines[scores>=.05];mask=np.zeros((height,width),dtype=np.uint8)
            for line in keep:
                a,b=np.rint(line.reshape(2,2)).astype(int)
                cv2.line(mask,tuple(a),tuple(b),1,1,lineType=cv2.LINE_8)
            value=measure(mask.astype(bool),None,rooms,(height,width))
            value["keptLines"]=len(keep)
            metrics[name]=value;outputs[name]=(lines,scores)
        same=lambda first,second:all(np.array_equal(a,b) for a,b in zip(outputs[first],outputs[second]))
        swaps.append({"id":sample["id"],"metrics":metrics,
                      "officialEqualsLineOnlyBitwise":same("official","line_head_only"),
                      "junctionOnlyEqualsBothBitwise":same("junction_head_only","both_heads")})
        print({"swap":sample["id"],"C":{k:round(v["centerline"] or 0,4) for k,v in metrics.items()}},flush=True)
    for hook in hooks:hook.remove()
    summaries={}
    for name in models:
        r=[row["models"][name] for row in rows]
        total=sum(v["positivePixels"] for v in r)
        summaries[name]={"meanPositiveProbability":float(np.mean([v["positiveMeanProbability"] for v in r if v["positiveMeanProbability"] is not None])),
            "positivePixels":total,"positivePixelsBelowClamp":sum(v["positivePixelsBelowClamp"] for v in r),
            "positiveRecallAtThreshold":sum(v["positivePixelsAtThreshold"] for v in r)/max(1,total),
            "meanPositiveLoss":float(np.mean([v["positiveLoss"] for v in r])),
            "meanNegativeLoss":float(np.mean([v["negativeLoss"] for v in r]))}
    result={"generatedAtUtc":utc(),"sourceSha256":sha(__file__),"baseCommit":"4a66a5658e67f2a08398d05b240368e00f2fa73b",
        "partitions":{"train":64,"validation":16},"testImagesOrLabelsUsed":False,"targetAndLossRows":rows,
        "targetAndLossSummary":summaries,"clampGradientExamples":gradient_examples,
        "sparseHeadSwaps":{"rows":swaps,"aggregate":{name:aggregate([r["metrics"][name] for r in swaps]) for name in variants},
                          "denseDecoderForwardCalls":calls},
        "backboneForwardSource":inspect.getsource(type(base.backbone).forward),
        "findings":{"noPositiveTargetHypothesisSupported":any(row["targets"]["shapeJunction"]["positivePixels"]==0 or row["targets"]["junction"]["positivePixels"]==0 for row in rows),
                    "denseDecoderUnusedInSparseForward":all(value==0 for value in calls.values()),
                    "lineHeadCannotChangeSparseOutput":all(row["officialEqualsLineOnlyBitwise"] for row in swaps),
                    "junctionHeadExplainsCurrentSparseDelta":all(row["junctionOnlyEqualsBothBitwise"] for row in swaps)}}
    write(STUDY/"diagnosis.json",result)
    print({"findings":result["findings"],"lossSummary":summaries,"sparse":result["sparseHeadSwaps"]["aggregate"]},flush=True)


if __name__=="__main__":
    run()
