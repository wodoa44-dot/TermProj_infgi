"""Supplement the frozen dense-head comparison with HAWP's full sparse path.

This is a predeclared inference-path addendum, not further training or model
selection. Both variants retain the original HAT, EPD LOIAlign and MLP verifier.
Only already-trained dense/junction heads are installed in the adapted variant.
"""
from copy import deepcopy
from datetime import datetime, timezone
import cv2
import numpy as np
from PIL import Image
import torch
from .study import ROOT,WORK,STUDY,OUTPUT,read,write,sha,protocol,utc
from .portable import load
from .metrics import measure,aggregate,paired
from ..hawp_model import load_hawp


def run(device="cuda"):
    protocol()
    result=read(STUDY/"results.json")
    path=STUDY/"sparse_protocol.json"
    addon={"frozenBeforeSparseBenchmarkInference":True,"baseSelectionSha256":sha(STUDY/"selection.json"),
        "baseResultsSha256":sha(STUDY/"results.json"),"sourceSha256":sha(__file__),
        "losslessManifestSha256":sha(ROOT/"assets/single_model_ablation/lossless_manifest.json"),
        "portableLoaderSha256":sha(ROOT/"floorplan_backend/single_model_ablation/portable.py"),
        "supersedes":"Preliminary FP32-offset sparse evaluation archived privately; selected training weights unchanged.",
        "lineScoreThreshold":.05,"rasterThickness":1,"newTraining":False,
        "scope":"Exploratory full HAWP sparse-path supplement after primary dense-head evaluation. No checkpoint, threshold or decoder tuning.",
        "cnnInformationUsed":False,"trained":"Only the previously selected HAWP dense line and final-stack junction heads; HAT, offsets, EPD LOIAlign and verifier stay official."}
    if path.exists():
        if read(path)!=addon:raise ValueError("Preserve changed sparse addendum")
    else:write(path,addon)
    base=load_hawp(device)
    adapted=deepcopy(base).eval()
    trained=load("hawp_only",device)
    adapted.heatmap_decoder.load_state_dict(trained.hawp_lines.state_dict())
    adapted.backbone.score[-1].heads[3].load_state_dict(trained.hawp_junctions.state_dict())
    groups={}
    for group,record in result["groups"].items():
        rows=[]
        for row in record["rows"]:
            image_path=WORK/row["imagePath"]
            if sha(image_path)!=row["imageSha256"]:raise ValueError("Changed input")
            image=Image.open(image_path).convert("RGB")
            gray=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2GRAY)
            tensor=torch.from_numpy(cv2.resize(gray,(512,512)).copy()).float()[None,None].to(device)/255
            height,width=row["workSize"]
            if group=="fixedTest20":
                from .study import V2
                sample=next(s for s in read(V2/"manifest.json")["samples"] if s["id"]==row["id"])
                with np.load(WORK/sample["labels"],allow_pickle=False) as labels:rooms=labels["rooms"].copy()
            else:rooms=np.asarray(Image.open(ROOT/"dist/data/floorplan"/(row["id"]+"_gt_rooms.png")))
            arms={}
            for name,model in (("hawp_sparse_pretrained",base),("hawp_sparse_trained",adapted)):
                with torch.inference_mode():raw=model(tensor,[{"width":width,"height":height,"filename":row["id"]}])
                prediction=raw[0] if isinstance(raw,tuple) else raw
                lines=np.empty((0,4)) if prediction.get("lines_pred") is None else prediction["lines_pred"].detach().cpu().numpy()
                scores=np.empty(0) if prediction.get("lines_score") is None else prediction["lines_score"].detach().cpu().numpy()
                kept=lines[scores>=.05]
                mask=np.zeros((height,width),dtype=np.uint8)
                for line in kept:
                    first,second=np.rint(line.reshape(2,2)).astype(int)
                    cv2.line(mask,tuple(first),tuple(second),1,1,lineType=cv2.LINE_8)
                value=measure(mask.astype(bool),None,rooms,(height,width))
                value["heatmapJunctionF1"]=row["arms"]["hawp_pretrained" if name.endswith("pretrained") else "hawp_trained"]["heatmapJunctionF1"]
                value["verifiedLineCount"]=len(kept)
                arms[name]=value
                np.savez_compressed(OUTPUT/group/(row["id"]+"_"+name+".npz"),
                                    structure=mask,wall=np.empty((0,0),dtype="uint8"),lines=kept,scores=scores[scores>=.05])
            rows.append({"id":row["id"],"arms":arms})
            print({"group":group,"id":row["id"],"sparse":{key:{"centerline":v["centerline"],"junction":v["junction"],"lines":v["verifiedLineCount"]} for key,v in arms.items()}},flush=True)
        groups[group]={"rows":rows,"aggregate":{name:aggregate([r["arms"][name] for r in rows]) for name in rows[0]["arms"]},
                      "paired":{"hawp_sparse_trained_vs_hawp_sparse_pretrained":{key:paired(rows,"hawp_sparse_trained","hawp_sparse_pretrained",key)
                        for key in ("centerline","junction","wallIoU")}}}
    report={"generatedAtUtc":utc(),"protocolSha256":sha(path),"sourceSha256":sha(__file__),"groups":groups,
            "baseResultsSha256":sha(STUDY/"results.json"),"newTraining":False,"cnnInformationUsed":False}
    write(STUDY/"sparse_results.json",report)
    print({"finished":"full HAWP sparse paths","aggregate":{g:r["aggregate"] for g,r in groups.items()}},flush=True)


if __name__=="__main__":
    run()
