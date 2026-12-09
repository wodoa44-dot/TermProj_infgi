"""Preregister and train point experts without altering a wall tensor or old file."""
import argparse
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
import random
import subprocess
import time
import numpy as np
import torch
from .model import PointRefiner,prior_logits,scaled_target,focal
from ..gate_learning.data import ROOT,WORK,read,write,sha
from ..gate_learning.train import runtime
from ..single_model_ablation.study import cached,V2
from ..adaptation_v2.features import targets
from ..junction_repair.metrics import junctions

STUDY=ROOT/"docs/wall_point_refinement"
ASSETS=ROOT/"assets/wall_point_refinement"
RUNS=WORK/"runs/wall_point_refinement_v2"
OUTPUT=WORK/"cache/wall_point_refinement"
ARMS={
 "affine_fixed":{"mode":"affine","scaled":False,"positive":1.,"retention":0.},
 "affine_scaled":{"mode":"affine","scaled":True,"positive":2.,"retention":0.},
 "cnn_scaled":{"mode":"cnn","scaled":True,"positive":2.,"retention":0.},
 "fusion_fixed":{"mode":"fusion","scaled":False,"positive":2.,"retention":0.},
 "fusion_scaled_w1":{"mode":"fusion","scaled":True,"positive":1.,"retention":0.},
 "fusion_scaled_w2":{"mode":"fusion","scaled":True,"positive":2.,"retention":0.},
 "fusion_scaled_w4":{"mode":"fusion","scaled":True,"positive":4.,"retention":0.},
 "fusion_scaled_keep":{"mode":"fusion","scaled":True,"positive":2.,"retention":.02}}
SOURCES=["floorplan_backend/wall_point_refinement/"+s for s in ["model.py","study.py"]]


def utc():return datetime.now(timezone.utc).isoformat()


def prepare():
    if (STUDY/"protocol.json").exists():return protocol()
    tracked=subprocess.check_output(["git","ls-files"],cwd=ROOT).decode().splitlines()
    preserved={f:sha(ROOT/f) for f in tracked if f!="README.md"}
    result={"frozenAtUtc":utc(),"baseCommit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT).decode().strip(),
     "sources":{s:sha(ROOT/s) for s in SOURCES},"preserved":preserved,"seed":2039,"epochs":12,"batchSize":1,
     "learningRate":3e-4,"affineLearningRate":1e-3,"weightDecay":1e-4,"gradientClip":5.,
     "arms":ARMS,"manifestSha256":sha(V2/"manifest.json"),
     "data":"Unchanged64 train/16 validation identities, original PNG/SVG and cached frozen encoder features. Original3 diagnostic only; test20 reused.",
     "supervision":"Binary union of the same13 typed centers. Fixed sigma1.5 native pixels vs scale-aware anisotropic Gaussian support of sigma1.5 in normalized128 coordinates. Exact centers do not move; metric targets do not change.",
     "selection":"Highest validation mean native-grid junction F1 among epoch0 and all12 epochs of all arms. Exact ties prefer fewer parameters then declared arm order then earliest epoch. NMS3 threshold0.5 and matching tolerance remain fixed.",
     "wallConstraint":"The entire v2 anchored wall expert AND its graph-decoder junction hints are frozen. Refined junctions are a separate model output and do not edit the wall mask. Compare final room/icon pixels, not only aggregate IoU.",
     "scope":"Task-specific branch separation, not a claim that new points improve the wall graph. No backbone or HAWP verifier training.",
     "calibrationControl":"Affine arms expose learned confidence recalibration. Their learned bias is equivalent to changing an operating point; distinguish this from learned spatial fusion.",
     "testUsedForSelection":False,"defaultAppPromotion":False,
     "limits":["One seed, small cohort, reused benchmark; no fresh-population claim.","Native binary point F1 does not establish typed-junction classification quality.","Refined points do not drive the frozen final wall decoder."]}
    write(STUDY/"protocol.json",result);return result


def protocol():
    p=read(STUDY/"protocol.json")
    for section in ["sources","preserved"]:
        for name,digest in p[section].items():
            if sha(ROOT/name)!=digest:raise ValueError("Preserved/bound file changed: "+name)
    if sha(V2/"manifest.json")!=p["manifestSha256"]:raise ValueError("Changed cohort")
    return p


def thin(cache):
    return {"workSize":cache["workSize"],"cubiFeatures":[cache["cubiFeatures"][0]],
        "hawpFeatures":cache["hawpFeatures"],"basePointLogits":prior_logits(cache).detach(),
        "ink":cache["ink"]}


def move(cache,device):
    return {k:[v[0].to(device)] if k=="cubiFeatures" else v.to(device) if isinstance(v,torch.Tensor) else v for k,v in cache.items()}


def development():
    rows=[]
    for sample in read(V2/"manifest.json")["samples"]:
        if sample["partition"]=="test":continue
        cache=cached(sample);truth,_=targets(sample,cache,device="cpu")
        fixed=truth["junction"].amax(1,keepdim=True)
        rows.append((sample,thin(cache),{"fixed":fixed,"scaled":scaled_target(fixed),"shapeJunction":truth["shapeJunction"]}))
    return rows


def score(model,rows,device):
    records=[];model.eval()
    with torch.no_grad():
        for sample,cache,truth in rows:
            prediction=model(move(cache,device))
            point=junctions(prediction,truth)
            records.append({"id":sample["id"],"native":point["native"],"resampled128":point["resampled128"]})
    def average(stage,key):
        values=[r[stage][key] for r in records if r[stage].get(key) is not None]
        return float(np.mean(values)) if values else None
    return {"nativeF1":average("native","f1"),"resampledF1":average("resampled128","f1"),
       "precision":average("native","precision"),"recall":average("native","recall"),"rows":records}


def train(name,device="cuda"):
    p=protocol();config=p["arms"][name];run=RUNS/name
    if run.exists():raise ValueError("Preserve completed/interrupted run: "+str(run))
    run.mkdir(parents=True)
    torch.set_num_threads(4);torch.manual_seed(p["seed"]);np.random.seed(p["seed"]);random.seed(p["seed"])
    rows=development();train=[r for r in rows if r[0]["partition"]=="train"];valid=[r for r in rows if r[0]["partition"]=="validation"]
    model=PointRefiner(config["mode"]).to(device)
    initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    base=score(model,valid,device)
    record={"name":name,"config":config,"startedAtUtc":utc(),"runtime":runtime(),"protocolSha256":sha(STUDY/"protocol.json"),
       "trainIds":[r[0]["id"] for r in train],"validationIds":[r[0]["id"] for r in valid],
       "parameterCount":sum(p.numel() for p in model.parameters()),"referenceValidation":base,
       "epochs":[],"testImagesLoaded":False,"testLabelsUsed":False,"wallParametersUpdated":0}
    best=base["nativeF1"];selected={"epoch":0,"validation":base}
    torch.save({"state":model.state_dict(),"epoch":0},run/"selected.pt")
    optimizer=torch.optim.AdamW(model.parameters(),lr=p["affineLearningRate"] if config["mode"]=="affine" else p["learningRate"],weight_decay=p["weightDecay"])
    rng=random.Random(p["seed"]);started=time.perf_counter()
    for epoch in range(1,p["epochs"]+1):
        order=list(range(len(train)));rng.shuffle(order);model.train();losses=[];gradients=[]
        for index in order:
            sample,cache,truth=train[index];batch=move(cache,device)
            optimizer.zero_grad(set_to_none=True)
            prediction=model(batch)["junctionLogits"]
            target=truth["scaled" if config["scaled"] else "fixed"].to(device)
            loss=focal(prediction,target,config["positive"])
            if config["retention"]:
                teacher=prior_logits(batch);weight=(teacher.sigmoid()>=.7).to(prediction.dtype)
                loss=loss+config["retention"]*((prediction-teacher).square()*weight).sum()/weight.sum().clamp_min(1)
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),p["gradientClip"])
            optimizer.step();losses.append(float(loss.detach()));gradients.append(float(norm))
        valid_score=score(model,valid,device)
        row={"epoch":epoch,"meanLoss":float(np.mean(losses)),"meanGradientNorm":float(np.mean(gradients)),
             "validation":valid_score,"elapsedSeconds":time.perf_counter()-started}
        record["epochs"].append(row)
        torch.save({"state":model.state_dict(),"epoch":epoch},run/("epoch_"+str(epoch)+".pt"))
        if valid_score["nativeF1"]>best:
            best=valid_score["nativeF1"];selected={"epoch":epoch,"validation":valid_score}
            torch.save({"state":model.state_dict(),"epoch":epoch},run/"selected.pt")
        record["selected"]=selected;write(run/"training.json",record)
        print({"name":name,"epoch":epoch,"loss":row["meanLoss"],"validationF1":valid_score["nativeF1"],
               "referenceF1":base["nativeF1"],"selectedEpoch":selected["epoch"]},flush=True)
    state=torch.load(run/"selected.pt",map_location="cpu",weights_only=True)["state"]
    ASSETS.mkdir(parents=True,exist_ok=True)
    path=ASSETS/(name+".npz");np.savez_compressed(path,**{k:v.numpy() for k,v in state.items()})
    record.update(finishedAtUtc=utc(),seconds=time.perf_counter()-started,portablePath=str(path.relative_to(ROOT)),
        portableSha256=sha(path),selectedCheckpointSha256=sha(run/"selected.pt"),
        parameterAbsoluteDelta=sum(float((v-initial[k]).abs().sum()) for k,v in state.items()))
    write(STUDY/(name+"_training.json"),record);protocol()
    return record


def load(name,device="cpu"):
    report=read(STUDY/(name+"_training.json"));path=ROOT/report["portablePath"]
    if sha(path)!=report["portableSha256"]:raise ValueError("Changed point weights")
    result=PointRefiner(report["config"]["mode"]).to(device)
    with np.load(path,allow_pickle=False) as values:state={k:torch.from_numpy(values[k].copy()).to(device) for k in values.files}
    result.load_state_dict(state,strict=True);return result.eval()


def select():
    p=protocol();candidates=[]
    for index,name in enumerate(p["arms"]):
        report=read(STUDY/(name+"_training.json"))
        if not report.get("finishedAtUtc") or report["protocolSha256"]!=sha(STUDY/"protocol.json"):raise ValueError("Incomplete arm")
        candidates.append({"name":name,"epoch":report["selected"]["epoch"],"validation":report["selected"]["validation"],
            "parameters":report["parameterCount"],"declaredOrder":index,"portableSha256":report["portableSha256"]})
    chosen=max(candidates,key=lambda r:(r["validation"]["nativeF1"],-r["parameters"],-r["declaredOrder"],-r["epoch"]))
    destination=STUDY/"selection.json"
    if destination.exists():raise ValueError("Preserve frozen selection")
    record={"frozenAtUtc":utc(),"protocolSha256":sha(STUDY/"protocol.json"),"selected":chosen,"candidates":candidates,
        "testUsed":False,"wallExpert":"Preserved v2 anchored including its original graph-decoder junction hints"}
    write(destination,record);print({"selected":chosen},flush=True);return record


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("action",choices=("prepare","train","select"))
    parser.add_argument("--arm",choices=tuple(ARMS));parser.add_argument("--device",default="cuda");args=parser.parse_args()
    if args.action=="prepare":print(prepare())
    elif args.action=="select":select()
    elif args.arm:train(args.arm,args.device)
    else:parser.error("train requires --arm")
