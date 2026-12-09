"""Matched native-head retraining with point-aware validation and frozen history."""
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
import argparse
import random
import time
import cv2
import numpy as np
from PIL import Image
import torch

from ..gate_learning.data import ROOT,WORK,read,write,sha
from ..gate_learning.cache import to_device,unpack_evidence
from ..gate_learning.train import runtime
from ..single_model_ablation.study import cached,V2,parameter_group
from ..single_model_ablation.model import make,inputs,raster
from ..single_model_ablation.metrics import measure,aggregate
from ..adaptation_v2.features import targets
from .losses import objective
from .metrics import junctions,average,selection_score
from .inference import sparse_model,update_sparse,image_tensor,verified_lines,line_mask

STUDY=ROOT/"docs/junction_repair"
RUNS=WORK/"runs/junction_repair"
ASSETS=ROOT/"assets/junction_repair"
OUTPUT=WORK/"cache/junction_repair"
ARMS={"hawp":["legacy","stable","balanced","retained"],"fusion":["legacy","balanced","retained"]}
SOURCE=["floorplan_backend/junction_repair/"+name for name in ("study.py","losses.py","metrics.py","inference.py")]


def utc():
    return datetime.now(timezone.utc).isoformat()


def prepare():
    path=STUDY/"protocol.json"
    if path.exists():return protocol()
    preserve=[]
    for folder in ["floorplan_backend/gate_learning","floorplan_backend/adaptation_v2","floorplan_backend/single_model_ablation"]:
        preserve+=list((ROOT/folder).glob("*.py"))
    for folder in ["docs/single_model_ablation","docs/adaptation_v2","assets/gate_pilot","assets/adaptation_v2","assets/single_model_ablation"]:
        preserve += [p for p in (ROOT/folder).iterdir() if p.is_file()]
    preserve+=list(ROOT.glob("*.html"))
    preserve += [ROOT/"floorplan_backend/weights/model_best_val_loss_var.pkl",ROOT/"floorplan_backend/weights/hawpv3-imagenet-03a84.pth"]
    result={"schemaVersion":1,"frozenAtUtc":utc(),"seed":2039,"baseCommit":"4a66a5658e67f2a08398d05b240368e00f2fa73b",
        "sources":{p:sha(ROOT/p) for p in SOURCE},"preserved":{str(p.relative_to(ROOT)):sha(p) for p in preserve},
        "manifestSha256":sha(V2/"manifest.json"),"diagnosisSha256":sha(STUDY/"diagnosis.json"),
        "arms":ARMS,"nativeEpochs":8,"gateWarmupEpochs":12,"batchSize":1,
        "nativeLearningRate":2e-5,"gateWarmupLearningRate":5e-4,"jointGateLearningRate":1e-4,
        "weightDecay":1e-4,"gradientClip":5,"positiveWeight":8,"retentionWeight":.05,"teacherConfidence":.7,
        "losses":{"legacy":"Preserved clamped focal and native objectives.",
          "stable":"Log-sigmoid focal; same weighting. Numerical control; diagnosis shows clamp is not the dominant population failure.",
          "balanced":"Stable focal with positive weight8, unchanged negative Gaussian attenuation and all other loss coefficients.",
          "retained":"Balanced plus high-confidence official junction logit retention coefficient0.05; teacher is frozen."},
        "data":"Same64 native training /16 validation identities and original PNG/SVG labels. No augmentation, frozen official backbones, same seed/order/512 native steps.",
        "warmup":"Fusion follows preserved12 Gate+8 joint stages. The same original0.6 raw-centerline+0.4 raw-skeleton-junction score picks the warmup checkpoint in every arm.",
        "selection":{"hawp":".5 full-sparse centerline+.25 full-sparse skeleton junction+.25 native-grid junction F1.",
                     "fusion":".4 work-grid Wall IoU+.25 raw centerline+.15 raw skeleton junction+.2 native-grid junction F1 -2*max(0,official work-grid Wall IoU-candidate Wall IoU).",
                     "eligible":"Native/joint epochs only; earliest wins exact ties. Shadow original structural selection is also recorded, not substituted after test."},
        "metrics":"Same old geometric scorer/grid/tolerances. Primary direct junction: native3px NMS at0.5 before coordinate conversion,1%128-diagonal one-to-one matching. Old128-resampled metric is retained alongside.",
        "hawpSparse":"Official full HAT/offset/EPD LOIAlign/MLP remains frozen except copied final junction head. Verified score threshold stays0.05.",
        "integrationGrid":{"junctionAlpha":[0,.25,.5,.75,1],"supportExponent":[0,.5,1,2],"supportRadius512":[0,2,4],"samplesPerLine":32,
            "plan":"Select alpha by validation-only full-sparse structural score first. Then select support exponent/radius on validation with selected alpha and alpha0. Native learned line probabilities rescore verified lines. Exponent0 exactly preserves verifier scores; alpha0 exactly preserves official junction proposals.",
            "criterion":".6 centerline+.4 skeleton-junction F1; earliest declared tuple wins ties."},
        "testScope":"Same previously evaluated test20 is a reused benchmark, not a newly unseen cohort. Original3 diagnostic only. No model/threshold/decoder selection uses either set.",
        "promotion":"Do not replace existing apps, source, checkpoints or comparisons. Publish a separate measured repair report.",
        "limits":["Single seed,64 training images; no population guarantee.",
                  "Native task losses differ; architecture comparison is not capacity matched.",
                  "Loss, model-selection and inference integration effects are reported separately.",
                  "Numerical clamp failure is real but affected few positives in diagnosis; it is not claimed as the primary cause.",
                  "Dense line evidence is newly connected after the unchanged MLP; the verifier itself is not trained."]}
    write(path,result);return result


def protocol():
    config=read(STUDY/"protocol.json")
    for group in ["sources","preserved"]:
        for name,digest in config[group].items():
            if sha(ROOT/name)!=digest:raise ValueError("Preserved/bound source changed: "+name)
    if sha(V2/"manifest.json")!=config["manifestSha256"]:raise ValueError("Changed cohort")
    return config


def batch_for(cache,family,device):
    return inputs(cache,"hawp_only",device) if family=="hawp" else to_device(cache,device)


def validation(model,examples,family,device,sparse=None,images=None):
    model.eval();rows=[];dense_rows=[];raw_rows=[]
    if sparse is not None:update_sparse(sparse,model)
    with torch.no_grad():
        for sample,cache in examples:
            prediction=model(batch_for(cache,family,device))
            truth,(rooms,_)=targets(sample,cache,device="cpu")
            mask,wall=raster(prediction,cache,"hawp_only" if family=="hawp" else "fusion")
            raw=measure(mask,wall,rooms,cache["workSize"])
            point=junctions(prediction,truth)
            raw.update(nativeJunctionF1=point["native"]["f1"],resampledJunctionF1=point["resampled128"]["f1"])
            raw_rows.append(raw)
            if family=="hawp":
                lines,scores=verified_lines(sparse,images[sample["id"]],cache["workSize"])
                value=measure(line_mask(lines,scores,cache["workSize"]),None,rooms,cache["workSize"])
                value.update(nativeJunctionF1=point["native"]["f1"],resampledJunctionF1=point["resampled128"]["f1"])
                rows.append(value);dense_rows.append(raw)
            else:rows.append(raw)
    return {"primary":average(rows),"raw":average(raw_rows),"dense":average(dense_rows) if dense_rows else None}


def train(family,condition,device="cuda"):
    config=protocol()
    if condition not in ARMS[family]:raise ValueError("Unknown predeclared condition")
    name=family+"_"+condition;run=RUNS/name
    if run.exists():raise ValueError("Preserve completed/interrupted run: "+str(run))
    run.mkdir(parents=True)
    torch.manual_seed(config["seed"]);np.random.seed(config["seed"]);random.seed(config["seed"])
    manifest=read(V2/"manifest.json")
    development=[(s,cached(s)) for s in manifest["samples"] if s["partition"]!="test"]
    training=[(s,c) for s,c in development if s["partition"]=="train"]
    valid=[(s,c) for s,c in development if s["partition"]=="validation"]
    truths={s["id"]:targets(s,c,device="cpu")[0] for s,c in training}
    mode="hawp_only" if family=="hawp" else "fusion"
    model=make(mode,device)
    initial={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
    initial_parameters={key:value.detach().cpu().clone() for key,value in model.named_parameters()}
    teacher=deepcopy(model.hawp_junctions if family=="hawp" else model.native.hawp_junctions).eval().requires_grad_(False)
    images={s["id"]:image_tensor(WORK/s["image"],device) for s,c in valid} if family=="hawp" else None
    sparse=sparse_model(model,device) if family=="hawp" else None
    official=validation(model,valid,family,device,sparse,images)
    baseline_wall=official["primary"]["wallIoU"]
    counts={group:sum(p.numel() for key,p in model.named_parameters() if parameter_group(key)==group)
            for group in ("cubi","hawp","gate")}
    record={"name":name,"family":family,"condition":condition,"startedAtUtc":utc(),
        "protocolSha256":sha(STUDY/"protocol.json"),"sources":config["sources"],
        "runtime":runtime(),"parameterCounts":counts,"trainingIds":[s["id"] for s,c in training],
        "validationIds":[s["id"] for s,c in valid],"testImagesLoaded":False,"testLabelsUsed":False,
        "officialValidation":official,"epochs":[]}
    rng=random.Random(config["seed"])
    if family=="hawp":
        for _ in range(12):
            order=list(range(len(training)));rng.shuffle(order)
    best=-float("inf");shadow_best=-float("inf")
    stages=("native",) if family=="hawp" else ("gate","joint")
    started=time.perf_counter()
    for stage in stages:
        if family=="fusion":
            if stage=="joint":model.load_state_dict(torch.load(run/"gate_best.pt",map_location=device,weights_only=True)["state"])
            model.configure(stage)
            groups=[{"params":model.fusion.parameters(),"lr":5e-4}] if stage=="gate" else [
                {"params":model.native.parameters(),"lr":2e-5},{"params":model.fusion.parameters(),"lr":1e-4}]
        else:groups=[{"params":model.parameters(),"lr":2e-5}]
        optimizer=torch.optim.AdamW(groups,weight_decay=1e-4)
        epochs=12 if stage=="gate" else 8
        warm_best=-float("inf")
        for epoch in range(1,epochs+1):
            model.train();order=list(range(len(training)));rng.shuffle(order)
            losses=[];parts_rows=[];gradients={key:[] for key in counts}
            for index in order:
                sample,cache=training[index];batch=batch_for(cache,family,device)
                truth={key:value.to(device) for key,value in truths[sample["id"]].items()}
                optimizer.zero_grad(set_to_none=True)
                prediction=model(batch)
                with torch.no_grad():
                    raw_teacher=teacher(batch["hawpFeatures"])
                    teacher_margin=raw_teacher[:,1:2]-raw_teacher[:,:1]
                loss,parts=objective(prediction,truth,condition,family,joint=stage=="joint",teacher_hawp=teacher_margin,batch=batch)
                if not torch.isfinite(loss):raise ValueError("Nonfinite loss")
                loss.backward()
                for group in gradients:
                    values=[p.grad.detach().square().sum() for key,p in model.named_parameters()
                            if parameter_group(key)==group and p.grad is not None]
                    gradients[group].append(float(torch.stack(values).sum().sqrt()) if values else 0.)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],5,error_if_nonfinite=True)
                optimizer.step();losses.append(float(loss.detach()));parts_rows.append(parts)
            measured=validation(model,valid,family,device,sparse,images)
            score=selection_score(measured["primary"],family,baseline_wall)
            old=measured["raw"];shadow=.6*(old["centerline"] or 0)+.4*(old["junction"] or 0)
            row={"stage":stage,"epoch":epoch,"meanLoss":float(np.mean(losses)),
                 "lossComponents":{key:float(np.mean([r[key] for r in parts_rows if key in r])) for key in parts_rows[0]},
                 "meanGradientL2":{key:float(np.mean(values)) for key,values in gradients.items()},
                 "validation":measured,"selectionScore":score,"shadowOriginalScore":shadow,"elapsedSeconds":time.perf_counter()-started}
            record["epochs"].append(row)
            state={"family":family,"condition":condition,"stage":stage,"epoch":epoch,
                   "protocolSha256":record["protocolSha256"],"state":{key:value.detach().cpu() for key,value in model.state_dict().items()}}
            torch.save(state,run/(stage+"_"+str(epoch)+".pt"))
            if stage=="gate" and shadow>warm_best:
                warm_best=shadow;torch.save(state,run/"gate_best.pt")
            if stage!="gate" and score>best:
                best=score;torch.save(state,run/"selected.pt")
                record["selected"]={"stage":stage,"epoch":epoch,"score":score,"validation":measured}
            if stage!="gate" and shadow>shadow_best:
                shadow_best=shadow;torch.save(state,run/"shadow_selected.pt")
                record["shadowSelected"]={"stage":stage,"epoch":epoch,"score":shadow,"validation":measured}
            write(run/"training.json",record)
            print({"name":name,**row},flush=True)
    chosen=torch.load(run/"selected.pt",map_location="cpu",weights_only=True)["state"]
    arrays={}
    for key,value in chosen.items():
        if key.startswith("fusion."):arrays["replace::"+key]=value.numpy()
        elif torch.any(value!=initial[key]):
            dtype=torch.float64 if value.is_floating_point() else torch.int64
            arrays["offset::"+key]=(value.to(dtype)-initial[key].to(dtype)).numpy()
    ASSETS.mkdir(parents=True,exist_ok=True)
    artifact=ASSETS/(name+".npz");np.savez_compressed(artifact,**arrays)
    restored={key:value.clone() for key,value in initial.items()}
    for key,value in arrays.items():
        operation,field=key.split("::",1);delta=torch.from_numpy(value.copy())
        restored[field]=delta if operation=="replace" else (restored[field].to(delta.dtype)+delta).to(restored[field].dtype)
    if not all(torch.equal(restored[key],value) for key,value in chosen.items()):raise ValueError("Compact weights are not exact")
    record.update(finishedAtUtc=utc(),seconds=time.perf_counter()-started,selectedCheckpointSha256=sha(run/"selected.pt"),
                  portablePath=str(artifact.relative_to(ROOT)),portableSha256=sha(artifact),portableStateBitwiseExact=True,
                  maxGpuAllocatedBytes=torch.cuda.max_memory_allocated())
    record["selectedParameterAbsoluteDelta"]={group:sum(float((chosen[key]-initial_parameters[key]).abs().sum())
        for key in initial_parameters if parameter_group(key)==group) for group in counts}
    write(run/"training.json",record);write(STUDY/(name+"_training.json"),record)
    protocol();print({"finished":name,"selected":record["selected"],"delta":record["selectedParameterAbsoluteDelta"]},flush=True)


def load(name,device="cuda"):
    family,condition=name.split("_",1)
    model=make("hawp_only" if family=="hawp" else "fusion",device)
    record=read(STUDY/(name+"_training.json"))
    if record["protocolSha256"]!=sha(STUDY/"protocol.json"):raise ValueError("Changed protocol")
    path=ROOT/record["portablePath"]
    if sha(path)!=record["portableSha256"]:raise ValueError("Changed weights")
    state=model.state_dict()
    with np.load(path,allow_pickle=False) as arrays:
        for key in arrays.files:
            operation,field=key.split("::",1);value=torch.from_numpy(arrays[key].copy()).to(device)
            state[field]=value if operation=="replace" else (state[field].to(value.dtype)+value).to(state[field].dtype)
    model.load_state_dict(state,strict=True)
    return model.eval()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","train"))
    parser.add_argument("--family",choices=tuple(ARMS))
    parser.add_argument("--condition",choices=("legacy","stable","balanced","retained"))
    parser.add_argument("--device",default="cuda")
    args=parser.parse_args()
    if args.action=="prepare":print(prepare())
    else:
        if not args.family or not args.condition:parser.error("train needs family and condition")
        train(args.family,args.condition,args.device)
