"""Preregister, train and evaluate strict single-model head-adaptation baselines.

Existing v1/v2 code, checkpoints, published results and default planner stay
untouched. A new fusion control uses the same common validation selection as
the single models; historical v2 remains a separately labelled reference.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import random
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch

from ..gate_learning.data import ROOT, WORK, read, write, sha
from ..gate_learning.cache import to_device, source_binding, apply_prediction, final_decode, unpack_evidence
from ..gate_learning.model import supervised_loss
from ..gate_learning.train import runtime
from ..adaptation_v2.features import CACHE, targets
from ..adaptation_v2.source_data import STUDY as V2
from ..adaptation_v2.train import anchor_loss
from .model import make, inputs, native_loss, raster
from .metrics import measure, aggregate, heatmap_score, paired

STUDY = ROOT/"docs/single_model_ablation"
RUNS = WORK/"runs/single_model_ablation"
OUTPUT = WORK/"cache/single_model_ablation"
ASSETS = ROOT/"assets/single_model_ablation"
ARMS = ("cnn_only", "hawp_only", "fusion")
SOURCE_FILES = ["floorplan_backend/single_model_ablation/"+name for name in ("model.py", "metrics.py", "study.py")]
LABELS = {
    "cnn_only": "CubiCasa only; native output and upsample heads",
    "hawp_only": "HAWP only; native line heatmap and binary junction heads",
    "fusion": "CNN + HAWP + Gate, retrained with common structural validation",
}


def utc():
    return datetime.now(timezone.utc).isoformat()


def prepare():
    """Freeze identities, objectives and source bytes before optimization."""
    destination = STUDY/"protocol.json"
    if destination.exists():
        return protocol()
    manifest = read(V2/"manifest.json")
    counts = {name: sum(s["partition"] == name for s in manifest["samples"])
              for name in ("train", "validation", "test")}
    if counts != {"train": 64, "validation": 16, "test": 20}:
        raise ValueError("Unexpected frozen cohort")
    preserved = list(ROOT.glob("floorplan_backend/gate_learning/*.py"))
    preserved += list(ROOT.glob("floorplan_backend/adaptation_v2/*.py"))
    preserved += [V2/"protocol.json", V2/"manifest.json", V2/"results.json",
                  ROOT/"assets/adaptation_v2/manifest.json", ROOT/"assets/gate_pilot/manifest.json",
                  ROOT/"RoomPlanner.html", ROOT/"RoomPlannerAdapted.html",
                  ROOT/"floorplan_backend/weights/model_best_val_loss_var.pkl",
                  ROOT/"floorplan_backend/weights/hawpv3-imagenet-03a84.pth"]
    result = {"schemaVersion": 1, "frozenAtUtc": utc(), "seed": 2039,
        "referenceCommit": "482584089c47da1d2c5777363ae9507004eb04cf",
        "manifestSha256": sha(V2/"manifest.json"), "cohortCounts": counts,
        "sources": {name: sha(ROOT/name) for name in SOURCE_FILES},
        "preservedSources": {str(p.relative_to(ROOT)): sha(p) for p in preserved},
        "arms": LABELS, "batchSize": 1, "precision": "FP32; runtime TF32 flags recorded",
        "nativeEpochs": 8, "fusionWarmupEpochs": 12, "nativeLearningRate": 2e-5,
        "gateLearningRate": 5e-4, "jointGateLearningRate": 1e-4,
        "weightDecay": 1e-4, "gradientClipNorm": 5,
        "headScope": "42,328 CNN or 775,332 HAWP parameters. Original backbones frozen. No whole-backbone fine-tuning.",
        "nativeBudget": "All three arms update each present native head for 8x64=512 steps. Fusion additionally learns its Gate for 12 warmup epochs; disclose this extra budget.",
        "losses": {
            "cnn_only": "Native Wall BCE(pos=2)+0.5 Dice +0.05 typed-junction focal.",
            "hawp_only": "Native line BCE(pos=8)+0.1 binary-junction focal. Same native line:junction ratio as v2. No CNN wall target, mask, anchor, features or gate.",
            "fusion": "Unchanged v2 gate/joint supervised_loss plus v2 anchored regularization."},
        "order": "Seed2039; skip 12 shuffles before native-only updates to match fusion joint minibatch order.",
        "selection": "Common validation score0.6 centerline F1+0.4 skeleton-junction F1 at0.01 work diagonal. Fixed thresholds0.5. Earliest epoch wins ties. Select native/joint epochs only; warmup best initializes fusion.",
        "evaluation": "Common work-grid skeletonizer/matching at0.005/0.01/0.02 diagonal. Raw neural outputs; no graph decoder. CNN uses its own Railing8 class. HAWP line raster is never interpreted as wall occupancy.",
        "wallIoU": "Common work-grid Wall2 IoU only for methods predicting wall occupancy; HAWP-only is null/N/A.",
        "heatmapJunctionF1": "Optional separate head diagnostic; collapsed types,128-square,3pixel NMS,threshold0.5,one-to-one0.01 diagonal. Not used for selection.",
        "testScope": "The same previously evaluated test20 is a reused fixed benchmark, not a newly unseen cohort. Test is never loaded during new optimization/selection. The original3 scans remain diagnostic only.",
        "limits": [
            "Native task losses and output types differ by architecture; this is a strict modality-removal/native-task baseline, not a capacity- or FLOP-matched proof.",
            "Fusion has additional Gate warmup and parameters; native-head update budget is matched.",
            "Historical v1/v2 checkpoints used their original selection criteria. The new fusion control shares the new common criterion.",
            "CNN and HAWP have different official pretraining data; removing a modality does not isolate Gate alone.",
            "Single seed and64 training images; no population-level superiority claim.",
            "Common raw metrics and historical graph-decoded metrics are separate tables."],
        "noDefaultModelPromotion": True}
    write(destination, result)
    return result


def protocol():
    result = read(STUDY/"protocol.json")
    for key in ("sources", "preservedSources"):
        for name, digest in result[key].items():
            if sha(ROOT/name) != digest:
                raise ValueError("Bound source changed: "+name)
    if sha(V2/"manifest.json") != result["manifestSha256"]:
        raise ValueError("Cohort changed")
    return result


def cached(sample):
    """Use exact frozen evidence; missing caches cannot silently run another model."""
    path = CACHE/(sample["id"]+".pt")
    if not path.exists():
        raise FileNotFoundError("Prepare original native feature caches first: "+str(path))
    result = torch.load(path, map_location="cpu", weights_only=True)
    expected = {"schemaVersion": 2, "imageSha256": sample["imageSha256"], "sources": source_binding()}
    if result["binding"] != expected or sha(WORK/sample["image"]) != sample["imageSha256"]:
        raise ValueError("Stale native evidence")
    return result


def batch_for(cache, arm, device):
    return to_device(cache, device) if arm == "fusion" else inputs(cache, arm, device)


def score_example(prediction, cache, sample, allow_test=False):
    truth, (rooms, _) = targets(sample, cache, device="cpu", allow_test=allow_test)
    arm = "hawp_only" if "lineLogits" in prediction and "wallLogits" not in prediction else "cnn_only" if "railingMask" in prediction else "fusion"
    mask, wall = raster(prediction, cache, arm)
    measured = measure(mask, wall, rooms, cache["workSize"])
    measured["heatmapJunctionF1"] = heatmap_score(prediction, truth)["f1"]
    return measured


def validate(model, examples, arm, device):
    model.eval()
    rows = []
    with torch.no_grad():
        for sample, cache in examples:
            prediction = model(batch_for(cache, arm, device))
            rows.append(score_example(prediction, cache, sample))
    return aggregate(rows)


def parameter_group(name):
    if name.startswith(("cubi_", "native.cubi_")):
        return "cubi"
    if name.startswith(("hawp_", "native.hawp_")):
        return "hawp"
    return "gate"


def train(arm, device="cuda"):
    config = protocol()
    run = RUNS/arm
    if run.exists():
        raise ValueError("Preserve previous run: "+str(run))
    run.mkdir(parents=True)
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    random.seed(config["seed"])
    manifest = read(V2/"manifest.json")
    development = [(s, cached(s)) for s in manifest["samples"] if s["partition"] != "test"]
    training = [(s,c) for s,c in development if s["partition"] == "train"]
    validation = [(s,c) for s,c in development if s["partition"] == "validation"]
    truths = {s["id"]: targets(s,c,device="cpu")[0] for s,c in training}
    model = make(arm,device)
    initial = {name:p.detach().cpu().clone() for name,p in model.named_parameters()}
    counts = {group:sum(p.numel() for name,p in model.named_parameters() if parameter_group(name)==group)
              for group in ("cubi","hawp","gate")}
    record = {"arm":arm,"startedAtUtc":utc(),"protocolSha256":sha(STUDY/"protocol.json"),
        "manifestSha256":config["manifestSha256"],"sources":config["sources"],
        "parameterCounts":counts,"runtime":runtime(),"trainingIds":[s["id"] for s,_ in training],
        "validationIds":[s["id"] for s,_ in validation],"testLabelsUsed":False,"testImagesLoaded":False,
        "baselineValidation":validate(model,validation,arm,device),"epochs":[]}
    rng = random.Random(config["seed"])
    if arm != "fusion":
        for _ in range(config["fusionWarmupEpochs"]):
            order=list(range(len(training)));rng.shuffle(order)
    stages = ("gate","joint") if arm == "fusion" else ("native",)
    selected_score = -float("inf")
    started=time.perf_counter()
    for stage in stages:
        if arm == "fusion":
            if stage == "joint":
                model.load_state_dict(torch.load(run/"gate_best.pt",map_location=device,weights_only=True)["state"])
            model.configure(stage)
            groups = [{"params":model.fusion.parameters(),"lr":config["gateLearningRate"]}] if stage == "gate" else [
                {"params":model.native.parameters(),"lr":config["nativeLearningRate"]},
                {"params":model.fusion.parameters(),"lr":config["jointGateLearningRate"]}]
        else:
            groups = [{"params":model.parameters(),"lr":config["nativeLearningRate"]}]
        optimizer=torch.optim.AdamW(groups,weight_decay=config["weightDecay"])
        epochs=config["fusionWarmupEpochs"] if stage=="gate" else config["nativeEpochs"]
        best_stage=-float("inf")
        for epoch in range(1,epochs+1):
            model.train()
            order=list(range(len(training)));rng.shuffle(order)
            losses=[];gradients={key:[] for key in counts}
            for index in order:
                sample,cache=training[index]
                truth={key:value.to(device) for key,value in truths[sample["id"]].items()}
                batch=batch_for(cache,arm,device)
                optimizer.zero_grad(set_to_none=True)
                prediction=model(batch)
                if arm=="fusion":
                    loss,parts=supervised_loss(prediction,truth,joint=stage=="joint")
                    wall_anchor,junction_anchor=anchor_loss(prediction,truth,batch)
                    loss=loss+.05*wall_anchor+.005*junction_anchor
                else:
                    loss,parts=native_loss(prediction,truth,arm)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite native training loss")
                loss.backward()
                for group in gradients:
                    values=[p.grad.detach().square().sum() for name,p in model.named_parameters()
                            if parameter_group(name)==group and p.grad is not None]
                    gradients[group].append(float(torch.stack(values).sum().sqrt()) if values else 0.)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],config["gradientClipNorm"],error_if_nonfinite=True)
                optimizer.step()
                losses.append(float(loss.detach()))
            measured=validate(model,validation,arm,device)
            value=measured["selectionScore"]
            row={"stage":stage,"epoch":epoch,"meanLoss":float(np.mean(losses)),
                 "meanGradientL2":{key:float(np.mean(values)) for key,values in gradients.items()},
                 "validation":measured,"elapsedSeconds":time.perf_counter()-started}
            record["epochs"].append(row)
            state={"state":{key:value.detach().cpu() for key,value in model.state_dict().items()},
                   "arm":arm,"stage":stage,"epoch":epoch,"protocolSha256":record["protocolSha256"]}
            if value>best_stage:
                best_stage=value
                if stage=="gate":torch.save(state,run/"gate_best.pt")
            if stage!="gate" and value>selected_score:
                selected_score=value
                torch.save(state,run/"selected.pt")
                record["selected"]={"stage":stage,"epoch":epoch,"validation":measured}
            write(run/"training.json",record)
            print({"arm":arm,**row},flush=True)
    selected=torch.load(run/"selected.pt",map_location=device,weights_only=True)
    model.load_state_dict(selected["state"])
    record["selectedParameterAbsoluteDelta"]={group:sum(float((p.detach().cpu()-initial[name]).abs().sum())
        for name,p in model.named_parameters() if parameter_group(name)==group) for group in counts}
    record.update(finishedAtUtc=utc(),seconds=time.perf_counter()-started,
                  selectedCheckpointSha256=sha(run/"selected.pt"),
                  maxGpuAllocatedBytes=torch.cuda.max_memory_allocated() if device.startswith("cuda") else 0)
    write(run/"training.json",record)
    write(STUDY/(arm+"_training.json"),record)
    print({"finished":arm,"selected":record["selected"],"delta":record["selectedParameterAbsoluteDelta"]},flush=True)


def export_and_freeze(device):
    """Bind every selected checkpoint before benchmark inference; export offsets."""
    protocol()
    path=STUDY/"selection.json"
    records={}
    for arm in ARMS:
        run=RUNS/arm;report=read(run/"training.json")
        if not report.get("finishedAtUtc") or report["protocolSha256"]!=sha(STUDY/"protocol.json"):
            raise ValueError("Finish every bound training arm first")
        checkpoint=run/"selected.pt"
        if sha(checkpoint)!=report["selectedCheckpointSha256"]:
            raise ValueError("Selected checkpoint changed")
        original=make(arm,"cpu")
        initial=original.state_dict()
        selected=torch.load(checkpoint,map_location="cpu",weights_only=True)["state"]
        arrays={}
        for name,value in selected.items():
            if name.startswith("fusion."):
                arrays["replace::"+name]=value.numpy()
            elif torch.any(value!=initial[name]):
                arrays["offset::"+name]=(value-initial[name]).numpy()
        ASSETS.mkdir(parents=True,exist_ok=True)
        artifact=ASSETS/(arm+".npz")
        np.savez_compressed(artifact,**arrays)
        # The compact exported state must reconstruct the actual selected state.
        restored={key:value.clone() for key,value in initial.items()}
        for key,value in arrays.items():
            operation,name=key.split("::",1)
            restored[name]=torch.from_numpy(value.copy()) if operation=="replace" else restored[name]+torch.from_numpy(value.copy())
        maximum=max(float((restored[name].float()-value.float()).abs().max()) for name,value in selected.items())
        if maximum>1e-6:raise ValueError("Portable state failed exact-tolerance reconstruction")
        records[arm]={"checkpoint":str(checkpoint.relative_to(WORK)),"checkpointSha256":sha(checkpoint),
            "portablePath":str(artifact.relative_to(ROOT)),"portableSha256":sha(artifact),"portableBytes":artifact.stat().st_size,
            "stateMaxAbsoluteReconstructionError":maximum,"selected":report["selected"],
            "parameterCounts":report["parameterCounts"],"parameterDelta":report["selectedParameterAbsoluteDelta"]}
    record={"frozenAtUtc":utc(),"protocolSha256":sha(STUDY/"protocol.json"),"arms":records,
            "selectionUsedTest":False,"benchmarkAlreadyObserved":True}
    if path.exists():
        previous=read(path)
        if previous["protocolSha256"]!=record["protocolSha256"] or previous["arms"]!=records:
            raise ValueError("Frozen selection changed")
        return previous
    write(path,record)
    return record


def evaluate(device="cuda"):
    config=protocol()
    selection=export_and_freeze(device)
    from ..gate_learning.learned import load as old_load
    from ..adaptation_v2.artifacts import load as v2_load
    from ..adaptation_v2.diagnose import CACHE as DIAGNOSTIC
    models={"cnn_pretrained":make("cnn_only",device),"hawp_pretrained":make("hawp_only",device),
            "v1_joint":old_load("joint",device),"data_aligned":v2_load("data_aligned",device),
            "anchored":v2_load("anchored",device)}
    for arm,label in (("cnn_only","cnn_trained"),("hawp_only","hawp_trained"),("fusion","fusion_trained")):
        model=make(arm,device)
        model.load_state_dict(torch.load(RUNS/arm/"selected.pt",map_location=device,weights_only=True)["state"])
        models[label]=model
    manifest=read(V2/"manifest.json")
    groups={}
    samples_by_group={"fixedTest20":[s for s in manifest["samples"] if s["partition"]=="test"],
                      "diagnostic3":read(ROOT/"dist/data/floorplans.json")["samples"]}
    for group,samples in samples_by_group.items():
        rows=[]
        folder=OUTPUT/group;folder.mkdir(parents=True,exist_ok=True)
        for sample in samples:
            if group=="fixedTest20":
                image_path=WORK/sample["image"];cache=cached(sample)
                truth,(rooms,icons)=targets(sample,cache,device="cpu",allow_test=True)
                labels={"labelsSha256":sample["labelsSha256"],"svgSha256":sample["svgSha256"]}
            else:
                image_path=ROOT/"dist"/sample["image"]
                cache=torch.load(DIAGNOSTIC/(sample["id"]+".pt"),map_location="cpu",weights_only=True)
                if cache["diagnosticImageSha256"]!=sha(image_path):raise ValueError("Changed diagnostic input")
                rooms_path=ROOT/"dist/data/floorplan"/(sample["id"]+"_gt_rooms.png")
                rooms=np.asarray(Image.open(rooms_path));truth=None
                labels={"roomsSha256":sha(rooms_path)}
            gt=cv2.resize(np.isin(rooms,(2,8)).astype("uint8"),tuple(cache["workSize"])[::-1],interpolation=cv2.INTER_NEAREST_EXACT)
            np.savez_compressed(folder/(sample["id"]+"_truth.npz"),structure=gt)
            measurements={}
            for label in ("pretrained",*models):
                if label=="pretrained":
                    prediction={"wallLogits":cache["baseWallMargin"].to(device),"junctionLogits":cache["baseJunctionLogits"].to(device)}
                    mode="fusion"
                else:
                    mode="cnn_only" if label.startswith("cnn_") else "hawp_only" if label.startswith("hawp_") else "fusion"
                    models[label].eval()
                    with torch.no_grad():prediction=models[label](batch_for(cache,mode,device))
                mask,wall=raster(prediction,cache,mode)
                value=measure(mask,wall,rooms,cache["workSize"])
                value["heatmapJunctionF1"]=None if truth is None else heatmap_score(prediction,truth)["f1"]
                measurements[label]=value
                np.savez_compressed(folder/(sample["id"]+"_"+label+".npz"),structure=mask.astype("uint8"),
                                    wall=np.empty((0,0),dtype="uint8") if wall is None else wall.astype("uint8"))
            row={"id":sample["id"],"imagePath":str(image_path.relative_to(WORK)),
                 "imageSha256":sha(image_path),"groundTruthBinding":labels,"workSize":list(cache["workSize"]),"arms":measurements}
            rows.append(row)
            print({"group":group,"id":sample["id"],"centerline":{key:round(v["centerline"] or 0,4) for key,v in measurements.items()}},flush=True)
        aggregates={arm:aggregate([r["arms"][arm] for r in rows]) for arm in rows[0]["arms"]}
        pairs=[("cnn_trained","cnn_pretrained"),("hawp_trained","hawp_pretrained"),
               ("fusion_trained","cnn_trained"),("fusion_trained","hawp_trained"),
               ("anchored","cnn_trained"),("anchored","hawp_trained")]
        groups[group]={"aggregate":aggregates,"rows":rows,"paired":{a+"_vs_"+b:{
            metric:paired(rows,a,b,metric) for metric in ("centerline","junction","wallIoU")}
            for a,b in pairs}}
    report={"generatedAtUtc":utc(),"protocolSha256":sha(STUDY/"protocol.json"),
            "selectionSha256":sha(STUDY/"selection.json"),"groups":groups,
            "scope":config["testScope"],"historicalDecodedResults":read(V2/"results.json"),
            "defaultPlannerChanged":False}
    write(STUDY/"results.json",report)
    protocol()
    print({"finished":"evaluation","fixedTest20":groups["fixedTest20"]["aggregate"]},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","train","evaluate"))
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--device",default="cuda")
    args=parser.parse_args()
    if args.action=="prepare":print(prepare())
    elif args.action=="train":
        if args.arm is None:parser.error("train requires --arm")
        train(args.arm,args.device)
    else:evaluate(args.device)
