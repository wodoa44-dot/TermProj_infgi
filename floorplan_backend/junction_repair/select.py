"""Freeze learned checkpoints, then calibrate inference using validation only."""
from pathlib import Path
import numpy as np
import torch
from .study import ROOT,WORK,STUDY,RUNS,ASSETS,ARMS,read,write,sha,utc,protocol,load,cached,V2
from .inference import sparse_model,image_tensor,verified_lines,line_support,rescore,line_mask
from ..single_model_ablation.model import make,inputs
from ..single_model_ablation.metrics import measure,aggregate
from ..single_model_ablation.portable import load as old_load
from ..adaptation_v2.features import targets


def dump_native(model,path):
    official=make("hawp_only","cpu").state_dict()
    state={key:value.detach().cpu() for key,value in model.state_dict().items()}
    arrays={}
    for key,value in state.items():
        if torch.any(value!=official[key]):
            dtype=torch.float64 if value.is_floating_point() else torch.int64
            arrays["offset::"+key]=(value.to(dtype)-official[key].to(dtype)).numpy()
    np.savez_compressed(path,**arrays)
    restored={key:value.clone() for key,value in official.items()}
    for operation,value in arrays.items():
        key=operation.split("::",1)[1];delta=torch.from_numpy(value.copy())
        restored[key]=(restored[key].to(delta.dtype)+delta).to(restored[key].dtype)
    if not all(torch.equal(restored[key],value) for key,value in state.items()):raise ValueError("Nonexact mixed-head artifact")
    return {"path":str(path.relative_to(ROOT)),"sha256":sha(path),"bytes":path.stat().st_size,"bitwiseExact":True}


def calibrate(model,examples,device):
    config=protocol();grid=config["integrationGrid"]
    images={s["id"]:image_tensor(WORK/s["image"],device) for s,c in examples}
    rooms={s["id"]:targets(s,c,device="cpu")[1][0] for s,c in examples}
    with torch.no_grad():
        probabilities={s["id"]:model(inputs(c,"hawp_only",device))["lineLogits"].sigmoid() for s,c in examples}
    outputs={};alpha_rows=[]
    for alpha in grid["junctionAlpha"]:
        detector=sparse_model(model,device,alpha);rows=[];per_case={}
        for sample,cache in examples:
            lines,scores=verified_lines(detector,images[sample["id"]],cache["workSize"])
            per_case[sample["id"]]=(lines,scores)
            rows.append(measure(line_mask(lines,scores,cache["workSize"]),None,rooms[sample["id"]],cache["workSize"]))
        values=aggregate(rows);score=.6*(values["centerline"] or 0)+.4*(values["junction"] or 0)
        alpha_rows.append({"alpha":alpha,"score":score,"aggregate":values})
        outputs[alpha]=per_case
        print({"calibrateAlpha":alpha,"score":score,"C":values["centerline"],"J":values["junction"]},flush=True)
        del detector
    best_alpha=max(alpha_rows,key=lambda row:row["score"])["alpha"]
    rows=[]
    alphas=list(dict.fromkeys([best_alpha,0]))
    for alpha in alphas:
        for exponent in grid["supportExponent"]:
            for radius in grid["supportRadius512"]:
                if exponent==0 and radius!=0:continue
                metrics=[]
                for sample,cache in examples:
                    lines,scores=outputs[alpha][sample["id"]]
                    support=line_support(probabilities[sample["id"]],lines,cache["workSize"],radius)
                    adjusted=rescore(scores,support,exponent)
                    metrics.append(measure(line_mask(lines,adjusted,cache["workSize"]),None,rooms[sample["id"]],cache["workSize"]))
                values=aggregate(metrics);score=.6*(values["centerline"] or 0)+.4*(values["junction"] or 0)
                rows.append({"alpha":alpha,"exponent":exponent,"radius512":radius,"score":score,"aggregate":values})
                print({"calibrateSupport":rows[-1]},flush=True)
    chosen=max(rows,key=lambda row:row["score"])
    return {"alphaCandidates":alpha_rows,"supportCandidates":rows,"selected":chosen,"usedPartitions":["validation"]}


def run(device="cuda"):
    config=protocol()
    records={}
    for family,conditions in ARMS.items():
        for condition in conditions:
            name=family+"_"+condition;report=read(STUDY/(name+"_training.json"))
            if not report.get("finishedAtUtc") or report["protocolSha256"]!=sha(STUDY/"protocol.json"):
                raise ValueError("Finish every frozen training arm")
            if sha(ROOT/report["portablePath"])!=report["portableSha256"]:raise ValueError("Changed learned weights")
            records[name]={"checkpointSha256":report["selectedCheckpointSha256"],"portablePath":report["portablePath"],
                           "portableSha256":report["portableSha256"],"selected":report["selected"],
                           "shadowSelected":report["shadowSelected"],"parameterDelta":report["selectedParameterAbsoluteDelta"]}
    selected={family:max([family+"_"+c for c in conditions if c!="legacy"],
                         key=lambda name:records[name]["selected"]["score"]) for family,conditions in ARMS.items()}
    # The addendum is fixed before decoder search or new benchmark inference.
    addendum={"frozenAtUtc":utc(),"trainingProtocolSha256":sha(STUDY/"protocol.json"),"sourceSha256":sha(__file__),
        "decoderGrid":config["integrationGrid"],
        "denseExpertPolicy":"Use the same condition's shadow validation checkpoint for the line decoder, and its point-aware selected checkpoint for the junction head. This separates two already-recorded validation-selected tasks; no further optimization.",
        "sources":["old_hawp","repaired_hawp"],"fixedLineThreshold":.05,"fixedPointThreshold":.5,
        "testUsed":False}
    plan=STUDY/"integration_protocol.json"
    if plan.exists():raise ValueError("Preserve a completed/interrupted integration search")
    write(plan,addendum)
    models_path=STUDY/"model_selection.json"
    write(models_path,{"frozenAtUtc":utc(),"records":records,"selectedModels":selected,"testUsed":False,
                       "protocolSha256":sha(STUDY/"protocol.json")})
    name=selected["hawp"]
    repaired=load(name,device)
    shadow_path=RUNS/name/"shadow_selected.pt"
    shadow=torch.load(shadow_path,map_location=device,weights_only=True)["state"]
    line_state={key[len("hawp_lines."):]:value for key,value in shadow.items() if key.startswith("hawp_lines.")}
    repaired.hawp_lines.load_state_dict(line_state,strict=True)
    ASSETS.mkdir(parents=True,exist_ok=True)
    mixed=dump_native(repaired,ASSETS/"hawp_integrated_native.npz")
    mixed.update(junctionSource=name,junctionCheckpointSha256=records[name]["checkpointSha256"],
                 lineSource=name,lineCheckpointSha256=sha(shadow_path),
                 lineEpoch=records[name]["shadowSelected"]["epoch"],junctionEpoch=records[name]["selected"]["epoch"])
    examples=[(s,cached(s)) for s in read(V2/"manifest.json")["samples"] if s["partition"]=="validation"]
    calibrations={"old_hawp":calibrate(old_load("hawp_only",device),examples,device),
                  "repaired_hawp":calibrate(repaired,examples,device)}
    result={"frozenAtUtc":utc(),"selectedModels":selected,"modelRecords":records,
            "integrationProtocolSha256":sha(plan),"modelSelectionSha256":sha(models_path),
            "mixedHeadArtifact":mixed,"decoderCalibration":calibrations,
            "testUsed":False,"sourceSha256":sha(__file__),"trainingProtocolSha256":sha(STUDY/"protocol.json")}
    write(STUDY/"selection.json",result)
    print({"selectedModels":selected,"decoder":{k:v["selected"] for k,v in calibrations.items()}},flush=True)


if __name__=="__main__":
    run()
