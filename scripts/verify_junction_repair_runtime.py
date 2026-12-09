"""Check all compact states and fresh encoder/final outputs on the original3."""
import cv2
import numpy as np
import torch
from floorplan_backend.junction_repair.study import ROOT,WORK,STUDY,RUNS,OUTPUT,read,write,utc,sha,protocol,load,ARMS
from floorplan_backend.junction_repair.evaluate import mixed_model
from floorplan_backend.junction_repair.predict import predict
from floorplan_backend.single_model_ablation.model import make,inputs
from floorplan_backend.adaptation_v2.diagnose import CACHE as DIAGNOSTIC
from floorplan_backend.gate_learning.cache import to_device

protocol()
selection=read(STUDY/"selection.json")
states=[]
for family,conditions in ARMS.items():
    for condition in conditions:
        name=family+"_"+condition
        public=load(name,"cuda").state_dict()
        private=torch.load(RUNS/name/"selected.pt",map_location="cuda",weights_only=True)["state"]
        error=max(float((public[k].float()-v.float()).abs().max()) for k,v in private.items())
        if error:raise ValueError("Nonexact public checkpoint: "+name)
        states.append({"name":name,"bitwiseExact":all(torch.equal(public[k],v) for k,v in private.items()),
                       "maxAbsoluteError":error})
mixed=mixed_model(selection["mixedHeadArtifact"],"cuda").state_dict()
source=load(selection["selectedModels"]["hawp"],"cuda").state_dict()
shadow=torch.load(RUNS/selection["selectedModels"]["hawp"]/"shadow_selected.pt",map_location="cuda",weights_only=True)["state"]
expected={k:shadow[k] if k.startswith("hawp_lines.") else v for k,v in source.items()}
if not all(torch.equal(mixed[k],v) for k,v in expected.items()):raise ValueError("Mixed lineage mismatch")
states.append({"name":"hawp_integrated","bitwiseExact":True,"maxAbsoluteError":0.})
records=[]
for sample in read(ROOT/"dist/data/floorplans.json")["samples"]:
    path=ROOT/"dist"/sample["image"]
    frozen=torch.load(DIAGNOSTIC/(sample["id"]+".pt"),map_location="cpu",weights_only=True)
    for arm,reference in [("hawp_retained","hawp_retained"),("hawp_integrated","repaired_integrated"),
                          ("fusion_retained","fusion_retained")]:
        features,output,proposal,raw,final,lines=predict(path,arm,"cuda")
        keys=["hawpFeatures"] if arm.startswith("hawp") else ["cubiFeatures","hawpFeatures","baseWallMargin","baseJunctionLogits"]
        errors={}
        for key in keys:
            first=features[key] if isinstance(features[key],list) else [features[key]]
            second=frozen[key] if isinstance(frozen[key],list) else [frozen[key]]
            errors[key]=max(float((a.cpu()-b.cpu()).abs().max()) for a,b in zip(first,second))
        with np.load(OUTPUT/"diagnostic3"/(sample["id"]+"_"+reference+".npz"),allow_pickle=False) as cached:
            raw_diff=int(np.count_nonzero(raw!=cached["raw"]))
            final_diff=int(np.count_nonzero(final!=cached["final"]))
            probability=output["junctionLogits"].sigmoid().amax(1)[0].detach().cpu().numpy()
            proposal_probability=proposal["junctionLogits"].sigmoid().amax(1)[0].detach().cpu().numpy()
            error=float(abs(probability-cached["probability"]).max())
            proposal_error=float(abs(proposal_probability-cached["proposalProbability"]).max())
        if max(errors.values())>1e-5 or raw_diff or final_diff or error>1e-5 or proposal_error>1e-5:
            raise ValueError(str((arm,sample["id"],errors,raw_diff,final_diff,error,proposal_error)))
        row={"arm":arm,"id":sample["id"],"imageSha256":sha(path),"featureMaxAbsoluteErrors":errors,
             "freshVsEvaluatedRawPixelDifferences":raw_diff,"freshVsEvaluatedFinalPixelDifferences":final_diff,
             "junctionProbabilityMaxAbsoluteError":error,"actualProposalProbabilityMaxAbsoluteError":proposal_error,
             "actualModelFreshImageInference":True}
        records.append(row);print(row,flush=True)
result=read(STUDY/"results.json")
opening_checks=[{"group":group,"id":row["id"],"arm":name,
                 "doorMasksUnchanged":arm["final"]["doorMasksUnchanged"],
                 "newWallInPredictedOpenings":arm["final"]["newWallInPredictedOpenings"]}
                for group,values in result["groups"].items() for row in values["rows"]
                for name,arm in row["arms"].items() if "doorMasksUnchanged" in arm["final"]]
if not all(r["doorMasksUnchanged"] and r["newWallInPredictedOpenings"]==0 for r in opening_checks):
    raise ValueError("Opening protection regression")
write(STUDY/"runtime_validation.json",{"checkedAtUtc":utc(),"selectionSha256":sha(STUDY/"selection.json"),
    "resultsSha256":sha(STUDY/"results.json"),"compactStateChecks":states,"freshImageChecks":records,
    "openingProtectionChecks":len(opening_checks),"allOpeningsProtected":True,
    "preservedFiles":len(protocol()["preserved"]),"oldAppsChanged":False,
    "scope":"Nine real fresh model/image paths on the original3; all seven public learned states and the mixed-head state."})
print({"finished":"runtime verification","states":len(states),"freshPaths":len(records),
       "openingChecks":len(opening_checks)},flush=True)
