"""Restore every public point state and run fresh selected inference on original3."""
import cv2
import numpy as np
import torch
from floorplan_backend.wall_point_refinement.study import ROOT,WORK,STUDY,RUNS,OUTPUT,ARMS,read,write,sha,utc,protocol,load
from floorplan_backend.wall_point_refinement.predict import predict
from floorplan_backend.adaptation_v2.diagnose import CACHE as DEMOS

protocol();selection=read(STUDY/"selection.json");chosen=selection["selected"]["name"]
states=[]
for name in ARMS:
    public=load(name,"cuda").state_dict()
    private=torch.load(RUNS/name/"selected.pt",map_location="cuda",weights_only=True)["state"]
    if not all(torch.equal(public[k],v) for k,v in private.items()):raise ValueError("Nonexact compact state")
    states.append({"name":name,"bitwiseExact":True,"maxAbsoluteError":0.})
records=[]
for sample in read(ROOT/"dist/data/floorplans.json")["samples"]:
    path=ROOT/"dist"/sample["image"]
    cache,output,decoded=predict(path,"cuda")
    frozen=torch.load(DEMOS/(sample["id"]+".pt"),map_location="cpu",weights_only=True)
    errors={}
    for key in ["cubiFeatures","hawpFeatures","baseJunctionLogits","baseWallMargin"]:
        first=cache[key] if isinstance(cache[key],list) else [cache[key]]
        second=frozen[key] if isinstance(frozen[key],list) else [frozen[key]]
        errors[key]=max(float((a.cpu()-b.cpu()).abs().max()) for a,b in zip(first,second))
    height,width=cache["workSize"]
    final=cv2.resize(np.isin(decoded["room_mask"],(2,8)).astype("uint8"),(width,height),
                     interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
    probability=output["junctionLogits"].sigmoid()[0,0].detach().cpu().numpy()
    with np.load(OUTPUT/"diagnostic3"/(sample["id"]+"_"+chosen+".npz"),allow_pickle=False) as evaluated:
        pixel_diff=int(np.count_nonzero(final!=evaluated["final"]))
        probability_error=float(abs(probability-evaluated["probability"]).max())
    if max(errors.values())>1e-5 or pixel_diff or probability_error>1e-5:raise ValueError("Fresh encoder/output mismatch")
    row={"id":sample["id"],"imageSha256":sha(path),"featureErrors":errors,
         "freshVsEvaluatedStructurePixelDifferences":pixel_diff,"pointProbabilityMaxAbsoluteError":probability_error,
         "newPointsUsedToAlterWallDecoder":False}
    records.append(row);print(row,flush=True)
write(STUDY/"runtime_validation.json",{"checkedAtUtc":utc(),"selectionSha256":sha(STUDY/"selection.json"),
    "resultsSha256":sha(STUDY/"results.json"),"compactStateChecks":states,
    "actualFreshInferenceCases":records,"preservedFiles":len(protocol()["preserved"])})
print({"finished":"runtime verification","exactStates":len(states),"actualFreshImages":len(records)},flush=True)
