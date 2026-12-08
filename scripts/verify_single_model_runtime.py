"""Verify committed single-model weights against fresh inference on all3 demos."""
import json
import numpy as np
import torch
from floorplan_backend.single_model_ablation.study import ROOT,WORK,STUDY,RUNS,read,write,utc,protocol,sha,cached,V2
from floorplan_backend.single_model_ablation.portable import load,extract
from floorplan_backend.single_model_ablation.model import make,inputs,raster
from floorplan_backend.single_model_ablation.metrics import heatmap_points
from floorplan_backend.adaptation_v2.diagnose import CACHE as DIAGNOSTIC
from floorplan_backend.adaptation_v2.artifacts import load as v2_load
from floorplan_backend.gate_learning.cache import to_device

protocol()
records=[]
for arm in ("cnn_only","hawp_only"):
    portable=load(arm,"cuda")
    original=make(arm,"cuda").eval()
    original.load_state_dict(torch.load(RUNS/arm/"selected.pt",map_location="cuda",weights_only=True)["state"])
    state_error=max(float((portable.state_dict()[name].float()-value.float()).abs().max())
                    for name,value in original.state_dict().items())
    for sample in read(ROOT/"dist/data/floorplans.json")["samples"]:
        path=ROOT/"dist"/sample["image"]
        fresh=extract(path,arm,"cuda")
        shared=torch.load(DIAGNOSTIC/(sample["id"]+".pt"),map_location="cpu",weights_only=True)
        frozen=inputs(shared,arm,"cuda")
        key="cubiFeatures" if arm=="cnn_only" else "hawpFeatures"
        first=fresh[key] if isinstance(fresh[key],list) else [fresh[key]]
        second=frozen[key] if isinstance(frozen[key],list) else [frozen[key]]
        feature_error=max(float((a-b).abs().max()) for a,b in zip(first,second))
        with torch.inference_mode():
            prediction=portable(fresh);reference=portable(frozen);selected=original(frozen)
        mask,wall=raster(prediction,fresh,arm)
        baseline,_=raster(reference,shared,arm)
        logits_key="wallLogits" if arm=="cnn_only" else "lineLogits"
        prediction_error=float((reference[logits_key]-selected[logits_key]).abs().max())
        differences=int(np.count_nonzero(mask!=baseline))
        if state_error>1e-6 or feature_error>1e-5 or prediction_error>1e-4 or differences:
            print({"mismatch":arm,"id":sample["id"],"stateError":state_error,"featureError":feature_error,"logitError":prediction_error,"pixelDifferences":differences},flush=True)
            raise ValueError("Single-model image/compact-weight mismatch")
        row={"arm":arm,"id":sample["id"],"imageSha256":sha(path),
             "inputKeys":list(fresh),"portableStateMaxAbsoluteError":state_error,
             "freshVsCacheFeatureMaxAbsoluteError":feature_error,
             "portableVsSelectedLogitMaxAbsoluteError":prediction_error,
             "freshVsCachedStructurePixelDifferences":differences,
             "wallAreaSupported":wall is not None}
        records.append(row);print(row,flush=True)
# Post-hoc confidence audit: record failures without changing the fixed threshold.
models={"cnn_pretrained":make("cnn_only","cuda").eval(),"hawp_pretrained":make("hawp_only","cuda").eval(),
        "cnn_trained":load("cnn_only","cuda"),"hawp_trained":load("hawp_only","cuda"),
        "fusion_trained":load("fusion","cuda"),"anchored":v2_load("anchored","cuda")}
audit=[]
for sample in [s for s in read(V2/"manifest.json")["samples"] if s["partition"]=="test"]:
    from scipy import ndimage
    from floorplan_backend.adaptation_v2.features import targets
    from floorplan_backend.structure_metrics import match_points
    cache=cached(sample);row={"id":sample["id"],"arms":{}}
    truth,_=targets(sample,cache,device="cpu",allow_test=True)
    for name,model in models.items():
        mode="cnn_only" if name.startswith("cnn_") else "hawp_only" if name.startswith("hawp_") else "fusion"
        batch=to_device(cache,"cuda") if mode=="fusion" else inputs(cache,mode,"cuda")
        with torch.inference_mode():prediction=model(batch)
        probability=prediction["junctionLogits"].sigmoid()
        array=probability.amax(1)[0].detach().cpu().numpy()
        maxima=(array>=.5)&(array==ndimage.maximum_filter(array,3))
        labels,count=ndimage.label(maxima,np.ones((3,3)))
        centers=ndimage.center_of_mass(maxima,labels,range(1,count+1)) if count else []
        points=np.asarray([[x*128/array.shape[1],y*128/array.shape[0]] for y,x in centers]).reshape(-1,2)
        native_score=match_points(points,heatmap_points(truth["shapeJunction"]),np.hypot(128,128)*.01)[1]
        reduced=torch.nn.functional.interpolate(probability,(128,128),mode="bilinear",align_corners=False)
        row["arms"][name]={"maxJunctionProbability":float(probability.max()),
                          "maxProbabilityAfter128Resampling":float(reduced.max()),
                          "detectedPointsAtFixedThreshold":len(heatmap_points(probability)),
                          "nativeGridDetectedPoints":len(points),"nativeGridJunctionF1":native_score["f1"]}
    audit.append(row)
write(STUDY/"runtime_validation.json",{"checkedAtUtc":utc(),"actualModelAndActualImages":True,
     "independentFreshEncoderInferenceCases":len(records),"records":records,
     "confidenceAuditScope":"Post-hoc fixed-threshold diagnostic on reused test20; no threshold changes, training or selection. Supplemental native-grid NMS3 then normalized-coordinate matching, without probability resampling; interpret within-model before/after, not as resolution-matched architecture proof.",
     "confidenceAudit":audit,"preservedSourcesRechecked":bool(protocol())})
print({"freshInferenceCases":len(records),"confidenceAudit":{name:{
    "casesWithNoDetectedPoint":sum(r["arms"][name]["detectedPointsAtFixedThreshold"]==0 for r in audit),
    "largestPeak":max(r["arms"][name]["maxJunctionProbability"] for r in audit)} for name in models}},flush=True)
