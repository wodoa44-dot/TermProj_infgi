"""Build an offline comparison of measured outputs, with no runtime services."""
import base64
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .study import ROOT,WORK,STUDY,OUTPUT,read,write,sha,utc,protocol

VISUAL=[
    "hawp_official","hawp_previous","hawp_balanced","hawp_retained",
    "old_integrated","repaired_integrated","current_v2","fusion_legacy",
    "fusion_balanced","fusion_retained"]
LABELS={
    "hawp_official":"HAWP official",
    "hawp_previous":"HAWP previous trained (epoch 8)",
    "hawp_legacy":"HAWP matched legacy loss",
    "hawp_stable":"HAWP stable loss only",
    "hawp_balanced":"HAWP positive weight ×8",
    "hawp_retained":"HAWP positive ×8 + retention",
    "old_integrated":"Previous HAWP + line integration",
    "repaired_integrated":"Repaired HAWP + line integration",
    "pretrained_system":"Preserved pretrained system",
    "v1_joint":"Preserved v1 joint system",
    "v2_control":"Preserved v2 data-aligned control",
    "current_v2":"Preserved v2 anchored system",
    "previous_fusion":"Previous matched joint fusion",
    "fusion_legacy":"Fusion matched legacy loss",
    "fusion_balanced":"Fusion positive weight ×8",
    "fusion_retained":"Fusion positive ×8 + retention"}
COLORS={"legacy":"#64748b","stable":"#b45309","balanced":"#087f8c","retained":"#6342ca"}


def uri(array,kind="mask"):
    """Encode measured pixels, keeping binary masks exact and confidence native."""
    data=np.asarray(array)
    if kind=="image":
        image=Image.fromarray(data.astype("uint8"));format="JPEG";mime="jpeg";options={"quality":88}
    elif kind=="heatmap":
        rgba=np.empty((*data.shape,4),dtype="uint8")
        rgba[:,:,0]=241;rgba[:,:,1]=102;rgba[:,:,2]=21
        rgba[:,:,3]=np.rint(np.clip(data,0,1)*220).astype("uint8")
        image=Image.fromarray(rgba);format="PNG";mime="png";options={"optimize":True}
    else:
        rgba=np.zeros((*data.shape,4),dtype="uint8")
        rgba[data.astype(bool)]=(12,103,211,220) if kind=="mask" else (0,149,98,190)
        image=Image.fromarray(rgba);format="PNG";mime="png";options={"optimize":True}
    stream=io.BytesIO();image.save(stream,format=format,**options)
    return "data:image/"+mime+";base64,"+base64.b64encode(stream.getvalue()).decode()


def small_metrics(value):
    return {key:value.get(key) for key in ["centerline","junction","wallIoU","nativeJunctionF1",
        "resampledJunctionF1","proposalJunctionF1","returnedVerifiedCandidates","acceptedVerifiedLines",
        "meanLearnedSupport","doorMasksUnchanged","newWallInPredictedOpenings"]}


def build():
    frozen=protocol()
    results=read(STUDY/"results.json")
    groups={};images=[]
    for group,source in results["groups"].items():
        rows=[]
        for original in source["rows"]:
            height,width=original["workSize"];path=WORK/original["imagePath"]
            if sha(path)!=original["imageSha256"]:raise ValueError("Changed report input")
            preview=np.asarray(Image.open(path).convert("RGB").resize((width,height),Image.Resampling.LANCZOS))
            truth_path=OUTPUT/group/(original["id"]+"_truth.npz")
            with np.load(truth_path,allow_pickle=False) as truth:
                truth_image=uri(truth["structure"],"truth")
            arms={}
            for name,arm in original["arms"].items():
                row={"raw":small_metrics(arm["raw"]),"final":small_metrics(arm["final"]),
                     "point":arm["point"],"proposalPoint":arm["proposalPoint"]}
                if name in VISUAL:
                    cache_path=OUTPUT/group/(original["id"]+"_"+name+".npz")
                    with np.load(cache_path,allow_pickle=False) as cache:
                        row["images"]={key:uri(cache[key],"heatmap" if "Probability" in key or key=="probability" else "mask")
                                       for key in ["raw","final","probability","proposalProbability"]}
                        images.append({"group":group,"id":original["id"],"model":name,
                            "cacheSha256":sha(cache_path),"rawPixels":int(cache["raw"].sum()),
                            "finalPixels":int(cache["final"].sum()),"workSize":[height,width],
                            "nativeHeatmapShape":list(cache["probability"].shape)})
                arms[name]=row
            rows.append({key:original[key] for key in ["id","workSize","imageSha256","labelsSha256"]} |
                {"image":uri(preview,"image"),"truthImage":truth_image,"arms":arms})
        groups[group]={"aggregate":source["aggregate"],"paired":source["paired"],"rows":rows}
    training={p.stem.removesuffix("_training"):read(p) for p in STUDY.glob("*_training.json")}
    diagnosis=read(STUDY/"diagnosis.json")
    old=read(ROOT/"docs/single_model_ablation/results.json")
    payload={"generatedAtUtc":results["generatedAtUtc"],"groups":groups,"labels":LABELS,"visualModels":VISUAL,
        "selection":read(STUDY/"selection.json"),"training":training,
        "diagnosis":{k:diagnosis[k] for k in ["targetAndLossSummary","sparseHeadSwaps","clampGradientExamples","findings"]},
        "protocol":{k:v for k,v in frozen.items() if k not in ["preserved"]},
        "preservedFiles":len(frozen["preserved"]),"historicalRaw":{k:v["aggregate"] for k,v in old["groups"].items()},
        "runtime":read(STUDY/"runtime_validation.json"),"resultSha256":sha(STUDY/"results.json"),
        "scope":results["scope"]}
    template=(Path(__file__).parent/"report_template.html").read_text()
    if template.count("__REPAIR_DATA__")!=1:raise ValueError("Invalid report placeholder")
    encoded=json.dumps(payload,separators=(",",":"),allow_nan=False).replace("</","<\\/")
    output=template.replace("__REPAIR_DATA__",encoded)
    destination=ROOT/"JunctionRepair.html";destination.write_text(output)
    write(STUDY/"report_build.json",{"builtAtUtc":utc(),"htmlPath":destination.name,"htmlSha256":sha(destination),
        "bytes":destination.stat().st_size,"resultsSha256":sha(STUDY/"results.json"),
        "selectionSha256":sha(STUDY/"selection.json"),"templateSha256":sha(Path(__file__).parent/"report_template.html"),
        "builderSha256":sha(__file__),"groups":{k:len(v["rows"]) for k,v in groups.items()},
        "visualModels":VISUAL,"embeddedOutputs":images,"runtimeNetworkRequests":0,
        "imagePreview":"JPEG rendering only; all measurements use original PNG/SVG. Binary output overlays are lossless PNG.",
        "inBrowserInference":False,"oldAssetsPreserved":bool(protocol())})
    print({"html":str(destination),"bytes":destination.stat().st_size,"embeddedCases":sum(len(g["rows"]) for g in groups.values()),
           "visualModelCount":len(VISUAL),"sha256":sha(destination)},flush=True)


if __name__=="__main__":
    build()
