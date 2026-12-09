"""Embed measured walls and point outputs in a single offline study HTML."""
import json
from pathlib import Path
import re
import numpy as np
from PIL import Image
from .study import ROOT,WORK,STUDY,OUTPUT,ARMS,read,write,sha,utc,protocol
from ..junction_repair.report import uri

LABELS={
 "pretrained_system":"Official pretrained system",
 "current_v2":"Preserved v2 anchored system",
 "fusion_retained":"Previous repaired fusion",
 "wall_locked_official":"Frozen v2 walls + official point prior",
 "affine_fixed":"Affine confidence control · fixed width",
 "affine_scaled":"Affine confidence control · scaled width",
 "cnn_scaled":"CNN point correction · scaled width",
 "fusion_fixed":"CNN+HAWP point Gate · fixed width",
 "fusion_scaled_w1":"CNN+HAWP Gate · scaled / positive ×1",
 "fusion_scaled_w2":"CNN+HAWP Gate · scaled / positive ×2",
 "fusion_scaled_w4":"CNN+HAWP Gate · scaled / positive ×4",
 "fusion_scaled_keep":"CNN+HAWP Gate · scaled / ×2 + retention"}


def build():
    config=protocol();result=read(STUDY/"results.json");selection=read(STUDY/"selection.json")
    chosen=result["selectedModel"]
    visual=list(dict.fromkeys(["pretrained_system","current_v2","fusion_retained","wall_locked_official",chosen,"cnn_scaled"]))
    if len(visual)<6:visual.append("fusion_scaled_w2")
    groups={};assets=[]
    for group,values in result["groups"].items():
        rows=[]
        for row in values["rows"]:
            path=WORK/row["imagePath"];h,w=row["workSize"]
            if sha(path)!=row["imageSha256"]:raise ValueError("Changed preview input")
            image=np.asarray(Image.open(path).convert("RGB").resize((w,h),Image.Resampling.LANCZOS))
            old_folder=WORK/"cache/junction_repair"/group
            with np.load(old_folder/(row["id"]+"_truth.npz"),allow_pickle=False) as truth:
                truth_image=uri(truth["structure"],"truth")
            arms={}
            with np.load(old_folder/(row["id"]+"_current_v2.npz"),allow_pickle=False) as v2:
                hint=uri(v2["probability"],"heatmap")
            for name,arm in row["arms"].items():
                value={"final":arm["final"],"point":arm["point"],
                    "geometryPoint":row["arms"]["current_v2"]["point"] if name in ARMS or name=="wall_locked_official" else arm["point"]}
                if name in visual:
                    folder=OUTPUT/group if name in ARMS or name=="wall_locked_official" else old_folder
                    file=folder/(row["id"]+"_"+name+".npz")
                    with np.load(file,allow_pickle=False) as cache:
                        probability=uri(cache["probability"],"heatmap")
                        value["images"]={"final":uri(cache["final"]),"probability":probability,
                            "geometryProbability":hint if name in ARMS or name=="wall_locked_official" else probability}
                        assets.append({"group":group,"id":row["id"],"model":name,"cachePath":str(file.relative_to(WORK)),
                            "cacheSha256":sha(file),"finalPixels":int(cache["final"].sum()),
                            "pointGrid":list(cache["probability"].shape)})
                arms[name]=value
            rows.append({k:row[k] for k in ["id","workSize","imageSha256","wallEquality"]} |
                        {"image":uri(image,"image"),"truthImage":truth_image,"arms":arms})
        groups[group]={"rows":rows,"aggregate":values["aggregate"],"paired":values["paired"]}
    training=[]
    for name in ARMS:
        report=read(STUDY/(name+"_training.json"))
        training.append({k:report[k] for k in ["name","config","parameterCount","seconds","selected","referenceValidation"]}|
           {"epochs":[{k:epoch[k] for k in ["epoch","meanLoss","validation"]} for epoch in report["epochs"]]})
    mode=next(r for r in training if r["name"]==chosen)["config"]["mode"]
    architecture="Validation selected "+LABELS[chosen]+" at epoch "+str(selection["selected"]["epoch"])+", with "+format(selection["selected"]["parameters"],",")+" trainable point parameters. "
    architecture+=("Its point Gate uses both frozen CNN and HAWP features." if mode=="fusion" else "Its point correction uses CNN features only." if mode=="cnn" else "It is confidence recalibration only; no learned spatial Gate is selected.")
    architecture+=" The v2 wall expert, its old junction hints and its final graph decoder remain unchanged."
    payload={"generatedAtUtc":result["generatedAtUtc"],"groups":groups,"selectedModel":chosen,
        "visualModels":visual,"labels":LABELS,"training":training,"architecture":architecture,
        "runtime":read(STUDY/"runtime_validation.json"),"preservedFiles":len(config["preserved"]),
        "resultsSha256":sha(STUDY/"results.json"),"selectionSha256":sha(STUDY/"selection.json")}
    old_template=(ROOT/"floorplan_backend/junction_repair/report_template.html").read_text()
    css=re.search(r"<style>(.*?)</style>",old_template,re.S)[1]
    template=Path(__file__).with_name("report_template.html").read_text()
    assert template.count("__DATA__")==1 and template.count("__STYLE__")==1
    content=template.replace("__STYLE__",css).replace("__DATA__",json.dumps(payload,separators=(",",":"),allow_nan=False).replace("</","<\\/"))
    destination=ROOT/"WallPointRefinement.html";destination.write_text(content)
    write(STUDY/"report_build.json",{"builtAtUtc":utc(),"path":destination.name,"bytes":destination.stat().st_size,
        "htmlSha256":sha(destination),"resultsSha256":sha(STUDY/"results.json"),"selectionSha256":sha(STUDY/"selection.json"),
        "builderSha256":sha(__file__),"templateSha256":sha(Path(__file__).with_name("report_template.html")),
        "reusedCssSha256":__import__("hashlib").sha256(css.encode()).hexdigest(),
        "visualModels":visual,"cases":23,"assets":assets,"inBrowserInference":False,
        "runtimeExternalAssets":0,"oldFilesPreserved":bool(protocol())})
    print({"html":str(destination),"bytes":destination.stat().st_size,"sha256":sha(destination),"visualModels":visual})


if __name__=="__main__":build()
