"""Embed actual masks, graph inputs, nodes and edges in one offline HTML."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .study import ROOT,WORK,STUDY,OUTPUT,read,write,sha,utc,protocol
from ..junction_repair.report import uri

VISUAL=["locked","official_matched","integrated","zero_input","shifted_input"]
LABELS={"locked":"Before: detached refined points","official_matched":"Control: official point confidence",
    "integrated":"After: refined points drive graph","zero_input":"Intervention: zero graph input",
    "shifted_input":"Intervention: shifted graph input","refined_raw":"Raw refined = selected"}
GRAPH_KEYS=["nodes","edges","workSize","coordinateSystem"]


def build():
    """All image overlays come from measured arrays; all vectors are actual edges."""
    protocol();results=read(STUDY/"results.json");groups={};assets=[]
    for group,values in results["groups"].items():
        rows=[]
        for original in values["rows"]:
            height,width=original["workSize"];path=WORK/original["imagePath"]
            if sha(path)!=original["imageSha256"]:raise ValueError("Changed original image")
            preview=np.asarray(Image.open(path).convert("RGB").resize((width,height),Image.Resampling.LANCZOS))
            with np.load(WORK/"cache/junction_repair"/group/(original["id"]+"_truth.npz"),allow_pickle=False) as truth:
                truth_image=uri(truth["structure"],"truth")
            with np.load(OUTPUT/group/(original["id"]+"_point.npz"),allow_pickle=False) as point:
                point_image=uri(point["probability"],"heatmap")
            arms={}
            for name in VISUAL:
                source=original["arms"][name];cache_path=OUTPUT/group/(original["id"]+"_"+name+".npz")
                with np.load(cache_path,allow_pickle=False) as measured:
                    images={"wall":uri(measured["final"]),"graphInput":uri(measured["graphInput"],"heatmap")}
                    assets.append({"group":group,"id":original["id"],"arm":name,"cacheSha256":sha(cache_path),
                        "wallPixels":int(measured["final"].sum()),"graphPixels":int(measured["graph"].sum())})
                arms[name]={k:source[k] for k in ["metrics","roomPixelChangesVsLocked",
                    "changedEdgeGeometryVsLocked","physicalChecks"]}
                arms[name].update(graph={k:source["graph"][k] for k in GRAPH_KEYS if k in source["graph"]},images=images)
            rows.append({k:original[k] for k in ["id","workSize","imageSha256","labelsSha256","neuralPoint","causal"]}|
                {"image":uri(preview,"image"),"truthImage":truth_image,"pointImage":point_image,"arms":arms})
        groups[group]={k:values[k] for k in ["aggregate","paired","neuralPointF1","causalChangedCases"]}|{"rows":rows}
    payload={"groups":groups,"visual":VISUAL,"labels":LABELS,"selection":read(STUDY/"selection.json"),
        "search":read(STUDY/"validation_search.json")["candidates"],
        "resultsSha256":sha(STUDY/"results.json"),"protocolSha256":sha(STUDY/"protocol.json"),
        "runtime":read(STUDY/"runtime_validation.json"),"cli":read(STUDY/"cli_validation.json"),
        "allNeuralProbabilitiesBitwiseUnchanged":results["allNeuralProbabilitiesBitwiseUnchanged"],
        "preservedFiles":results["historicalFilesUnchanged"],"generatedAtUtc":results["generatedAtUtc"]}
    template=Path(__file__).with_name("report_template.html").read_text()
    if template.count("__GRAPH_DATA__")!=1:raise ValueError("Invalid data placeholder")
    encoded=json.dumps(payload,separators=(",",":"),allow_nan=False).replace("</","<\\/")
    destination=ROOT/"WallGraphIntegration.html";destination.write_text(template.replace("__GRAPH_DATA__",encoded))
    write(STUDY/"report_build.json",{"builtAtUtc":utc(),"htmlPath":destination.name,"htmlSha256":sha(destination),
        "bytes":destination.stat().st_size,"resultsSha256":sha(STUDY/"results.json"),
        "builderSha256":sha(__file__),"templateSha256":sha(Path(__file__).with_name("report_template.html")),
        "groups":{k:len(v["rows"]) for k,v in groups.items()},"visualArms":VISUAL,"embeddedOutputs":assets,
        "browserModelInference":False,"runtimeAssetRequests":0,"historicalFilesUnchanged":bool(protocol()),
        "preview":"JPEG image preview only. Measurements use original PNG/SVG; masks and graph-input confidence are lossless PNG encodings; edges are actual measured JSON vectors."})
    print({"html":destination.name,"bytes":destination.stat().st_size,"sha256":sha(destination)},flush=True)


if __name__=="__main__":build()
