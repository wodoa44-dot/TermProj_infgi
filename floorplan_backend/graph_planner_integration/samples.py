"""Build actual graph-driven planner samples while preserving preceding releases."""
from copy import deepcopy
import json
import cv2,numpy as np,torch
from PIL import Image
from .geometry import graph_constraints,MODEL_ID
from ..wall_graph_integration.study import ROOT,WORK,STUDY as GRAPH,OUTPUT,read,write,sha,utc,protocol
from ..adaptation_v2.diagnose import CACHE
from ..gate_learning.cache import unpack_evidence
from ..fragment_service import export_fragment

STUDY=ROOT/"docs/graph_planner_integration"
DEST=ROOT/"dist/data/graph_samples.json"


def export_sample(base,evidence,decoded):
    """Only predicted class2 wall geometry changes; every other layer is copied."""
    exported=export_fragment(evidence,decoded)
    mask_only=[w for w in exported["walls"] if w.get("classId")==2]+[
        deepcopy(w) for w in base["walls"] if w.get("classId")!=2]
    walls,graph,metadata=graph_constraints(mask_only,decoded["room_mask"],decoded["icon_mask"],decoded["graph"],base["imageSize"])
    sample=deepcopy(base)
    sample.update(walls=walls,wallGraph=graph,graphConstraints=metadata,graphPlannerVersion="refined_graph",
        geometrySource="Refined-junction wall graph + preserved raster contour walls",
        note="Actual model geometry. Calibrate a known length and review door hinges before furniture planning.",
        graphPlannerSelection={"modelId":MODEL_ID,"graphSelectionSha256":sha(GRAPH/"selection.json"),
            "newNeuralTraining":False,"neuralOutputsUnchanged":True})
    sample["wallGeometryVersions"]={
        "current_v2":{"label":"Before: existing v2 contour walls","walls":deepcopy(base["walls"]),"wallGraph":None,
            "geometrySource":base["geometrySource"]},
        "refined_mask":{"label":"Control: refined decoder masks only","walls":mask_only,"wallGraph":None,
            "geometrySource":"Refined decoder masks; legacy contour exporter"},
        "refined_graph":{"label":"After: refined graph constraints","walls":deepcopy(walls),"wallGraph":deepcopy(graph),
            "geometrySource":sample["geometrySource"]}}
    return sample


def build():
    protocol();old=read(ROOT/"dist/data/adapted_samples.json");results=read(GRAPH/"results.json")
    rows={r["id"]:r for r in results["groups"]["diagnostic3"]["rows"]};samples=[]
    for base in old["samples"]:
        row=rows[base["id"]];cache=torch.load(CACHE/(base["id"]+".pt"),map_location="cpu",weights_only=True)
        with np.load(OUTPUT/"diagnostic3"/(base["id"]+"_integrated.npz"),allow_pickle=False) as measured:
            decoded={"room_mask":measured["rooms"].copy(),"icon_mask":measured["icons"].copy(),"graph":deepcopy(row["arms"]["integrated"]["graph"])}
        sample=export_sample(base,unpack_evidence(cache["evidence"]),decoded)
        sample["imageSha256"]=row["imageSha256"];sample["graphPlannerSelection"]["sourceResultsSha256"]=sha(GRAPH/"results.json")
        for k in ["rooms","doors","windows","fixtures"]:
            if sample[k]!=base[k]:raise ValueError("Non-wall layer changed")
        samples.append(sample)
        print({"id":base["id"],"graph":sample["graphConstraints"]},flush=True)
    output={"schemaVersion":1,"apiEndpoint":"/api/floorplan/graph/analyze",
        "model":{**deepcopy(old["model"]),"name":"Frozen CNN + HAWP + refined point head; graph-driven obstacles",
            "finalModelId":MODEL_ID,"newTrainingPerformed":False,"recognitionMethod":"Existing selected point-conditioned graph restoration"},
        "dataset":old.get("dataset"),"release":{"generatedAtUtc":utc(),"modelId":MODEL_ID,"browserNeuralInference":False,
            "sampleRuntimeDownloads":0,"sourceGraphSelectionSha256":sha(GRAPH/"selection.json"),
            "sourceGraphResultsSha256":sha(GRAPH/"results.json"),"baseSamplesSha256":sha(ROOT/"dist/data/adapted_samples.json"),
            "geometryAdapterSha256":sha(__file__.replace("samples.py","geometry.py"))},"samples":samples}
    write(DEST,output);write(STUDY/"sample_build.json",{"generatedAtUtc":utc(),"samplesSha256":sha(DEST),
        "samples":{s["id"]:s["graphConstraints"] for s in samples},"historicalGraphFilesPreserved":len(protocol()["preserved"])})
    print({"samples":str(DEST),"sha256":sha(DEST)},flush=True)


if __name__=="__main__":build()
